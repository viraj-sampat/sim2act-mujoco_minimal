# models/clip_lora_train.py
# ---------------------------------------------
# OpenCLIP text-side LoRA training with:
#  - Option A: group-aware retrieval evaluation (multi-positive per object)
#  - Deterministic captions on VAL (no template randomness)
#  - Trainable-param and temperature (tau) logging each epoch
#  - Diagonal vs off-diagonal similarity sanity checks
#  - Optional Option B (unique-caption eval) via --eval-unique
#
# Usage examples:
#   python models/clip_lora_train.py --data data/ --rank 8 --epochs 6
#   python models/clip_lora_train.py --data data/ --epochs 0 --eval-unique   # eval-only (zero-shot if rank=0)
#
from __future__ import annotations
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ""
os.environ["PYTORCH_DETERMINISTIC"] = "0"

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import open_clip
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sim2act.config import load_config
from sim2act.io import read_jsonl, ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything
from sim2act.torch_utils import get_device

SHAPE_INDEX = {"box": 0, "cylinder": 1, "sphere": 2}
COLOR_INDEX = {"red": 0, "green": 1, "blue": 2, "yellow": 3, "magenta": 4, "cyan": 5}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train OpenCLIP text-side LoRA (group-aware eval)")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--epochs", type=int, default=None, help="0 = eval-only (zeroshot if rank=0)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--rank", type=int, default=None, help="LoRA rank; 0 disables LoRA (zeroshot)")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--eval-unique", action="store_true",
                   help="Also report Option B metric (unique-caption retrieval)")
    return p.parse_args()


@dataclass
class CropSample:
    frame: Path
    bbox: Sequence[float]
    text_options: List[str]
    color: str
    shape: str
    group_id: int  # Option A: identity for (frame, object_id)


class CropCaptionDataset(Dataset):
    def __init__(
        self,
        samples: List[CropSample],
        preprocess,
        tokenizer,
        template_prob: float = 0.5,
        context_pad: float = 0.1,
        deterministic_text: bool = False,  # NEW: make captions deterministic on val
    ) -> None:
        self.samples = samples
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.template_prob = template_prob
        self.context_pad = context_pad
        self.deterministic_text = deterministic_text

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample.frame).convert("RGB")
        cx, cy, w, h = sample.bbox
        pad_w = w * self.context_pad
        pad_h = h * self.context_pad
        left = int(max(0, cx - w / 2 - pad_w))
        top = int(max(0, cy - h / 2 - pad_h))
        right = int(min(image.width, cx + w / 2 + pad_w))
        bottom = int(min(image.height, cy + h / 2 + pad_h))
        crop = image.crop((left, top, right, bottom))
        image_tensor = self.preprocess(crop)

        # Text selection: deterministic for VAL to avoid eval noise
        if self.deterministic_text:
            text = sample.text_options[0]
        else:
            text = np.random.choice(sample.text_options)
            if np.random.rand() < self.template_prob:
                text = f"a photo of a {text}"

        text_tokens = self.tokenizer(text)
        return {
            "image": image_tensor,
            "text": text_tokens,
            "color": COLOR_INDEX[sample.color],
            "shape": SHAPE_INDEX[sample.shape],
            "group_id": sample.group_id,
            "caption_str": text if self.deterministic_text else None,  # for unique-caption eval
        }


def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch])
    texts = torch.stack([b["text"] for b in batch])
    colors = torch.tensor([b["color"] for b in batch], dtype=torch.long)
    shapes = torch.tensor([b["shape"] for b in batch], dtype=torch.long)
    groups = torch.tensor([b["group_id"] for b in batch], dtype=torch.long)
    # caption_strs only present (non-None) for deterministic val dataset
    cap_strs = [b.get("caption_str") for b in batch]
    return images, texts, colors, shapes, groups, cap_strs


class LoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.register_buffer("lora_A", torch.zeros(0))
            self.register_buffer("lora_B", torch.zeros(0))
        self.scaling = alpha / rank if rank > 0 else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rank == 0:
            return torch.zeros_like(x)
        dropped = self.dropout(x)
        lora = F.linear(dropped, self.lora_A)
        lora = F.linear(lora, self.lora_B)
        return lora * self.scaling

    def extra_state_dict(self) -> Dict[str, torch.Tensor]:
        return {"lora_A": self.lora_A.detach().cpu(), "lora_B": self.lora_B.detach().cpu()}


def inject_lora(model: nn.Module, rank: int, alpha: float, dropout: float) -> Dict[str, LoRAAdapter]:
    """Attach LoRA to all nn.Linear layers in the TEXT tower (skip visual)."""
    adapters: Dict[str, LoRAAdapter] = {}
    handles = []
    _warned_layers: List[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name.startswith("visual") or "visual." in name:
            continue
        adapter = LoRAAdapter(module.in_features, module.out_features, rank, alpha, dropout).to(module.weight.device)

        def hook(mod, inputs, output, adapter=adapter, name=name):
            # Original output: y = W x + b
            x = inputs[0]
            try:
                lora_out = adapter(x)
            except Exception as e:
                if name not in _warned_layers:
                    print(f"[inject_lora] Skipping LoRA for {name}: adapter forward error: {e}")
                    _warned_layers.append(name)
                return output

            # If shapes match, apply LoRA addition directly
            if lora_out.shape == output.shape:
                return output + lora_out

            # Fallback: try to compute explicit LoRA weight (B @ A) and apply via F.linear
            try:
                # adapter.lora_B: (out, rank), adapter.lora_A: (rank, in)
                if getattr(adapter, "rank", 0) > 0:
                    lora_weight = adapter.lora_B @ adapter.lora_A  # (out, in)
                    lora_added = F.linear(x, lora_weight)
                    if lora_added.shape == output.shape:
                        return output + lora_added
            except Exception:
                pass

            # If still incompatible, warn once and skip adding LoRA for this layer
            if name not in _warned_layers:
                print(f"[inject_lora] Shape mismatch for {name}: output={tuple(output.shape)} lora={tuple(lora_out.shape)} - skipping LoRA for this layer")
                _warned_layers.append(name)
            return output

        handle = module.register_forward_hook(hook)
        module.weight.requires_grad_(False)
        if module.bias is not None:
            module.bias.requires_grad_(False)
        adapters[name] = adapter
        handles.append(handle)
    model._lora_handles = handles  # type: ignore[attr-defined]
    return adapters


def collect_lora_state(adapters: Dict[str, LoRAAdapter]) -> Dict[str, Dict[str, torch.Tensor]]:
    return {name: ad.extra_state_dict() for name, ad in adapters.items()}


def load_lora_state(adapters: Dict[str, LoRAAdapter], state: Dict[str, Dict[str, torch.Tensor]]) -> None:
    for name, ad in adapters.items():
        if name in state:
            ad.lora_A.data.copy_(state[name]["lora_A"])
            ad.lora_B.data.copy_(state[name]["lora_B"])


def build_samples(boxes_path: Path, captions_path: Path,
                  split: Dict[str, List[str]], split_name: str) -> List[CropSample]:
    # Map (frame, object_id) -> list[str] captions
    captions_map: Dict[Tuple[str, int], List[str]] = {}
    for rec in read_jsonl(captions_path):
        key = (rec["frame"], int(rec["object_id"]))
        captions_map.setdefault(key, []).append(rec["text"])

    frames = set(split.get(split_name, []))
    samples: List[CropSample] = []

    # Assign a unique group id per (frame, object_id)
    gid_map: Dict[Tuple[str, int], int] = {}
    next_gid = 0

    for rec in read_jsonl(boxes_path):
        if rec["frame"] not in frames:
            continue
        for obj in rec["objects"]:
            key = (rec["frame"], int(obj["id"]))
            captions = captions_map.get(key)
            if not captions:
                continue
            if key not in gid_map:
                gid_map[key] = next_gid
                next_gid += 1
            samples.append(
                CropSample(
                    frame=Path(rec["frame"]),
                    bbox=obj["bbox"],
                    text_options=captions,
                    color=obj.get("color", "red"),
                    shape=obj.get("class", "box"),
                    group_id=gid_map[key],
                )
            )
    return samples


def compute_loss(model, color_head, shape_head, images, texts, colors, shapes):
    # Ensure texts is [B, L]
    if texts.dim() == 3 and texts.size(1) == 1:
        texts = texts.squeeze(1)
    image_features = F.normalize(model.encode_image(images), dim=-1)
    text_features = F.normalize(model.encode_text(texts), dim=-1)
    logit_scale = model.logit_scale.exp()
    logits_per_image = logit_scale * (image_features @ text_features.T)
    logits_per_text = logits_per_image.T
    targets = torch.arange(images.size(0), device=images.device)
    contrastive = 0.5 * (F.cross_entropy(logits_per_image, targets) +
                         F.cross_entropy(logits_per_text, targets))
    # small aux heads on text embeddings
    shape_logits = shape_head(text_features)
    color_logits = color_head(text_features)
    aux = 0.1 * (F.cross_entropy(shape_logits, shapes) + F.cross_entropy(color_logits, colors))
    return contrastive + aux


def train_epoch(model, adapters, color_head, shape_head, loader, optimizer, device, fp16, logger):
    model.train()
    total_loss = 0.0
    scaler = torch.cuda.amp.GradScaler(enabled=fp16)
    for images, texts, colors, shapes, _, _ in tqdm(loader, desc="clip-train"):
        images = images.to(device, non_blocking=True)
        texts = texts.to(device, non_blocking=True)
        colors = colors.to(device, non_blocking=True)
        shapes = shapes.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if fp16:
            with torch.cuda.amp.autocast():
                loss = compute_loss(model, color_head, shape_head, images, texts, colors, shapes)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = compute_loss(model, color_head, shape_head, images, texts, colors, shapes)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach().cpu())
    # Log current temperature tau
    tau = float(model.logit_scale.exp().detach().cpu().item())
    logger.info("tau (temperature) now: %.4f", tau)
    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate_group_aware(model, dataset, device, batch_size, num_workers, logger):
    """Option A: multi-positive retrieval. Positive if retrieved text shares group_id with the image."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    model.eval()
    img_feats, txt_feats, group_ids = [], [], []
    for images, texts, _, _, groups, _ in tqdm(loader, desc="clip-val(A)"):
        images = images.to(device, non_blocking=True)
        texts = texts.to(device, non_blocking=True)
        if texts.dim() == 3 and texts.size(1) == 1:
            texts = texts.squeeze(1)
        fi = F.normalize(model.encode_image(images), dim=-1).cpu()
        ft = F.normalize(model.encode_text(texts), dim=-1).cpu()
        img_feats.append(fi)
        txt_feats.append(ft)
        group_ids.append(groups.cpu())

    I = torch.cat(img_feats)   # [N, D]
    T = torch.cat(txt_feats)   # [N, D]
    G = torch.cat(group_ids)   # [N]

    sims = I @ T.T             # [N, N]
    # Sanity: diag vs off-diag
    diag_mean = sims.diag().mean().item()
    off_mean = (sims.sum() - sims.diag().sum()).div(max(1, sims.numel() - sims.size(0))).item()
    logger.info("similarity means: diag=%.4f off=%.4f", diag_mean, off_mean)

    pos_mask = (G[:, None] == G[None, :])  # [N, N] bool
    top1_idx = sims.argmax(dim=1)          # [N]
    top5_idx = sims.topk(5, dim=1).indices # [N,5]
    top1 = pos_mask[torch.arange(len(G)), top1_idx].float().mean().item()
    top5 = pos_mask.gather(1, top5_idx).any(dim=1).float().mean().item()
    return top1, top5


@torch.no_grad()
def evaluate_unique_texts(model, dataset, device, batch_size, num_workers, logger):
    """Option B: unique-caption retrieval (category/phrase level)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    model.eval()
    img_feats, txt_feats, cap_strs_all = [], [], []
    for images, texts, *_rest in tqdm(loader, desc="clip-val(B)"):
        # we expect deterministic_text=True so cap_strs are present
        *_, cap_strs = _rest
        images = images.to(device, non_blocking=True)
        texts = texts.to(device, non_blocking=True)
        if texts.dim() == 3 and texts.size(1) == 1:
            texts = texts.squeeze(1)
        fi = F.normalize(model.encode_image(images), dim=-1).cpu()
        ft = F.normalize(model.encode_text(texts), dim=-1).cpu()
        img_feats.append(fi)
        txt_feats.append(ft)
        cap_strs_all += cap_strs

    I = torch.cat(img_feats)  # [N,D]
    T = torch.cat(txt_feats)  # [N,D]
    # Deduplicate captions
    unique_texts: List[str] = []
    index_map: List[int] = []  # for every sample i, map to its unique-text index
    u_index: Dict[str, int] = {}
    for s in cap_strs_all:
        if s not in u_index:
            u_index[s] = len(unique_texts)
            unique_texts.append(s)
        index_map.append(u_index[s])
    index_map_t = torch.tensor(index_map, dtype=torch.long)

    # Re-encode unique texts to avoid averaging duplicates (optional)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")  # same model family; name doesn't affect tokenizer
    tokens = tokenizer(unique_texts).to(device)
    U = F.normalize(model.encode_text(tokens).cpu(), dim=-1)  # [U,D]

    sims = I @ U.T  # [N,U]
    top1 = (sims.argmax(dim=1) == index_map_t).float().mean().item()
    top5 = (sims.topk(5, dim=1).indices == index_map_t.unsqueeze(1)).any(dim=1).float().mean().item()
    logger.info("[unique-caption] U=%d", len(unique_texts))
    return top1, top5


def count_trainable_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    g_cfg = cfg["grounding"]
    # CLI overrides
    if args.epochs is not None:
        g_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        g_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        g_cfg["lr"] = args.lr
    if args.rank is not None:
        g_cfg["lora_rank"] = args.rank
    if args.num_workers is not None:
        g_cfg["num_workers"] = args.num_workers
    if args.seed is not None:
        cfg["seed"] = args.seed

    seed_everything(cfg.get("seed", 42), deterministic=False)

    data_root = Path(args.data)
    boxes_path = data_root / "boxes.jsonl"
    captions_path = data_root / "captions.jsonl"
    split_path = data_root / "split.json"
    if not boxes_path.exists() or not captions_path.exists():
        raise FileNotFoundError("Dataset JSON files missing")
    split = json.loads(split_path.read_text()) if split_path.exists() else {"train": [], "val": []}

    logger = create_logger("clip-lora")
    log_config(logger, "Resolved config", cfg)

    device = get_device(args.device)
    model, _, preprocess = open_clip.create_model_and_transforms(
        g_cfg["clip_model"], pretrained="laion2b_s34b_b79k", device=device
    )
    tokenizer = open_clip.get_tokenizer(g_cfg["clip_model"])
    for p in model.visual.parameters():
        p.requires_grad = False

    # LoRA
    rank = int(g_cfg["lora_rank"])
    adapters = inject_lora(model, rank=rank,
                           alpha=float(g_cfg.get("lora_alpha", 16)),
                           dropout=float(g_cfg.get("lora_dropout", 0.0)))
    # Heads on text embeddings
    proj = getattr(model, "text_projection")
    embed_dim = int(proj.shape[1] if getattr(proj, "ndim", 1) == 2 else proj.shape[0])
    color_head = nn.Linear(embed_dim, len(COLOR_INDEX)).to(device)
    shape_head = nn.Linear(embed_dim, len(SHAPE_INDEX)).to(device)

    # Build datasets
    train_samples = build_samples(boxes_path, captions_path, split, "train")
    val_samples = build_samples(boxes_path, captions_path, split, "val")
    logger.info("Train samples: %d | Val samples: %d", len(train_samples), len(val_samples))

    train_dataset = CropCaptionDataset(
        train_samples, preprocess, tokenizer,
        template_prob=0.5, context_pad=0.1, deterministic_text=False
    )
    val_dataset = CropCaptionDataset(
        val_samples, preprocess, tokenizer,
        template_prob=0.0, context_pad=0.1, deterministic_text=True  # deterministic VAL
    )

    # Optimizer
    lora_params = [p for ad in adapters.values() for p in ad.parameters() if p.requires_grad]
    params = [
        {"params": lora_params, "lr": float(g_cfg["lr"]), "weight_decay": float(g_cfg["weight_decay"])},
        {"params": [model.logit_scale], "lr": float(g_cfg["lr"]), "weight_decay": 0.0},
        {"params": list(color_head.parameters()) + list(shape_head.parameters()),
         "lr": float(g_cfg["lr"]), "weight_decay": float(g_cfg["weight_decay"])},
    ]
    optimizer = torch.optim.AdamW(params)

    # Log trainables: compute from optimizer param groups to avoid passing non-Module objects
    n_trainable = sum(p.numel() for pg in optimizer.param_groups for p in pg['params'] if getattr(p, 'requires_grad', False))
    # Breakdown for clarity
    n_lora = sum(p.numel() for ad in adapters.values() for p in ad.parameters() if getattr(p, 'requires_grad', False))
    n_heads = sum(p.numel() for p in list(color_head.parameters()) + list(shape_head.parameters()) if getattr(p, 'requires_grad', False))
    n_logit = model.logit_scale.numel() if getattr(model.logit_scale, 'requires_grad', False) else 0
    logger.info("Trainable parameters: %d (LoRA=%d heads=%d logit_scale=%d)", n_trainable, n_lora, n_heads, n_logit)

    # Training / Eval
    use_fp16 = (device.type == "cuda")
    checkpoints_dir = ensure_dir(Path(cfg["reports"]["checkpoints_dir"]))
    best_top1 = -1.0

    total_epochs = int(g_cfg["epochs"])
    if total_epochs <= 0:
        logger.info("Epochs=0 → eval-only mode")
    for epoch in range(max(1, total_epochs)):
        if total_epochs > 0:
            logger.info("Epoch %d/%d", epoch + 1, total_epochs)
            loss = train_epoch(model, adapters, color_head, shape_head,
                               DataLoader(train_dataset,
                                          batch_size=int(g_cfg["batch_size"]),
                                          shuffle=True,
                                          num_workers=int(g_cfg.get("num_workers", 4)),
                                          collate_fn=collate_fn,
                                          pin_memory=True),
                               optimizer, device, fp16=use_fp16, logger=logger)
            logger.info("train loss: %.4f", loss)

        # ---- Evaluation (Option A) ----
        top1_A, top5_A = evaluate_group_aware(
            model, val_dataset, device,
            batch_size=int(g_cfg["batch_size"]),
            num_workers=int(g_cfg.get("num_workers", 4)),
            logger=logger
        )
        logger.info("VAL (Option A: group-aware) top1=%.4f top5=%.4f", top1_A, top5_A)

        # ---- Optional Option B metric (unique-caption) ----
        if args.eval_unique:
            top1_B, top5_B = evaluate_unique_texts(
                model, val_dataset, device,
                batch_size=int(g_cfg["batch_size"]),
                num_workers=int(g_cfg.get("num_workers", 4)),
                logger=logger
            )
            logger.info("VAL (Option B: unique-caption) top1=%.4f top5=%.4f", top1_B, top5_B)

        # Save best by Option A top1
        if top1_A > best_top1:
            best_top1 = top1_A
            state = {
                "lora_state": collect_lora_state(adapters),
                "rank": rank,
                "alpha": float(g_cfg.get("lora_alpha", 16)),
                "dropout": float(g_cfg.get("lora_dropout", 0.0)),
                "clip_name": g_cfg["clip_model"],
                "top1_A": top1_A,
                "top5_A": top5_A,
                "eval_unique": bool(args.eval_unique),
            }
            torch.save(state, checkpoints_dir / "clip_lora_text.pt")
            logger.info("Saved best LoRA checkpoint (Option A top1=%.4f)", top1_A)

        if total_epochs <= 0:
            break


def load_openclip_with_lora(path: str | Path, device: str | None = None):
    ckpt = torch.load(path, map_location="cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(
        ckpt["clip_name"], pretrained="laion2b_s34b_b79k", device=device or "cpu"
    )
    for p in model.visual.parameters():
        p.requires_grad = False
    adapters = inject_lora(
        model,
        rank=int(ckpt["rank"]),
        alpha=float(ckpt.get("alpha", 16)),
        dropout=float(ckpt.get("dropout", 0.0)),
    )
    load_lora_state(adapters, ckpt["lora_state"])
    model.eval()

    def encode_text(texts: List[str]):
        tokenizer = open_clip.get_tokenizer(ckpt["clip_name"])
        tokens = tokenizer(texts).to(model.logit_scale.device)
        with torch.no_grad():
            feats = model.encode_text(tokens)
            return F.normalize(feats, dim=-1)

    return model, preprocess, encode_text


if __name__ == "__main__":
    main()
