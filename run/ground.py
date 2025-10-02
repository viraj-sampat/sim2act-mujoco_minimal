# Usage: python run/ground.py --detections experiments/logs/perception.jsonl --text "pick the red cylinder"
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

# Determinism/CuBLAS guards (must be set before importing torch)
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
os.environ["PYTORCH_DETERMINISTIC"] = os.environ.get("PYTORCH_DETERMINISTIC", "0")

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Relax deterministic algorithms to avoid cuBLAS errors (no-op on CPU)
try:
    torch.use_deterministic_algorithms(False)
except Exception:
    pass

from sim2act.config import load_config
from sim2act.io import read_jsonl, ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything
from sim2act.torch_utils import get_device
from models.clip_lora_train import load_openclip_with_lora

COLORS = ["red", "green", "blue", "yellow", "magenta", "cyan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse detector and CLIP scores for grounding")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--detections", type=str, required=True)
    parser.add_argument("--text", type=str, required=True, help="Referring expression or path to JSONL")
    parser.add_argument("--out", type=str, default="experiments/logs/grounded.jsonl")
    parser.add_argument("--lambda-fusion", type=float, default=None)
    parser.add_argument("--tau-det", type=float, default=0.25)
    parser.add_argument("--batch-crops", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_text_map(text_arg: str) -> Dict[str, str]:
    path = Path(text_arg)
    if path.exists():
        mapping: Dict[str, str] = {}
        for rec in read_jsonl(path):
            mapping[rec["frame"]] = rec["text"]
        return mapping
    return {"__default__": text_arg}


def crop_image(image: Image.Image, bbox: List[float], pad_ratio: float = 0.1) -> Image.Image:
    cx, cy, w, h = bbox
    pad_w = w * pad_ratio
    pad_h = h * pad_ratio
    left = int(max(0, cx - w / 2 - pad_w))
    top = int(max(0, cy - h / 2 - pad_h))
    right = int(min(image.width, cx + w / 2 + pad_w))
    bottom = int(min(image.height, cy + h / 2 + pad_h))
    if right <= left or bottom <= top:
        return image
    return image.crop((left, top, right, bottom))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, deterministic=False)
    cfg = load_config(args.config)
    g_cfg = cfg["grounding"]
    logger = create_logger("ground")
    log_config(logger, "Resolved config", cfg)
    device = get_device(None)
    model_path = Path(cfg["reports"]["checkpoints_dir"]) / "clip_lora_text.pt"
    if not model_path.exists():
        raise RuntimeError("LoRA checkpoint not found. Train clip_lora_train.py first.")
    model, preprocess, encode_text_fn = load_openclip_with_lora(model_path, device=str(device))
    model = model.to(device)
    model.eval()

    text_map = load_text_map(args.text)
    text_cache: Dict[str, torch.Tensor] = {}

    detections = list(read_jsonl(args.detections))
    ensure_dir(Path(args.out).parent)

    fusion_lambda = args.lambda_fusion if args.lambda_fusion is not None else float(g_cfg["fusion_lambda"])
    lambda_min = 0.2

    # Scalar sigmoid helper (avoid tensor ops on Python floats)
    def _sigmoid_scalar(x: float) -> float:
        try:
            return 1.0 / (1.0 + math.exp(-x))
        except OverflowError:
            return 0.0 if x < 0 else 1.0

    with open(args.out, "w", encoding="utf-8") as fout:
        for rec in tqdm(detections, desc="ground"):
            t_start = time.time()
            frame_path = rec["frame"]
            objects = rec.get("objects", [])
            text = text_map.get(frame_path, text_map.get("__default__"))
            if not text:
                continue
            if text not in text_cache:
                text_cache[text] = encode_text_fn([text])
            text_embed = text_cache[text].to(device)
            if not objects:
                fout.write(json.dumps({"frame": frame_path, "text": text, "grounded": None, "objects": []}) + "\n")
                continue
            image = Image.open(frame_path).convert("RGB")
            crops = []
            metas: List[Dict] = []
            for obj in objects:
                crop = crop_image(image, obj["bbox"], pad_ratio=g_cfg.get("crop_context_pad", 0.1))
                crops.append(preprocess(crop))
                metas.append(obj)
            image_stack = torch.stack(crops).to(device)
            with torch.no_grad():
                image_feats = model.encode_image(image_stack)
                image_feats = F.normalize(image_feats, dim=-1)
                text_feats = F.normalize(text_embed, dim=-1)
            sims = F.cosine_similarity(image_feats, text_feats.expand_as(image_feats), dim=-1)
            sims_norm = (sims + 1) / 2
            fused_objects = []
            best_idx = None
            best_score = -1e9
            for idx, (meta, sim_norm) in enumerate(zip(metas, sims_norm.cpu().tolist())):
                score = float(meta.get("score", 0.0))
                sdet = _sigmoid_scalar((score - args.tau_det) / 0.1)
                lam = fusion_lambda * sdet + lambda_min * (1.0 - sdet)
                logp = math.log(max(score, 1e-6))
                fused = lam * logp + (1 - lam) * sim_norm
                meta_ext = dict(meta)
                meta_ext["clip_sim"] = sim_norm
                meta_ext["fused_score"] = fused
                fused_objects.append(meta_ext)
                if fused > best_score:
                    best_score = fused
                    best_idx = idx
            grounded = fused_objects[best_idx] if best_idx is not None else None
            dt_ms = (time.time() - t_start) * 1000.0
            fout.write(json.dumps({
                "frame": frame_path,
                "text": text,
                "grounded": grounded,
                "objects": fused_objects,
                "dt_ms": dt_ms,
            }) + "\n")
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
