# models/diffusion_head.py
# Usage:
#   Train:  python -m models.diffusion_head --train --data experiments/rollouts --steps 5000
#   (optional overrides) --action-dim 4 --horizon 8
#   Sample: python -m models.diffusion_head --sample --checkpoint experiments/checkpoints/diffusion_head.pt
from __future__ import annotations
import argparse
import json
import math
import time
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sim2act.config import load_config
from sim2act.io import ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything
from sim2act.torch_utils import get_device


# -------------------- utilities --------------------
def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    device = timesteps.device
    half = dim // 2
    # exp(linspace(log(1), log(10000), half))
    freqs = torch.exp(torch.linspace(math.log(1.0), math.log(10000.0), half, device=device))
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class FiLMBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.linear = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.linear(cond).chunk(2, dim=-1)
        x = self.norm(x)
        return gamma.unsqueeze(-2) * x + beta.unsqueeze(-2)


class TinyTemporalUNet(nn.Module):
    def __init__(self, action_dim: int, horizon: int, width: int, cond_dim: int, time_dim: int = 128) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.time_dim = time_dim

        self.input_proj = nn.Linear(action_dim, width)
        self.time_proj = nn.Sequential(nn.Linear(time_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.cond_proj = nn.Sequential(nn.Linear(cond_dim, width), nn.SiLU(), nn.Linear(width, width))

        self.down1 = nn.Sequential(nn.Conv1d(width, width, kernel_size=3, padding=1), nn.SiLU())
        self.down2 = nn.Sequential(nn.Conv1d(width, width, kernel_size=3, padding=1), nn.SiLU())
        self.up1   = nn.Sequential(nn.Conv1d(width, width, kernel_size=3, padding=1), nn.SiLU())

        self.film1 = FiLMBlock(width, width)
        self.film2 = FiLMBlock(width, width)

        self.out_proj = nn.Linear(width, action_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, H, A]
        time_embed = self.time_proj(sinusoidal_embedding(t, self.time_dim))  # [B, W]
        cond_embed = self.cond_proj(cond)                                    # [B, W]

        h = self.input_proj(x)                            # [B, H, W]
        h = h + (time_embed + cond_embed).unsqueeze(1)    # broadcast over H

        h = h.transpose(1, 2)           # [B, W, H]
        h1 = self.down1(h)              # [B, W, H]
        h1 = h1.transpose(1, 2)         # [B, H, W]
        h1 = self.film1(h1, cond_embed) # [B, H, W]

        h2 = self.down2(h1.transpose(1, 2)).transpose(1, 2)  # [B, H, W]
        h2 = self.film2(h2, cond_embed)

        h = h1 + h2                     # residual
        h = self.up1(h.transpose(1, 2)).transpose(1, 2)      # [B, H, W]
        return self.out_proj(h)         # [B, H, A]


@dataclass
class DiffusionSchedule:
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor


def make_schedule(steps: int, schedule: str = "cosine", device: torch.device | str = "cpu") -> DiffusionSchedule:
    if schedule == "linear":
        betas = torch.linspace(1e-4, 0.02, steps, device=device)
    else:
        s = 0.008
        x = torch.linspace(0, 1, steps + 1, device=device)
        alphas_cumprod = torch.cos(((x + s) / (1 + s)) * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, 1e-4, 0.999)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return DiffusionSchedule(betas=betas, alphas=alphas, alphas_cumprod=alphas_cumprod)


# -------------------- dataset --------------------
class RolloutDataset(Dataset):
    """
    Loads rollouts from ep_*.json files.

    Each file is expected to contain:
      {
        "steps": [
          {"action": [...], "img_emb": [...], "txt_emb": [...], "geom": [...]},
          ...
        ]
      }

    If action_dim is None, it is inferred from the first step that has an "action".
    """
    def __init__(self, root: Path, horizon: int, action_dim: int | None) -> None:
        self.samples: List[Tuple[np.ndarray, np.ndarray]] = []
        self.cond_dim: int | None = None
        self.action_dim = action_dim  # may be None → infer
        self.root = root

        # Support typical pattern; if none match, fall back to *.json
        files = sorted(list(root.glob("ep_*.json")))
        if not files:
            files = sorted(list(root.glob("*.json")))

        n_files = len(files)
        loaded_windows = 0
        skipped_short = 0          # horizon too long for file
        skipped_adim = 0           # action_dim mismatch windows
        skipped_empty = 0          # files without steps

        for file in files:
            payload = json.loads(file.read_text())
            steps = payload.get("steps", [])
            if not steps:
                skipped_empty += 1
                continue

            # Infer action_dim lazily from first step if not provided
            if self.action_dim is None:
                first_action = np.asarray(steps[0].get("action", []), dtype=np.float32)
                if first_action.ndim != 1 or first_action.size == 0:
                    skipped_empty += 1
                    continue
                self.action_dim = int(first_action.size)

            # Assemble per-step arrays (keep aligned)
            actions = [np.asarray(s["action"], dtype=np.float32) for s in steps if "action" in s]
            imgs    = [np.asarray(s["img_emb"], dtype=np.float32) for s in steps if "img_emb" in s]
            txts    = [np.asarray(s["txt_emb"], dtype=np.float32) for s in steps if "txt_emb" in s]
            geoms   = [np.asarray(s["geom"], dtype=np.float32)    for s in steps if "geom" in s]

            L = min(len(actions), len(imgs), len(txts), len(geoms))
            if L < horizon:
                skipped_short += 1
                continue

            actions, imgs, txts, geoms = actions[:L], imgs[:L], txts[:L], geoms[:L]

            # Determine conditioning dimension once
            if self.cond_dim is None and L > 0:
                self.cond_dim = int(imgs[0].size + txts[0].size + geoms[0].size)

            # Sliding window extraction
            for idx in range(L - horizon + 1):
                a_seq = np.stack(actions[idx:idx + horizon])  # [H, A]
                if a_seq.shape[1] != self.action_dim:
                    skipped_adim += 1
                    continue
                cond = np.concatenate([imgs[idx], txts[idx], geoms[idx]]).astype(np.float32)
                self.samples.append((a_seq, cond))
                loaded_windows += 1

        if not self.samples:
            msg = (
                "No rollout samples found.\n"
                f"- root={root} | files scanned: {n_files}\n"
                f"- inferred action_dim={self.action_dim}\n"
                f"- skipped_empty(files without usable steps)={skipped_empty}\n"
                f"- skipped_short(horizon too long)={skipped_short}\n"
                f"- skipped_adim(action-dim mismatch windows)={skipped_adim}\n"
                "Tip: pass --action-dim to match your files or update configs.diffusion.action_dim."
            )
            raise RuntimeError(msg)

        assert self.cond_dim is not None, "Could not infer cond_dim from rollouts"
        print(
            f"[rollouts] dir={self.root} files={n_files} windows={loaded_windows} "
            f"action_dim={self.action_dim} cond_dim={self.cond_dim} horizon={horizon}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        actions, cond = self.samples[idx]
        return torch.from_numpy(actions), torch.from_numpy(cond)


# -------------------- diffusion core --------------------
def q_sample(schedule: DiffusionSchedule, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    ac = schedule.alphas_cumprod.to(x0.device)
    sqrt_alpha = torch.sqrt(ac[t]).view(-1, 1, 1)
    sqrt_one_minus = torch.sqrt(1 - ac[t]).view(-1, 1, 1)
    return sqrt_alpha * x0 + sqrt_one_minus * noise


def p_sample(model: TinyTemporalUNet, schedule: DiffusionSchedule, x: torch.Tensor, cond: torch.Tensor, t: int, cfg_scale: float) -> torch.Tensor:
    betas = schedule.betas.to(x.device)
    alphas = schedule.alphas.to(x.device)
    ac = schedule.alphas_cumprod.to(x.device)

    t_tensor = torch.full((x.size(0),), t, device=x.device, dtype=torch.long)
    eps_cond = model(x, t_tensor, cond)
    eps_uncond = model(x, t_tensor, torch.zeros_like(cond))
    eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

    beta = betas[t]
    alpha = alphas[t]
    alpha_cumprod = ac[t]

    mean = (1 / torch.sqrt(alpha)) * (x - beta / torch.sqrt(1 - alpha_cumprod) * eps)
    noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
    sigma = torch.sqrt(beta)
    return mean + sigma * noise


def sample_actions(model: TinyTemporalUNet, schedule: DiffusionSchedule, cond: torch.Tensor, steps: int, cfg_scale: float) -> torch.Tensor:
    device = cond.device
    H, A = model.horizon, model.action_dim
    x = torch.randn(cond.size(0), H, A, device=device)
    for t in reversed(range(steps)):
        x = p_sample(model, schedule, x, cond, t, cfg_scale)
    return x


# -------------------- training loop --------------------
def train_diffusion(cfg, args) -> None:
    device = get_device(None)

    # Allow CLI overrides; otherwise use config
    horizon = int(args.horizon or cfg["diffusion"]["horizon"])
    cfg_action_dim = cfg["diffusion"].get("action_dim", None)
    cfg_action_dim = int(cfg_action_dim) if cfg_action_dim is not None else None
    action_dim = int(args.action_dim) if args.action_dim is not None else cfg_action_dim

    logger = create_logger("diffusion")

    def _gpu_mem_mb() -> float:
        if device.type == "cuda":
            return float(torch.cuda.memory_allocated() / 1e6)
        return 0.0

    # Dataset load timing
    t0 = time.time()
    dataset = RolloutDataset(Path(args.data), horizon=horizon, action_dim=action_dim)
    t1 = time.time()
    logger.info(
        "Loaded dataset: %d samples from %s in %.2fs (horizon=%d, action_dim=%s)",
        len(dataset), args.data, (t1 - t0), horizon, str(dataset.action_dim),
    )
    sys.stdout.flush()

    cond_dim = dataset.cond_dim
    action_dim = dataset.action_dim  # ensure we use the dataset’s (possibly inferred) value

    # Model and schedule init timing
    t2 = time.time()
    model = TinyTemporalUNet(
        action_dim=action_dim,
        horizon=horizon,
        width=int(cfg["diffusion"]["width"]),
        cond_dim=cond_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["diffusion"]["lr"]),
        weight_decay=float(cfg["diffusion"]["weight_decay"]),
    )

    schedule = make_schedule(int(cfg["diffusion"]["sample_steps"]), device=device)
    t3 = time.time()
    logger.info("Model+schedule initialized in %.2fs (gpu_mem=%.1fMB)", (t3 - t2), _gpu_mem_mb())
    sys.stdout.flush()

    # DataLoader timing and workers
    num_workers = int(cfg["diffusion"].get("num_workers", 0))
    pin_memory = device.type == "cuda"
    batch_size_cfg = int(cfg["diffusion"]["batch_size"])
    effective_batch = min(batch_size_cfg, max(1, len(dataset)))
    t4 = time.time()
    loader = DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    t5 = time.time()
    try:
        num_batches = len(loader)
    except Exception:
        num_batches = -1
    logger.info(
        "DataLoader ready (workers=%d, pin_memory=%s, batch_size=%d, dataset=%d, batches=%s) in %.2fs",
        num_workers, str(pin_memory), effective_batch, len(dataset), str(num_batches if num_batches >= 0 else "?"), (t5 - t4),
    )
    sys.stdout.flush()

    # Quick sanity fetch of first batch to surface any DataLoader stalls
    fetch_t0 = time.time()
    try:
        _it = iter(loader)
        _a0, _c0 = next(_it)
        fetch_t1 = time.time()
        logger.info(
            "First batch fetched in %.2fs | actions=%s cond=%s",
            (fetch_t1 - fetch_t0), tuple(_a0.shape), tuple(_c0.shape),
        )
    except StopIteration:
        logger.error("DataLoader returned no data. Check dataset creation and batch size.")
        return
    except Exception as e:
        logger.error("Error fetching first batch: %s", repr(e))
        return
    sys.stdout.flush()

    if num_batches == 0:
        logger.error("No batches to train on. Reduce diffusion.batch_size or increase dataset size.")
        return

    total_steps = int(args.steps or cfg["diffusion"]["steps"])
    ckpt_dir = ensure_dir(Path(cfg["reports"]["checkpoints_dir"]))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    # Timing EMAs
    ema_to_dev = ema_fwd = ema_bwd = ema_iter = 0.0
    ema_alpha = 0.1

    logger.info("Starting training: total_steps=%d", total_steps)
    sys.stdout.flush()

    global_step = 0
    while global_step < total_steps:
        for actions, cond in loader:
            iter_start = time.time()
            if global_step >= total_steps:
                break

            # Host->Device timing
            to_dev_start = time.time()
            actions = actions.to(device)  # [B, H, A]
            cond = cond.to(device)        # [B, C]
            to_dev_end = time.time()

            B = actions.size(0)
            t = torch.randint(0, schedule.betas.size(0), (B,), device=device)
            noise = torch.randn_like(actions)
            noisy = q_sample(schedule, actions, noise, t)

            # simple 10% conditioning dropout for robustness
            drop_mask = torch.rand(B, device=device) < 0.1
            cond_masked = cond.clone()
            cond_masked[drop_mask] = 0.0

            fwd_start = time.time()
            if scaler.is_enabled():
                with torch.cuda.amp.autocast():
                    pred = model(noisy, t, cond_masked)
                    loss = F.mse_loss(pred, noise)
                fwd_end = time.time()

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(noisy, t, cond_masked)
                loss = F.mse_loss(pred, noise)
                fwd_end = time.time()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            bwd_end = time.time()

            # Timings in ms
            to_dev_ms = (to_dev_end - to_dev_start) * 1000.0
            fwd_ms = (fwd_end - fwd_start) * 1000.0
            bwd_ms = (bwd_end - fwd_end) * 1000.0
            iter_ms = (time.time() - iter_start) * 1000.0

            # Update EMAs
            ema_to_dev = (1 - ema_alpha) * ema_to_dev + ema_alpha * to_dev_ms
            ema_fwd    = (1 - ema_alpha) * ema_fwd    + ema_alpha * fwd_ms
            ema_bwd    = (1 - ema_alpha) * ema_bwd    + ema_alpha * bwd_ms
            ema_iter   = (1 - ema_alpha) * ema_iter   + ema_alpha * iter_ms

            if global_step % 50 == 0:
                logger.info(
                    "step %d | loss %.6f | to_dev %.1fms | fwd %.1fms | bwd/opt %.1fms | iter %.1fms | gpu_mem=%.1fMB",
                    global_step, float(loss.detach().cpu()),
                    ema_to_dev, ema_fwd, ema_bwd, ema_iter, _gpu_mem_mb(),
                )
                sys.stdout.flush()

            global_step += 1

            if global_step >= total_steps:
                break

    torch.save(
        {
            "model": model.state_dict(),
            "betas": schedule.betas.cpu(),
            "horizon": horizon,
            "action_dim": action_dim,
            "cond_dim": cond_dim,
        },
        ckpt_dir / "diffusion_head.pt",
    )
    logger.info("Saved diffusion checkpoint to %s", (ckpt_dir / "diffusion_head.pt").as_posix())
    sys.stdout.flush()


# -------------------- CLI --------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train or sample diffusion action head")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data", type=str, default="experiments/rollouts")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="experiments/checkpoints/diffusion_head.pt")
    parser.add_argument("--cfg-scale", type=float, default=None)
    # NEW: optional overrides; if omitted, we infer or use config
    parser.add_argument("--horizon", type=int, default=None, help="Override diffusion horizon; defaults to config.")
    parser.add_argument("--action-dim", type=int, default=None, help="Override action dimension; if omitted, infer from rollouts.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train:
        seed_everything(cfg.get("seed", 42), deterministic=False)
        log_config(create_logger("diffusion"), "Resolved config", cfg)
        train_diffusion(cfg, args)
    elif args.sample:
        device = get_device(None)
        ckpt = torch.load(args.checkpoint, map_location=device)
        model = TinyTemporalUNet(
            action_dim=int(ckpt["action_dim"]),
            horizon=int(ckpt["horizon"]),
            width=int(cfg["diffusion"]["width"]),
            cond_dim=int(ckpt["cond_dim"]),
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        betas = ckpt["betas"].to(device)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        schedule = DiffusionSchedule(betas=betas, alphas=alphas, alphas_cumprod=alphas_cumprod)
        cond = torch.zeros(1, int(ckpt["cond_dim"]), device=device)
        cfg_scale = float(args.cfg_scale or cfg["diffusion"]["cfg_scale"])
        sample = sample_actions(model, schedule, cond, steps=betas.size(0), cfg_scale=cfg_scale)
        print("Sampled actions:", sample.cpu().numpy())
    else:
        raise SystemExit("Specify --train or --sample")


if __name__ == "__main__":
    main()
