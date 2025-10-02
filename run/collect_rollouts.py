# Usage: python run/collect_rollouts.py --episodes 50
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from sim.mujoco_env import CameraConfig, MujocoSim
from sim2act.config import load_config
from sim2act.io import ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything
from sim2act.torch_utils import get_device
from models.clip_lora_train import load_openclip_with_lora

SHAPES = ["box", "cylinder", "sphere"]
COLORS = ["red", "green", "blue", "yellow", "magenta", "cyan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect PID rollouts with embeddings")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--out", type=str, default="experiments/rollouts")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_goal() -> str:
    color = random.choice(COLORS)
    shape = random.choice(SHAPES)
    synonyms = {
        "box": ["box", "cube", "block"],
        "cylinder": ["cylinder", "can"],
        "sphere": ["sphere", "ball"],
    }
    noun = random.choice(synonyms[shape])
    return f"pick the {color} {noun}"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    horizon = args.horizon if args.horizon is not None else cfg["diffusion"]["horizon"]
    seed_everything(args.seed, deterministic=False)
    logger = create_logger("rollouts")
    log_config(logger, "Resolved config", cfg)

    out_dir = ensure_dir(Path(args.out))
    device = get_device(None)
    model_path = Path(cfg["reports"]["checkpoints_dir"]) / "clip_lora_text.pt"
    model, preprocess, encode_text_fn = load_openclip_with_lora(model_path, device=str(device))
    model.eval()

    env = MujocoSim(camera=CameraConfig())

    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        goal = make_goal()
        text_embed = encode_text_fn([goal]).to(device)
        rgb = env.render_rgb()
        h, w, _ = rgb.shape
        bbox = np.array([w / 2, h / 2, w * 0.12, h * 0.12], dtype=np.float32)
        target_world = env.pixel_to_world_on_table(bbox[0], bbox[1])
        if target_world is None:
            target_world = np.array([0.0, 0.0, 0.45], dtype=np.float32)
        target = np.array(target_world, dtype=np.float32)
        ee = np.array(obs["observation"][:3], dtype=np.float32) if isinstance(obs, dict) else np.array(obs[:3], dtype=np.float32)
        integral = np.zeros(3, dtype=np.float32)
        prev_error = np.zeros(3, dtype=np.float32)
        rate = cfg["control"]["rate_hz"]
        dt = 1.0 / rate
        kp = cfg["control"].get("pid_kp", 2.0)
        ki = cfg["control"].get("pid_ki", 0.0)
        kd = cfg["control"].get("pid_kd", 0.5)
        success_radius = cfg["control"]["success_radius"]
        success_hold = cfg["control"]["success_hold"]
        clip = 0.05
        steps_records = []
        success_counter = 0

        for step in range(horizon * 3):
            loop_start = time.time()
            img = env.render_rgb()
            crop = preprocess(Image.fromarray(img))
            with torch.no_grad():
                img_feat = model.encode_image(crop.unsqueeze(0).to(device))
                img_feat = torch.nn.functional.normalize(img_feat, dim=-1)
            error = target - ee
            integral += error * dt
            derivative = (error - prev_error) / dt if step > 0 else np.zeros_like(error)
            prev_error = error
            pid = kp * error + ki * integral + kd * derivative
            action = np.clip(pid, -clip, clip)
            full_action = np.concatenate([action, np.array([0.0], dtype=np.float32)])
            obs, reward, terminated, truncated, info = env.step(full_action)
            ee = np.array(obs["observation"][:3], dtype=np.float32) if isinstance(obs, dict) else np.array(obs[:3], dtype=np.float32)
            geom = [bbox[0] / w, bbox[1] / h, bbox[2] / w, bbox[3] / h, float(np.linalg.norm(target - ee))]
            steps_records.append({
                "img_emb": img_feat.squeeze(0).cpu().tolist(),
                "txt_emb": text_embed.squeeze(0).cpu().tolist(),
                "geom": geom,
                "action": full_action.tolist(),
            })
            if np.linalg.norm(error) < success_radius:
                success_counter += 1
            else:
                success_counter = 0
            # collect up to horizon*3 steps; stop only on success
            if success_counter >= success_hold:
                break
            remaining = dt - (time.time() - loop_start)
            if remaining > 0:
                time.sleep(remaining)
        episode_path = out_dir / f"ep_{episode:06d}.json"
        with episode_path.open("w", encoding="utf-8") as f:
            json.dump({"goal": goal, "steps": steps_records}, f)
        logger.info("Saved rollout %s (%d steps)", episode_path, len(steps_records))

    env.close()
    logger.info("Collected %d episodes", args.episodes)


if __name__ == "__main__":
    from PIL import Image
    main()
