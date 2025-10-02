# Usage: python run/control_pid.py --goal "pick the red cylinder"
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from sim.mujoco_env import CameraConfig, MujocoSim
from sim2act.config import load_config
from sim2act.io import ensure_dir, read_jsonl
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop PID controller for FetchReach")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--goal", type=str, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rate", type=float, default=None)
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.0)
    parser.add_argument("--clip", type=float, default=0.05)
    parser.add_argument("--success-radius", type=float, default=None)
    parser.add_argument("--success-hold", type=int, default=None)
    parser.add_argument("--log", type=str, default="experiments/logs/control_pid.jsonl")
    parser.add_argument("--grounded", type=str, default="experiments/logs/grounded.jsonl")
    parser.add_argument("--bbox", type=str, default=None, help="Optional JSON string [cx,cy,w,h]")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_target_bbox(args: argparse.Namespace) -> Optional[np.ndarray]:
    if args.bbox:
        bbox = json.loads(args.bbox)
        return np.array(bbox, dtype=np.float32)
    grounded_path = Path(args.grounded)
    if grounded_path.exists():
        for rec in read_jsonl(grounded_path):
            if rec.get("text") == args.goal and rec.get("grounded"):
                bbox = np.array(rec["grounded"]["bbox"], dtype=np.float32)
                return bbox
    return None


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, deterministic=False)
    cfg = load_config(args.config)
    ctrl_cfg = cfg["control"]
    rate = args.rate if args.rate is not None else ctrl_cfg["rate_hz"]
    success_radius = args.success_radius if args.success_radius is not None else ctrl_cfg["success_radius"]
    success_hold = args.success_hold if args.success_hold is not None else ctrl_cfg["success_hold"]
    kp = args.kp if args.kp is not None else ctrl_cfg.get("pid_kp", 2.0)
    ki = args.ki if args.ki is not None else ctrl_cfg.get("pid_ki", 0.0)
    kd = args.kd if args.kd is not None else ctrl_cfg.get("pid_kd", 0.5)

    logger = create_logger("control_pid")
    log_config(logger, "Resolved config", {
        "rate": rate,
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "clip": args.clip,
        "success_radius": success_radius,
        "success_hold": success_hold,
    })

    env = MujocoSim(camera=CameraConfig())
    obs, info = env.reset(seed=args.seed, deterministic=False)
    bbox = load_target_bbox(args)
    if bbox is None:
        rgb = env.render_rgb()
        h, w, _ = rgb.shape
        bbox = np.array([w / 2, h / 2, w * 0.1, h * 0.1], dtype=np.float32)
        logger.warning("No grounded bbox found; defaulting to center pixel")
    target_world = env.pixel_to_world_on_table(float(bbox[0]), float(bbox[1]))
    if target_world is None:
        raise RuntimeError("Unable to project target pixel to world coordinates")
    target = np.array(target_world, dtype=np.float32)

    ee = np.array(obs["observation"][:3], dtype=np.float32) if isinstance(obs, dict) else np.array(obs[:3], dtype=np.float32)
    integral = np.zeros(3, dtype=np.float32)
    prev_error = np.zeros(3, dtype=np.float32)
    dt = 1.0 / rate
    success_counter = 0
    ensure_dir(Path(args.log).parent)

    with open(args.log, "w", encoding="utf-8") as fout:
        for step in range(args.steps):
            loop_start = time.time()
            error = target - ee
            integral += error * dt
            derivative = (error - prev_error) / dt if step > 0 else np.zeros_like(error)
            prev_error = error
            pid = kp * error + ki * integral + kd * derivative
            action = np.clip(pid, -args.clip, args.clip)
            full_action = np.concatenate([action, np.array([0.0], dtype=np.float32)])
            step_start = time.time()
            obs, reward, terminated, truncated, info = env.step(full_action)
            step_dt = (time.time() - step_start) * 1000.0
            ee = np.array(obs["observation"][:3], dtype=np.float32) if isinstance(obs, dict) else np.array(obs[:3], dtype=np.float32)
            if np.linalg.norm(error) < success_radius:
                success_counter += 1
            else:
                success_counter = 0
            fout.write(json.dumps({
                "t": step,
                "dt_ms": step_dt,
                "ee": ee.tolist(),
                "target": target.tolist(),
                "err": error.tolist(),
                "action": full_action.tolist(),
                "reward": float(reward),
            }) + "\n")
            remaining = dt - (time.time() - loop_start)
            if remaining > 0:
                time.sleep(remaining)
            if success_counter >= success_hold:
                logger.info("Success at step %d", step)
                break
    env.close()
    logger.info("Logs written to %s", args.log)


if __name__ == "__main__":
    main()
