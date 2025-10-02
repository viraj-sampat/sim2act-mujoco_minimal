# run/control_diffusion.py
# Diffusion MPC with live detect+ground, fixed-scene option, goal lock, IoU tracking, and quiet logs.
# Example:
#   python -m run.control_diffusion --fixed-scene --auto-goal --ground-every 5 --replan-every 1 --print-every 1
#   # with explicit detector:
#   python -m run.control_diffusion --det-model runs/detect/train5/weights/best.pt --det-conf 0.35 --det-max 50

from __future__ import annotations
import argparse
import json
import sys
import time
import uuid
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.clip_lora_train import load_openclip_with_lora
from models.diffusion_head import DiffusionSchedule, TinyTemporalUNet, sample_actions
from sim.mujoco_env import CameraConfig, MujocoSim
from sim2act.config import load_config
from sim2act.io import ensure_dir, read_jsonl
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything
from sim2act.torch_utils import get_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diffusion MPC with live detect+ground (fixed scene, goal lock)")
    # Scene / task
    p.add_argument("--env-id", type=str, default="FetchReach-v4",
                   help="Gymnasium env id (default spawns ONE cube on table)")
    p.add_argument("--fixed-scene", action="store_true",
                   help="Snapshot/restore deterministic scene from scenes/fixed_scene_state.npz")
    p.add_argument("--auto-goal", action="store_true",
                   help="Pick goal text from first grounded object at t=0; lock thereafter")
    p.add_argument("--goal", type=str, default="pick the cube",
                   help="Used if --auto-goal is not set")
    # Control & eval loop
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--rate", type=float, default=None)
    p.add_argument("--replan-every", type=int, default=1)
    p.add_argument("--ground-every", type=int, default=5)
    p.add_argument("--kp", type=float, default=None)
    p.add_argument("--ki", type=float, default=0.0)
    p.add_argument("--kd", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=0.05)
    p.add_argument("--success-radius", type=float, default=None)
    p.add_argument("--success-hold", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    # Models
    p.add_argument("--checkpoint", type=str, default="experiments/checkpoints/diffusion_head.pt")
    p.add_argument("--cfg-scale", type=float, default=None)
    p.add_argument("--det-model", type=str, default=None, help="Optional detector checkpoint for run.detect")
    p.add_argument("--lambda", dest="lambda_fusion", type=float, default=None, help="Fusion lambda for run.ground")
    # Detector jitter controls
    p.add_argument("--det-conf", type=float, default=0.35, help="Detector confidence threshold (forwarded to run.detect)")
    p.add_argument("--det-max", type=int, default=50, help="Detector max detections (forwarded to run.detect)")
    p.add_argument("--min-iou-keep", type=float, default=0.10,
                   help="Min IoU vs previous bbox to accept a new box; otherwise keep last")
    # IO / verbosity
    p.add_argument("--log", type=str, default="experiments/logs/control_diffusion.jsonl")
    p.add_argument("--tmpdir", type=str, default="experiments/tmp")
    p.add_argument("--keep-tmp", action="store_true")
    p.add_argument("--print-every", type=int, default=1)
    return p.parse_args()


def _save_frame_png(frame: np.ndarray, out_path: Path) -> None:
    Image.fromarray(frame).save(out_path.as_posix())


def _run_detect(image_path: Path, out_jsonl: Path, det_model: Optional[str],
                det_conf: float, det_max: int) -> None:
    cmd = [sys.executable, "-m", "run.detect",
           "--images", image_path.as_posix(),
           "--out", out_jsonl.as_posix(),
           "--conf", str(det_conf),
           "--max-det", str(det_max)]
    if det_model:
        cmd += ["--model", det_model]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _run_ground(dets_jsonl: Path, text: str, out_jsonl: Path, lambda_fusion: Optional[float]) -> None:
    cmd = [sys.executable, "-m", "run.ground",
           "--detections", dets_jsonl.as_posix(),
           "--text", text,
           "--out", out_jsonl.as_posix()]
    if lambda_fusion is not None:
        cmd += ["--lambda-fusion", str(lambda_fusion)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _read_all_for_text(grounded_jsonl: Path, text: str) -> List[np.ndarray]:
    boxes: List[np.ndarray] = []
    if not grounded_jsonl.exists():
        return boxes
    for rec in read_jsonl(grounded_jsonl):
        if rec.get("text") == text and rec.get("grounded"):
            bb = rec["grounded"].get("bbox")
            if bb and len(bb) == 4:
                boxes.append(np.array(bb, dtype=np.float32))
    return boxes


def _read_first_bbox(grounded_jsonl: Path) -> Optional[Tuple[str, np.ndarray]]:
    if not grounded_jsonl.exists():
        return None
    for rec in read_jsonl(grounded_jsonl):
        if rec.get("grounded"):
            bb = rec["grounded"].get("bbox")
            if bb and len(bb) == 4:
                return rec.get("text", ""), np.array(bb, dtype=np.float32)
    return None


def _iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return float(inter / union)


def _choose_bbox_for_text(grounded_jsonl: Path, text: str, prev_bbox: Optional[np.ndarray],
                          min_iou_keep: float) -> Optional[np.ndarray]:
    boxes = _read_all_for_text(grounded_jsonl, text)
    if not boxes:
        return None
    if prev_bbox is None:
        return boxes[0]
    best = max(boxes, key=lambda b: _iou_xywh(prev_bbox, b))
    if _iou_xywh(prev_bbox, best) >= min_iou_keep:
        return best
    return prev_bbox  # freeze if jump is too big


def _bbox_center_world(env: MujocoSim, bbox_xywh: np.ndarray) -> Optional[np.ndarray]:
    cx, cy, w, h = bbox_xywh
    return env.pixel_to_world_on_table(float(cx), float(cy))


def _build_cond(device: torch.device, preprocess, model_clip, frame: np.ndarray,
                text_embed: torch.Tensor, bbox_xywh: np.ndarray,
                err_norm: float, H: int, W: int) -> torch.Tensor:
    crop = preprocess(Image.fromarray(frame)).unsqueeze(0).to(device)
    with torch.no_grad():
        img_emb = model_clip.encode_image(crop)
        img_emb = F.normalize(img_emb, dim=-1).to(torch.float32)
    txt_emb = text_embed.to(device=device, dtype=torch.float32)
    geom = torch.tensor(
        [bbox_xywh[0] / W, bbox_xywh[1] / H, bbox_xywh[2] / W, bbox_xywh[3] / H, err_norm],
        device=device, dtype=torch.float32
    ).unsqueeze(0)
    return torch.cat([img_emb, txt_emb, geom], dim=1)


def _save_scene_state(env: MujocoSim, path: Path, logger) -> None:
    try:
        uw = env.env.unwrapped
        sim = getattr(uw, "sim", None)
        if sim is None:
            raise RuntimeError("no sim on env.unwrapped")
        qpos = sim.data.qpos.copy()
        qvel = sim.data.qvel.copy()
        np.savez(path.as_posix(), qpos=qpos, qvel=qvel)
        logger.info("[scene] saved snapshot → %s", path)
    except Exception as e:
        logger.warning("[scene] save snapshot failed: %s", e)


def _restore_scene_state(env: MujocoSim, path: Path, logger) -> bool:
    if not path.exists():
        return False
    try:
        uw = env.env.unwrapped
        sim = getattr(uw, "sim", None)
        if sim is None:
            raise RuntimeError("no sim on env.unwrapped")
        data = np.load(path.as_posix())
        sim.data.qpos[:] = data["qpos"]
        sim.data.qvel[:] = data["qvel"]
        if hasattr(sim, "forward"):
            sim.forward()
        logger.info("[scene] restored from %s", path)
        return True
    except Exception as e:
        logger.warning("[scene] restore failed: %s", e)
        return False


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # Control params
    rate = args.rate if args.rate is not None else cfg["control"]["rate_hz"]
    success_radius = args.success_radius if args.success_radius is not None else cfg["control"]["success_radius"]
    success_hold = args.success_hold if args.success_hold is not None else cfg["control"]["success_hold"]
    kp = args.kp if args.kp is not None else cfg["control"].get("pid_kp", 2.0)
    ki = args.ki if args.ki is not None else cfg["control"].get("pid_ki", 0.0)
    kd = args.kd if args.kd is not None else cfg["control"].get("pid_kd", 0.5)
    clip = args.clip

    seed_everything(args.seed, deterministic=False)
    logger = create_logger("control_diffusion")
    # Print config ONCE
    log_config(logger, "Resolved config", {
        "env_id": args.env_id, "fixed_scene": bool(args.fixed_scene),
        "auto_goal": bool(args.auto_goal), "goal": args.goal,
        "rate": rate, "kp": kp, "ki": ki, "kd": kd, "clip": clip,
        "success_radius": success_radius, "success_hold": success_hold,
        "replan_every": args.replan_every, "ground_every": args.ground_every,
        "det_conf": args.det_conf, "det_max": args.det_max, "min_iou_keep": args.min_iou_keep,
        "print_every": args.print_every
    })

    device = get_device(None)

    # Diffusion head
    ckpt = torch.load(args.checkpoint, map_location=device)
    diff_model = TinyTemporalUNet(
        action_dim=int(ckpt["action_dim"]),
        horizon=int(ckpt["horizon"]),
        width=int(cfg["diffusion"]["width"]),
        cond_dim=int(ckpt["cond_dim"]),
    ).to(device)
    diff_model.load_state_dict(ckpt["model"])
    diff_model.eval()
    betas = ckpt["betas"].to(device=device, dtype=torch.float32)
    alphas = (1.0 - betas).to(torch.float32)
    schedule = DiffusionSchedule(betas=betas, alphas=alphas, alphas_cumprod=torch.cumprod(alphas, dim=0))
    cfg_scale = float(args.cfg_scale if args.cfg_scale is not None else cfg["diffusion"]["cfg_scale"])

    # CLIP(+LoRA)
    clip_ckpt = Path(cfg["reports"]["checkpoints_dir"]) / "clip_lora_text.pt"
    clip_model, preprocess, encode_text = load_openclip_with_lora(clip_ckpt, device=str(device))
    clip_model.eval()

    # Sim
    env = MujocoSim(env_id=args.env_id, camera=CameraConfig())
    obs, _ = env.reset(seed=args.seed)
    rgb = env.render_rgb()
    H, W, _ = rgb.shape

    # Fixed scene
    scene_dir = ensure_dir(Path("scenes"))
    scene_state = scene_dir / "fixed_scene_state.npz"
    if args.fixed_scene:
        if not _restore_scene_state(env, scene_state, logger):
            _save_scene_state(env, scene_state, logger)
        rgb = env.render_rgb()

    # Temp workspace
    tmpdir = ensure_dir(Path(args.tmpdir))
    run_id = uuid.uuid4().hex
    frame_png = tmpdir / f"live_{run_id}.png"
    dets_jsonl = tmpdir / f"dets_{run_id}.jsonl"
    grounded_jsonl = tmpdir / f"ground_{run_id}.jsonl"

    # Initial detect+ground
    _save_frame_png(rgb, frame_png)
    _run_detect(frame_png, dets_jsonl, args.det_model, args.det_conf, args.det_max)

    if args.auto_goal:
        # Lock goal_text ONCE from first grounded object
        # (seed with a generic grounding like "cube" if needed)
        _run_ground(dets_jsonl, "cube", grounded_jsonl, args.lambda_fusion)
        first = _read_first_bbox(grounded_jsonl)
        if first is not None:
            goal_text, bbox = first
        else:
            goal_text, bbox = "cube", None
    else:
        goal_text = args.goal
        _run_ground(dets_jsonl, goal_text, grounded_jsonl, args.lambda_fusion)
        bbox = _choose_bbox_for_text(grounded_jsonl, goal_text, prev_bbox=None, min_iou_keep=args.min_iou_keep)

    if bbox is None:
        bbox = np.array([W / 2, H / 2, W * 0.12, H * 0.12], dtype=np.float32)

    target_world = _bbox_center_world(env, bbox)
    if target_world is None:
        target_world = np.array([0.0, 0.0, 0.45], dtype=np.float32)
    target = np.array(target_world, dtype=np.float32)
    text_embed = encode_text([goal_text]).to(device=device, dtype=torch.float32)

    # State
    is_dict_obs = isinstance(obs, dict)
    ee = np.array(obs["observation"][:3], dtype=np.float32) if is_dict_obs else np.array(obs[:3], dtype=np.float32)
    integral = np.zeros(3, dtype=np.float32)
    prev_error = np.zeros(3, dtype=np.float32)
    prev_bbox: Optional[np.ndarray] = bbox.copy()

    ensure_dir(Path(args.log).parent)
    dt = 1.0 / rate
    success_counter = 0
    planned_actions: Optional[np.ndarray] = None

    print(f"[init] env={args.env_id} | goal={goal_text!r} | HxW={H}x{W} | horizon={int(ckpt['horizon'])} | cfg_scale={cfg_scale:.2f}")

    with open(args.log, "w", encoding="utf-8") as fout:
        for t in range(args.steps):
            t0 = time.time()

            # Live detect+ground cadence
            if t % max(1, args.ground_every) == 0:
                rgb = env.render_rgb()
                _save_frame_png(rgb, frame_png)
                try:
                    _run_detect(frame_png, dets_jsonl, args.det_model, args.det_conf, args.det_max)
                    _run_ground(dets_jsonl, goal_text, grounded_jsonl, args.lambda_fusion)
                    new_bbox = _choose_bbox_for_text(grounded_jsonl, goal_text, prev_bbox=prev_bbox,
                                                     min_iou_keep=args.min_iou_keep)
                    if new_bbox is not None:
                        bbox = new_bbox
                        prev_bbox = bbox.copy()
                        tw = _bbox_center_world(env, bbox)
                        if tw is not None:
                            target = tw.astype(np.float32)
                except Exception:
                    pass  # keep last good bbox/target

            # Replan cadence
            if planned_actions is None or (t % max(1, args.replan_every) == 0):
                frame_now = env.render_rgb()
                err_vec = target - ee
                cond = _build_cond(device, preprocess, clip_model, frame_now, text_embed, bbox,
                                   float(np.linalg.norm(err_vec)), H, W)
                try:
                    with torch.no_grad():
                        planned = sample_actions(diff_model, schedule, cond.to(torch.float32),
                                                 steps=int(betas.size(0)), cfg_scale=float(cfg_scale))
                    planned_actions = planned.squeeze(0).cpu().numpy().astype(np.float32)
                except Exception:
                    planned_actions = None

            # Choose action
            err = target - ee
            integral += err * dt
            deriv = (err - prev_error) / dt if t > 0 else np.zeros_like(err)
            prev_error = err

            using_diffusion = False
            if planned_actions is not None and planned_actions.shape[0] > 0:
                a = planned_actions[0][:3]
                planned_actions = planned_actions[1:] if planned_actions.shape[0] > 1 else None
                using_diffusion = True
            else:
                pid = kp * err + ki * integral + kd * deriv
                a = np.clip(pid, -clip, clip)

            full_action = np.concatenate([a, np.array([0.0], dtype=np.float32)])
            obs, reward, terminated, truncated, info = env.step(full_action.astype(np.float32))
            ee = np.array(obs["observation"][:3], dtype=np.float32) if is_dict_obs else np.array(obs[:3], dtype=np.float32)

            # Success
            err_norm = float(np.linalg.norm(err))
            success_counter = success_counter + 1 if err_norm < success_radius else 0
            success = success_counter >= success_hold

            # Compact per-step print
            if (t % max(1, args.print_every)) == 0:
                mode = "diff" if using_diffusion else "pd"
                print(f"[step {t:04d}] {mode} | err={err_norm:.4f} | ee={ee.round(3).tolist()} | bbox={bbox.round(1).tolist()}")

            # Log line
            fout.write(json.dumps({
                "t": t,
                "dt_ms": (time.time() - t0) * 1000.0,
                "ee": ee.tolist(),
                "target": target.tolist(),
                "err": err.tolist(),
                "err_norm": err_norm,
                "bbox": bbox.tolist(),
                "action": full_action.tolist(),
                "reward": float(reward),
                "used_diffusion": bool(using_diffusion),
                "success_counter": int(success_counter),
            }) + "\n")

            # Pace loop and exit
            remain = (1.0 / rate) - (time.time() - t0)
            if remain > 0:
                time.sleep(remain)
            if success:
                print(f"[done] success at step {t} (err={err_norm:.4f})")
                break

    env.close()
    # Cleanup temps
    if not args.keep_tmp:
        try:
            for p in (frame_png, dets_jsonl, grounded_jsonl):
                if p.exists():
                    p.unlink()
            if tmpdir.exists() and not any(tmpdir.iterdir()):
                shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass
    print(f"[done] logs → {args.log}")


if __name__ == "__main__":
    main()
