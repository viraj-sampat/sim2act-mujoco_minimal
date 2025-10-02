# -*- coding: utf-8 -*-
"""
Diagnostic eval (online) + offline analyzer with optional live GUI rendering.

Key updates:
- Robust GUI path: use render_mode="human" and set MUJOCO_GL=glfw when --render.
- FetchReach custom scene wiring: prefers scenes/fetchreach_custom.resolved.xml,
  registers via sim.custom_fetchreach_env.register_fetchreach_with_xml.
- Viewer camera: best-effort switch to 'main_cam'.
- Code tidy-up and clearer logging.

Usage (online):
  python -m run.eval_diagnostics --online --env-id FetchReachMainCam-v4 --render
  # Or point at your scene explicitly (resolved is preferred):
  python -m run.eval_diagnostics --online --scene-xml scenes/fetchreach_custom.resolved.xml --render

Usage (offline):
  python -m run.eval_diagnostics --offline --inputs experiments/logs/eval_diag.jsonl
"""
from __future__ import annotations

import argparse, time, json, os, sys, pathlib, dataclasses, subprocess, uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np

# --- Optional deps (safe fallbacks) ---
try:
    from PIL import Image  # for saving frames
except Exception:
    Image = None  # type: ignore

try:
    import torch
except Exception:
    torch = None

# Prefer gymnasium; fall back to gym (minimal)
try:
    import gymnasium as gym
    import gymnasium_robotics  # ensure envs are registered
except Exception:
    try:
        import gym as gym  # type: ignore
    except Exception:
        gym = None  # type: ignore

# Diffusion stubs (kept identical to your previous API)
try:
    from models.diffusion_head import TinyTemporalUNet, DiffusionSchedule, sample_actions
except Exception:
    TinyTemporalUNet = None
    DiffusionSchedule = None

    def sample_actions(*args, **kwargs):
        return None

# Matplotlib only for offline mode
try:
    import matplotlib
    matplotlib.use("Agg")  # headless for plots
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# Sim wrapper for perception path
try:
    from sim.mujoco_env import CameraConfig, MujocoSim
except Exception:
    CameraConfig = None  # type: ignore
    MujocoSim = None  # type: ignore

# Our FetchReach registrar (custom XML)
try:
    from sim.custom_fetchreach_env import register_fetchreach_with_xml
except Exception:
    register_fetchreach_with_xml = None  # type: ignore

# Optional extractor used earlier; kept for completeness
try:
    import extract_fetchreach_with_camera as _efxml
except Exception:
    _efxml = None  # type: ignore


# =======================
# Utilities
# =======================
def l2(a: np.ndarray) -> float:
    return float(np.linalg.norm(a))


def cos_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if (an < eps or bn < eps):
        return 0.0
    return float(np.clip(np.dot(a, b) / (an * bn + eps), -1.0, 1.0))


def moving_avg(x: np.ndarray, k: int) -> np.ndarray:
    if (k <= 1 or x.size == 0):
        return x
    k = min(k, x.size)
    w = np.ones(k, dtype=np.float64) / k
    return np.convolve(x, w, mode="same")


# =======================
# PD Controller (simple)
# =======================
@dataclass
class PDConfig:
    kp_pos: float = 1.5
    kd_pos: float = 0.3


class PDController:
    def __init__(self, act_dim: int, cfg: PDConfig):
        self.cfg = cfg
        self.prev_err_pos = None
        self.act_dim = act_dim

    def act(self, obs_vec: np.ndarray, goal_vec: np.ndarray) -> np.ndarray:
        # Minimal PD: end-effector position only (first 3 dims)
        err_pos = goal_vec[:3] - obs_vec[:3]
        derr = np.zeros_like(err_pos) if self.prev_err_pos is None else (err_pos - self.prev_err_pos)
        self.prev_err_pos = err_pos.copy()
        u_pos = self.cfg.kp_pos * err_pos + self.cfg.kd_pos * derr
        u = np.zeros(self.act_dim, dtype=np.float32)
        u[:3] = u_pos
        return u


# =======================
# Diffusion Policy shim
# =======================
class DiffusionPolicy:
    """
    Thin wrapper so you can plug in your diffusion model.
    Replace `act()` with your sampling call (no clipping/gating/blend).
    """
    def __init__(self, checkpoint: Optional[str], act_dim: int, device: str = "cpu",
                 cfg_scale: float = 2.0, oracle_cond: bool = False):
        self.device = torch.device(device if (torch is not None) else "cpu")
        self.act_dim = act_dim
        self.model = None
        self.schedule = None
        self.loaded = False
        self.cond_dim = None
        self.horizon = None
        self.plan = None
        self.plan_idx = 0
        self.cfg_scale = float(cfg_scale)
        self.oracle_cond = bool(oracle_cond)
        if checkpoint:
            self._load(checkpoint)

    def _load(self, ckpt_path: str):
        global torch, TinyTemporalUNet, DiffusionSchedule
        if torch is None or TinyTemporalUNet is None or DiffusionSchedule is None:
            print("[WARN] diffusion modules unavailable; diffusion acts will be zeros.", file=sys.stderr)
            return
        try:
            ckpt = torch.load(ckpt_path, map_location=self.device)
            state = ckpt.get("model", ckpt)
            betas = ckpt.get("betas", None)
            self.horizon = int(ckpt.get("horizon", 1))
            ckpt_action_dim = int(ckpt.get("action_dim", self.act_dim))
            self.cond_dim = int(ckpt.get("cond_dim", 0))

            w = int(state["input_proj.weight"].shape[0]) if isinstance(state, dict) else None
            if w is None:
                raise RuntimeError("Could not infer model width from checkpoint")

            self.model = TinyTemporalUNet(action_dim=ckpt_action_dim,
                                          horizon=self.horizon,
                                          width=w,
                                          cond_dim=self.cond_dim).to(self.device)
            if isinstance(state, dict):
                self.model.load_state_dict(state)
            else:
                self.model = state.to(self.device)
            self.model.eval()

            if betas is None:
                raise RuntimeError("Checkpoint missing betas; cannot build diffusion schedule")
            betas = betas.to(self.device)
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)
            self.schedule = DiffusionSchedule(betas=betas, alphas=alphas, alphas_cumprod=alphas_cumprod)
            self.loaded = True
            print(f"[INFO] loaded diffusion checkpoint: {ckpt_path} (H={self.horizon}, A={ckpt_action_dim}, C={self.cond_dim}, width={w})")
        except Exception as e:
            print(f"[WARN] failed to load diffusion checkpoint ({ckpt_path}): {e}", file=sys.stderr)
            self.loaded = False

    def _make_cond(self, obs_vec: np.ndarray, goal_vec: np.ndarray) -> Any:
        """Legacy low-D oracle condition: [err_xyz, ee_xyz, goal_xyz] (9 dims)."""
        C = int(self.cond_dim or 0)
        if C <= 0 or torch is None:
            return torch.zeros(1, 0, device=self.device)
        if not self.oracle_cond:
            return torch.zeros(1, C, device=self.device)
        err = (goal_vec[:3] - obs_vec[:3]).astype(np.float32)
        ee = obs_vec[:3].astype(np.float32)
        gg = goal_vec[:3].astype(np.float32)
        vec = np.concatenate([err, ee, gg], axis=0)  # 9 dims
        if vec.shape[0] > C: vec = vec[:C]
        elif vec.shape[0] < C: vec = np.pad(vec, (0, C - vec.shape[0]))
        return torch.from_numpy(vec[None, :]).to(self.device)

    def _replan(self, cond: Any):
        with torch.no_grad():
            traj = sample_actions(self.model, self.schedule, cond,
                                  steps=int(self.schedule.betas.size(0)),
                                  cfg_scale=self.cfg_scale)
        plan = traj.detach().cpu().numpy()[0]  # [H, A]
        A_env = self.act_dim
        if plan.shape[1] != A_env:
            plan = plan[:, :A_env] if plan.shape[1] > A_env else np.concatenate([plan, np.zeros((plan.shape[0], A_env - plan.shape[1]), plan.dtype)], 1)
        self.plan = plan.astype(np.float32)
        self.plan_idx = 0

    def act(self, obs_vec: np.ndarray, goal_vec: np.ndarray) -> np.ndarray:
        if not self.loaded or torch is None or self.model is None or self.schedule is None:
            return np.zeros(self.act_dim, dtype=np.float32)
        cond = self._make_cond(obs_vec, goal_vec)
        self._replan(cond)
        a = self.plan[self.plan_idx]
        self.plan_idx = min(self.plan_idx + 1, self.plan.shape[0] - 1)
        return a

    def act_with_cond(self, cond: Any) -> np.ndarray:
        if not self.loaded or torch is None or self.model is None or self.schedule is None:
            return np.zeros(self.act_dim, dtype=np.float32)
        C = int(self.cond_dim or 0)
        if C <= 0:
            cond_use = torch.zeros(1, 0, device=self.device)
        else:
            cond = torch.as_tensor(cond, device=self.device).view(1, -1)
            if cond.size(1) > C: cond_use = cond[:, :C]
            elif cond.size(1) < C: cond_use = torch.cat([cond, torch.zeros((1, C - cond.size(1)), device=cond.device, dtype=cond.dtype)], 1)
            else: cond_use = cond
        self._replan(cond_use)
        a = self.plan[self.plan_idx]
        self.plan_idx = min(self.plan_idx + 1, self.plan.shape[0] - 1)
        return a


# =======================
# Fetch helpers
# =======================
def extract_obs_goal(obs: Dict[str, Any], no_perception: bool) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(obs, dict) and "observation" in obs:
        base = np.asarray(obs["observation"], dtype=np.float32)
        dg = np.asarray(obs.get("desired_goal", base[:3]), dtype=np.float32)
        ee_pos = base[:3]
        ee_vel = base[10:13] if base.shape[0] >= 13 else np.zeros(3, dtype=np.float32)
        obs_vec = np.concatenate([ee_pos, ee_vel], axis=0)
        goal_vec = dg[:3]
        return obs_vec, goal_vec
    flat = np.asarray(obs, dtype=np.float32).ravel()
    obs_vec = flat[:6] if flat.size >= 6 else np.pad(flat, (0, max(0, 6 - flat.size)))
    goal_vec = flat[:3]
    return obs_vec, goal_vec


# =======================
# Telemetry buffer
# =======================
@dataclass
class StepDiag:
    t: int
    err: float
    jitter: float
    mag_diff: float
    mag_pd: float
    cos: float
    action_src: str
    step_ms: float
    d_err: float


class Telemetry:
    def __init__(self):
        self.prev_action = None
        self.prev_err = None
        self.history: List[StepDiag] = []

    def push(self, t: int, diff_u, pd_u, err, ts_ms: float, src: str):
        executed = diff_u if src == "diff" else pd_u
        jitter = 0.0 if self.prev_action is None else l2(executed - self.prev_action)
        self.prev_action = executed.copy()
        mag_diff = l2(diff_u)
        mag_pd = l2(pd_u)
        c = cos_sim(diff_u, pd_u)
        d_err = 0.0 if self.prev_err is None else (err - self.prev_err)
        self.prev_err = err
        self.history.append(StepDiag(t, err, jitter, mag_diff, mag_pd, c, src, ts_ms, d_err))

    def to_jsonl(self, path: str):
        with open(path, "w") as f:
            for h in self.history:
                f.write(json.dumps(dataclasses.asdict(h)) + "\n")


# =======================
# Perception helpers
# =======================
def _save_frame_png(frame: np.ndarray, out_path: Path) -> None:
    try:
        if Image is None:
            raise RuntimeError("PIL not available")
        Image.fromarray(frame).save(out_path.as_posix())
    except Exception:
        if plt is not None:
            plt.imsave(out_path.as_posix(), frame)
        else:
            raise


def _draw_bbox_on_frame(frame: np.ndarray, bbox_xywh: Optional[np.ndarray],
                        color=(255, 0, 0), width: int = 3) -> np.ndarray:
    if bbox_xywh is None:
        return frame
    cx, cy, w, h = [float(x) for x in bbox_xywh]
    x1 = int(round(cx - w / 2.0)); y1 = int(round(cy - h / 2.0))
    x2 = int(round(cx + w / 2.0)); y2 = int(round(cy + h / 2.0))
    x1 = max(0, min(frame.shape[1] - 1, x1)); x2 = max(0, min(frame.shape[1] - 1, x2))
    y1 = max(0, min(frame.shape[0] - 1, y1)); y2 = max(0, min(frame.shape[0] - 1, y2))
    if Image is not None:
        try:
            from PIL import Image as PILImage
            from PIL import ImageDraw
            img = PILImage.fromarray(frame)
            drw = ImageDraw.Draw(img)
            for k in range(max(1, width)):
                drw.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=tuple(color), width=1)
            return np.asarray(img)
        except Exception:
            pass
    out = frame.copy()
    out[y1:y1+width, x1:x2+1] = color
    out[y2-width+1:y2+1, x1:x2+1] = color
    out[y1:y2+1, x1:x1+width] = color
    out[y1:y2+1, x2-width+1:x2+1] = color
    return out


def _run_detect(image_path: Path, out_jsonl: Path, det_model: Optional[str], det_conf: float, det_max: int) -> None:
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
    with open(grounded_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("text") == text and rec.get("grounded"):
                bb = rec["grounded"].get("bbox")
                if bb and len(bb) == 4:
                    boxes.append(np.array(bb, dtype=np.float32))
    return boxes


def _iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, byy := by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return float(inter / union)


def _choose_bbox_for_text(grounded_jsonl: Path, text: str,
                          prev_bbox: Optional[np.ndarray], min_iou_keep: float) -> Optional[np.ndarray]:
    boxes = _read_all_for_text(grounded_jsonl, text)
    if not boxes:
        return None
    if prev_bbox is None:
        return boxes[0]
    best = max(boxes, key=lambda b: _iou_xywh(prev_bbox, b))
    return best if _iou_xywh(prev_bbox, best) >= min_iou_keep else prev_bbox


def _bbox_center_world(simwrap, bbox_xywh: np.ndarray) -> Optional[np.ndarray]:
    cx, cy, w, h = bbox_xywh
    try:
        return simwrap.pixel_to_world_on_z0(float(cx), float(cy))  # <-- use z=0 plane
    except Exception:
        return None


def _fix_env_after_reset(env, args):
    """Optional deterministic placements for quick diagnostics."""
    try:
        if args.env_id.startswith("FetchPickAndPlace"):
            if hasattr(env, "env") and hasattr(env.env, "goal"):
                env.env.goal = np.array([1.3, 0.75, 0.42], dtype=np.float32)
            if hasattr(env, "env") and hasattr(env.env, "sim"):
                env.env.sim.data.set_joint_qpos(
                    'object0:joint', np.array([1.25, 0.75, 0.42, 1., 0., 0., 0.])
                )
                env.env.sim.forward()
        elif args.env_id.startswith("FetchReach"):
            if hasattr(env, "env") and hasattr(env.env, "goal"):
                env.env.goal = np.array([1.3, 0.75, 0.42], dtype=np.float32)
    except Exception as e:
        print(f"[WARN] _fix_env_after_reset failed: {e}")


# =======================
# Training-style conditioning builder (kept)
# =======================
def _build_train_cond(device: Any,
                      preprocess,
                      clip_model,
                      frame: Optional[np.ndarray],
                      text_embed: Optional[Any],
                      bbox_xywh: Optional[np.ndarray],
                      err_norm: float,
                      H: Optional[int], W: Optional[int]) -> Any:
    if torch is None:
        raise RuntimeError("torch not available for building training-style conditioning")
    parts: List[Any] = []

    # Image embedding
    if frame is not None and preprocess is not None and clip_model is not None:
        try:
            img_t = preprocess(Image.fromarray(frame)).unsqueeze(0).to(device)
            with torch.no_grad():
                img_emb = clip_model.encode_image(img_t)
                img_emb = torch.nn.functional.normalize(img_emb, dim=-1).to(dtype=torch.float32)
            parts.append(img_emb)
        except Exception:
            parts.append(torch.zeros(1, 512, device=device))
    else:
        parts.append(torch.zeros(1, 512, device=device))

    # Text embedding
    if text_embed is not None:
        parts.append(text_embed.to(device=device, dtype=torch.float32).view(1, -1))
    else:
        parts.append(torch.zeros(1, 512, device=device))

    # Geom
    if bbox_xywh is not None and H and W and H > 0 and W > 0:
        cx, cy, bw, bh = bbox_xywh
        geom = np.array([cx / W, cy / H, bw / W, bh / H, err_norm], dtype=np.float32)
    else:
        geom = np.array([0.0, 0.0, 0.0, 0.0, err_norm], dtype=np.float32)
    parts.append(torch.from_numpy(geom[None, :]).to(device=device, dtype=torch.float32))

    return torch.cat(parts, dim=1)


# =======================
# Viewer helpers
# =======================
def _try_set_human_viewer_camera(env, cam_name: str) -> bool:
    """Best-effort set on-screen viewer to a named fixed camera."""
    try:
        import mujoco as mj
        uw = env.unwrapped
        model = getattr(uw, "model", None) or getattr(getattr(uw, "sim", None), "model", None)
        if model is None:
            return False
        cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            print(f"[WARN] camera '{cam_name}' not in model.")
            return False

        # Try gymnasium's viewer
        r = getattr(uw, "mujoco_renderer", None) or getattr(uw, "renderer", None)
        if r is not None:
            v = getattr(r, "viewer", None)
            if v is not None and hasattr(v, "cam"):
                v.cam.type = 2  # mjCAMERA_FIXED
                v.cam.fixedcamid = cam_id
                return True
            if hasattr(r, "set_camera"):
                try:
                    r.set_camera(camera_id=cam_id)
                    return True
                except Exception:
                    pass

        # Legacy viewer path
        v2 = getattr(uw, "viewer", None)
        if v2 is not None and hasattr(v2, "cam"):
            v2.cam.type = 2
            v2.cam.fixedcamid = cam_id
            return True
    except Exception:
        pass
    return False


# =======================
# ONLINE loop
# =======================
def run_online(args):
    if gym is None:
        raise RuntimeError("gymnasium/gym not available. Please install `gymnasium[gymnasium-robotics]`.")

    # GUI backend (Windows-safe) if requested
    if args.render:
        os.environ.setdefault("MUJOCO_GL", "glfw")

    perception_active = (not args.no_perception)
    simwrap = None
    live_render_enabled = False

    # Default camera to dataset's main_cam if user left it as external
    if getattr(args, "cam_name", "main_cam") == "external_camera_0":
        print("[WARN] Overriding camera to 'main_cam' to match dataset/perception.")
        args.cam_name = "main_cam"
        args.cam_width = 384
        args.cam_height = 384
        args.cam_fov = 45.0

    # Scene/env wiring:
    # If --scene-xml is provided, register that custom env id; prefer .resolved.xml.
    if getattr(args, "scene_xml", None):
        scene_p = Path(args.scene_xml)
        if scene_p.suffix != ".resolved.xml":
            alt = scene_p.with_suffix(".resolved.xml")
            if alt.exists():
                scene_p = alt
        if register_fetchreach_with_xml is None:
            raise RuntimeError("custom scene requested but sim.custom_fetchreach_env not available.")
        env_id_custom = register_fetchreach_with_xml(scene_p.as_posix())
        print(f"[INFO] Using custom scene XML: {scene_p} (env_id: {env_id_custom})")
        args.env_id = env_id_custom
    # Else, if user asked for vanilla FetchReach*, keep args.env_id as-is (could already be our custom id)

    # Build env
    if perception_active:
        if MujocoSim is None:
            raise RuntimeError("Perception path requires sim.mujoco_env (CameraConfig, MujocoSim).")
        simwrap = MujocoSim(
            env_id=args.env_id,
            camera=CameraConfig(width=args.cam_width, height=args.cam_height, fov=args.cam_fov, cam_name=args.cam_name),
            strict_camera=True
        )
        env = simwrap.env
        obs, info = simwrap.reset(seed=args.seed)

        # Optional live GUI while in perception path
        if args.render:
            try:
                # Try to open a human viewer via renderer
                uw = env.unwrapped
                renderer = getattr(uw, "mujoco_renderer", None) or getattr(uw, "renderer", None)
                if renderer is not None:
                    try:
                        renderer.set_camera(args.cam_name)
                    except Exception:
                        pass
                    try:
                        renderer.set_render_size(args.cam_width, args.cam_height)
                    except Exception:
                        pass
                    try:
                        renderer.render("human")
                        live_render_enabled = True
                        _try_set_human_viewer_camera(env, args.cam_name)
                        print("[INFO] Live viewer enabled (perception still uses offscreen rgb).")
                    except Exception:
                        live_render_enabled = False
            except Exception:
                live_render_enabled = False
            if not live_render_enabled:
                print("[WARN] --render requested but live viewer not available in this renderer; proceeding offscreen.")
    else:
        # No perception => can use Gym's human window if requested
        render_mode = "human" if args.render else ("rgb_array" if args.train_cond else None)
        env = gym.make(args.env_id, render_mode=render_mode, max_episode_steps=args.steps)
        obs, info = env.reset(seed=args.seed)
        if args.render:
            _ = _try_set_human_viewer_camera(env, args.cam_name)

    # Optional deterministic placements
    _fix_env_after_reset(env, args)

    # Infer act_dim from env
    act_dim = int(getattr(env.action_space, "shape", [4])[0])

    pd = PDController(act_dim, PDConfig(kp_pos=args.kp, kd_pos=args.kd))
    diff_device = ("cuda" if (torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available()) else "cpu")
    diff = DiffusionPolicy(args.checkpoint, act_dim, device=diff_device, cfg_scale=args.cfg_scale, oracle_cond=args.oracle_cond)

    # (Optional) training-aligned conditioning scaffolding kept as-is from your file…
    clip_model = preprocess = encode_text = None
    text_embed_t: Optional[Any] = None
    if args.controller == "diffusion" and args.train_cond:
        try:
            from models.clip_lora_train import load_openclip_with_lora
        except Exception:
            load_openclip_with_lora = None  # type: ignore
        if load_openclip_with_lora is None:
            raise RuntimeError("Training-aligned conditioning requested but CLIP+LoRA loader not available.")
        try:
            clip_model, preprocess, encode_text = load_openclip_with_lora(args.clip_lora, device=str(diff.device))
            clip_model.eval()
        except Exception as e:
            print(f"[WARN] failed to load CLIP+LoRA at {args.clip_lora}: {e}")
            clip_model = preprocess = encode_text = None
        if args.cond_txt_emb:
            try:
                te = np.load(args.cond_txt_emb)
                text_embed_t = torch.from_numpy(te).view(1, -1).to(device=diff.device, dtype=torch.float32)
            except Exception as e:
                print(f"[WARN] failed to load --cond-txt-emb: {e}")
                text_embed_t = None
        else:
            cond_text = args.cond_text if args.cond_text else (args.goal if hasattr(args, "goal") else "")
            if encode_text is not None and cond_text:
                try:
                    text_embed_t = encode_text([cond_text]).to(device=diff.device, dtype=torch.float32)
                except Exception as e:
                    print(f"[WARN] encode_text failed: {e}")
                    text_embed_t = None

    # Perception state buffers
    goal_text = args.goal
    tmpdir = Path(args.tmpdir); tmpdir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    frame_png = tmpdir / f"live_{run_id}.png"
    dets_jsonl = tmpdir / f"dets_{run_id}.jsonl"
    grounded_jsonl = tmpdir / f"ground_{run_id}.jsonl"
    frames_dir = pathlib.Path(args.logs_dir) / "frames" / run_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    prev_bbox: Optional[np.ndarray] = None
    target_world: Optional[np.ndarray] = None

    # Initial perception
    if perception_active and simwrap is not None:
        frame = simwrap.render_rgb()
        if not (isinstance(frame, np.ndarray) and frame.ndim == 3):
            raise RuntimeError(f"simwrap.render_rgb() returned invalid image for camera '{args.cam_name}'.")
        H, W, _ = frame.shape
        _save_frame_png(frame, frame_png)
        try:
            _run_detect(frame_png, dets_jsonl, args.det_model, args.det_conf, args.det_max)
            _run_ground(dets_jsonl, goal_text, grounded_jsonl, args.lambda_fusion)
            bbox = _choose_bbox_for_text(grounded_jsonl, goal_text, prev_bbox=None, min_iou_keep=args.min_iou_keep)
            if bbox is None:
                bbox = np.array([W / 2, H / 2, W * 0.12, H * 0.12], dtype=np.float32)
            prev_bbox = bbox.copy()
            tw = _bbox_center_world(simwrap, bbox)
            if tw is not None:
                target_world = tw.astype(np.float32)
        except Exception as e:
            print(f"[WARN] initial perception failed: {e}")
            target_world = None

    tel = Telemetry()
    dt = 1.0 / float(args.rate)
    print(f"[INFO] [online] start | env={args.env_id} steps={args.steps} rate={args.rate:.1f}Hz render={args.render} "
          f"controller={args.controller} cfg={args.cfg_scale:.2f} oracle_cond={args.oracle_cond} train_cond={args.train_cond}")

    last_tick = time.perf_counter()
    _cond_dim_logged = False

    for t in range(args.steps):
        tic = time.perf_counter()

        # Perception cadence
        if perception_active and simwrap is not None and (t % max(1, args.ground_every) == 0):
            try:
                frame = simwrap.render_rgb()
                if not (isinstance(frame, np.ndarray) and frame.ndim == 3):
                    raise RuntimeError("simwrap.render_rgb() invalid image.")
                H, W, _ = frame.shape
                _save_frame_png(frame, frame_png)
                _run_detect(frame_png, dets_jsonl, args.det_model, args.det_conf, args.det_max)
                _run_ground(dets_jsonl, goal_text, grounded_jsonl, args.lambda_fusion)
                new_bbox = _choose_bbox_for_text(grounded_jsonl, goal_text, prev_bbox=prev_bbox, min_iou_keep=args.min_iou_keep)
                if new_bbox is not None:
                    prev_bbox = new_bbox.copy()
                    tw = _bbox_center_world(simwrap, new_bbox)
                    if tw is not None:
                        target_world = tw.astype(np.float32)
            except Exception as e:
                print(f"[WARN] perception update failed at t={t}: {e}")

        # Save a frame with bbox every 5 steps (diagnostic)
        if perception_active and (t % 5 == 0):
            try:
                fb = frame if 'frame' in locals() else (simwrap.render_rgb() if simwrap is not None else None)
                if fb is not None:
                    boxed = _draw_bbox_on_frame(fb, prev_bbox)
                    _save_frame_png(boxed, frames_dir / f"frame_{t:05d}.png")
            except Exception as e:
                print(f"[WARN] failed to save boxed frame at t={t}: {e}")

        # State/goal vectors
        obs_vec, goal_vec = extract_obs_goal(obs, no_perception=args.no_perception)
        if perception_active and target_world is not None:
            goal_vec = np.asarray(target_world[:3], dtype=np.float32)
        err_vec = goal_vec[:3] - obs_vec[:3]
        err = l2(err_vec)

        # Controller
        pd_u = pd.act(obs_vec, goal_vec)
        if args.controller == "pd":
            act = pd_u; src = "pd"
        else:
            if args.train_cond and torch is not None:
                cur_frame = None; cur_bbox = None; H = W = None
                if perception_active and simwrap is not None:
                    try:
                        cur_frame = frame if 'frame' in locals() else simwrap.render_rgb()
                        if isinstance(cur_frame, np.ndarray) and cur_frame.ndim == 3:
                            H, W, _ = cur_frame.shape; cur_bbox = prev_bbox
                    except Exception:
                        cur_frame = None
                else:
                    try:
                        fr = env.render()
                        if isinstance(fr, np.ndarray) and fr.ndim == 3:
                            cur_frame = fr; H, W, _ = cur_frame.shape
                    except Exception:
                        cur_frame = None
                cond_t = _build_train_cond(diff.device, preprocess, clip_model, cur_frame, text_embed_t,
                                           cur_bbox, float(err), H, W) if (clip_model is not None) else \
                         torch.zeros(1, int(diff.cond_dim or 0), device=diff.device)
                if not _cond_dim_logged and getattr(diff, 'cond_dim', None) is not None:
                    try:
                        built_dim = int(cond_t.size(1))
                        print(f"[INFO] cond_dim (ckpt vs built): {int(diff.cond_dim)} vs {built_dim}")
                    except Exception:
                        pass
                    _cond_dim_logged = True
                diff_u = diff.act_with_cond(cond_t)
            else:
                diff_u = diff.act(obs_vec, goal_vec)
            act = diff_u; src = "diff"

        # Step env
        obs, rew, terminated, truncated, info = env.step(act)

        # Live render
        if args.render:
            if perception_active:
                if live_render_enabled:
                    try:
                        r = getattr(env.unwrapped, "mujoco_renderer", None) or getattr(env.unwrapped, "renderer", None)
                        if r is not None:
                            try: r.render("human")
                            except TypeError: r.render()
                    except Exception:
                        pass
            else:
                if getattr(env, "render_mode", None) == "human":
                    env.render()
                _ = _try_set_human_viewer_camera(env, args.cam_name)  # idempotent

        toc = time.perf_counter()

        if args.controller == "pd":
            diff_u = np.zeros_like(pd_u)
        tel.push(t, diff_u, pd_u, err, (toc - tic) * 1000.0, src)

        if (t % args.print_every) == 0:
            h = tel.history[-1]
            print(f"[INFO] [t={t:04d}] {src:4s} | err={h.err:.4f} | d_err={h.d_err:+.4f} | "
                  f"jitter={h.jitter:.3f} | |diff|/|pd|={h.mag_diff:.3f}/{h.mag_pd:.3f} | "
                  f"cos={h.cos:.3f} | step={h.step_ms:.1f}ms")

        if err < args.early_stop_thr:
            print(f"[INFO] Goal reached at step {t} with error {err:.4f}. Ending early.")
            break

        # Fixed-rate pacing
        sleep_for = (1.0 / float(args.rate)) - (time.perf_counter() - last_tick)
        if sleep_for > 0: time.sleep(sleep_for)
        last_tick = time.perf_counter()

        if terminated or truncated:
            if simwrap is not None:
                obs, info = simwrap.reset()
            else:
                obs, info = env.reset()
            _fix_env_after_reset(env, args)

    # Write telemetry
    out_dir = pathlib.Path(args.logs_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / (args.log_name if args.log_name else "eval_diag.jsonl"))
    tel.to_jsonl(out_path)
    print(f"[INFO] [online] logs → {out_path}")

    # Cleanup
    try:
        if simwrap is not None: simwrap.close()
        else: env.close()
    finally:
        if not getattr(args, "keep_tmp", False):
            for p in (frame_png, dets_jsonl, grounded_jsonl):
                try:
                    if p.exists(): p.unlink()
                except Exception:
                    pass


# =======================
# OFFLINE analyzer (unchanged except tidy)
# =======================
def load_jsonl(path: str) -> Dict[str, np.ndarray]:
    xs: List[Dict[str, Any]] = []
    with open(path, "r") as f:
        for line in f:
            try:
                xs.append(json.loads(line))
            except Exception:
                continue
    if not xs:
        raise RuntimeError(f"No records in {path}")

    xs = sorted(xs, key=lambda r: int(r.get("t", 0)))
    keys = ["t", "err", "d_err", "jitter", "mag_diff", "mag_pd", "cos", "step_ms"]
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        out[k] = np.asarray([r.get(k, 0.0) for r in xs], dtype=np.float64)
    out["src"] = np.asarray([r.get("action_src", "unknown") for r in xs], dtype=object)
    out["path"] = path
    return out


def summarize_run(run: Dict[str, np.ndarray]) -> Dict[str, Any]:
    def safe(v: np.ndarray, fn, default=np.nan):
        try: return float(fn(v)) if v.size else default
        except Exception: return default

    err = run["err"]; d_err = run["d_err"]; jitter = run["jitter"]
    mag_diff = run["mag_diff"]; mag_pd = run["mag_pd"]; cosv = run["cos"]
    step = run["step_ms"]; src = run["src"][0] if run["src"].size else "unknown"

    thr = 1e-3
    plateau_frac = float(np.mean(np.abs(d_err) < thr)) if d_err.size else np.nan
    dec_frac = float(np.mean(d_err < 0.0)) if d_err.size else np.nan
    final_err = err[-1] if err.size else np.nan
    best_err = float(np.min(err)) if err.size else np.nan

    return {
        "path": run["path"],
        "controller": src,
        "steps": int(run["t"][-1] + 1 if run["t"].size else 0),
        "final_err": float(final_err),
        "best_err": float(best_err),
        "err_mean": safe(err, np.mean),
        "err_median": safe(err, np.median),
        "err_min": float(best_err),
        "err_max": safe(err, np.max),
        "dec_frac": dec_frac,
        "plateau_frac(|d_err|<1e-3)": plateau_frac,
        "mean_jitter": safe(jitter, np.mean),
        "mean_action_mag_diff": safe(mag_diff, np.mean),
        "mean_action_mag_pd": safe(mag_pd, np.mean),
        "mean_cos(diff,pd)": safe(cosv, np.mean),
        "mean_step_ms": safe(step, np.mean),
    }


def plot_series(x: np.ndarray, y: np.ndarray, out_path: str, title: str, ylabel: str,
                smooth_k: int = 1, legends: Optional[List[str]] = None):
    if plt is None:
        print("[WARN] matplotlib not available; skipping plots.")
        return
    import matplotlib.pyplot as plt  # ensure imported with Agg
    plt.figure(figsize=(8, 4.2))
    if y.ndim == 1:
        ys = [y]; legends = legends or [ylabel]
    else:
        ys = [y[:, i] for i in range(y.shape[1])]
        legends = legends or [f"{ylabel}-{i}" for i in range(y.shape[1])]
    for i, yi in enumerate(ys):
        yi_s = moving_avg(yi, smooth_k) if smooth_k > 1 else yi
        plt.plot(x, yi_s, label=legends[i])
    plt.xlabel("t (steps)"); plt.ylabel(ylabel); plt.title(title)
    if legends: plt.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=160); plt.close()


def run_offline(args):
    inputs = args.inputs
    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, np.ndarray]] = [load_jsonl(p) for p in inputs]
    summaries: List[Dict[str, Any]] = []
    for i, run in enumerate(runs):
        tag = pathlib.Path(run["path"]).stem
        t = run["t"]
        summ = summarize_run(run)
        summaries.append(summ)

        k = args.smooth
        plot_series(t, run["err"], str(out_dir / f"{tag}_err.png"), f"error vs time [{tag}]", "err", smooth_k=k)
        plot_series(t, run["d_err"], str(out_dir / f"{tag}_d_err.png"), f"d_err vs time [{tag}]", "d_err", smooth_k=k)
        plot_series(t, run["jitter"], str(out_dir / f"{tag}_jitter.png"), f"jitter vs time [{tag}]", "jitter", smooth_k=k)

        if plt is not None:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8, 4.2))
            plt.plot(t, moving_avg(run["mag_diff"], k) if k > 1 else run["mag_diff"], label="|diff|")
            plt.plot(t, moving_avg(run["mag_pd"], k) if k > 1 else run["mag_pd"], label="|pd|")
            plt.xlabel("t (steps)"); plt.ylabel("action magnitude")
            plt.title(f"action magnitudes vs time [{tag}]"); plt.legend()
            plt.tight_layout(); plt.savefig(str(out_dir / f"{tag}_action_mag.png"), dpi=160); plt.close()

        plot_series(t, run["cos"], str(out_dir / f"{tag}_cos.png"), f"cos(diff, pd) vs time [{tag}]", "cos", smooth_k=k)

        with open(out_dir / f"{tag}_summary.json", "w") as f:
            json.dump(summ, f, indent=2)

    if len(summaries) > 1:
        header = ["path","controller","steps","final_err","best_err","err_mean","err_median",
                  "err_min","err_max","dec_frac","plateau_frac(|d_err|<1e-3)",
                  "mean_jitter","mean_action_mag_diff","mean_action_mag_pd","mean_cos(diff,pd)","mean_step_ms"]
        csv_path = out_dir / "summary.csv"
        with open(csv_path, "w") as f:
            f.write(",".join(header) + "\n")
            for s in summaries:
                row = [str(s.get(k, "")) for k in header]
                f.write(",".join(row) + "\n")
        print(f"[INFO] wrote comparison CSV → {csv_path}")
    print(f"[INFO] wrote per-run summaries/plots → {out_dir}")


# =======================
# CLI
# =======================
def main():
    ap = argparse.ArgumentParser("Diagnostic eval + offline analyzer")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--online", action="store_true", help="Run environment loop")
    mode.add_argument("--offline", action="store_true", help="Analyze saved telemetry JSONL")

    # Online args
    ap.add_argument("--env-id", type=str, default="FetchReachMainCam-v4",
                    help="Gym env id. For custom FetchReach, this will be registered by register_fetchreach_with_xml")
    ap.add_argument("--checkpoint", type=str, default="experiments/checkpoints/diffusion_head.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-perception", action="store_true",
                    help="Bypass perception; use env oracle desired_goal only")
    ap.add_argument("--controller", type=str, choices=["diffusion", "pd"], default="diffusion")
    ap.add_argument("--kp", type=float, default=1.5)
    ap.add_argument("--kd", type=float, default=0.3)
    ap.add_argument("--print-every", type=int, default=5)
    ap.add_argument("--logs-dir", type=str, default="experiments/logs")
    ap.add_argument("--log-name", type=str, default="")
    ap.add_argument("--render", action="store_true", help="Open a GUI window (human viewer)")
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--oracle-cond", action="store_true")
    ap.add_argument("--early-stop-thr", type=float, default=0.01)
    ap.add_argument("--scene-xml", type=str, default="scenes/fetchreach_custom.resolved.xml",
                    help="Custom MuJoCo XML scene; prefers .resolved.xml")

    # Training-aligned diffusion conditioning
    ap.add_argument("--train-cond", action="store_true",
                    help="Use training-style cond [img_emb, txt_emb, geom]")
    ap.add_argument("--clip-lora", type=str, default="experiments/checkpoints/clip_lora_text.pt")
    ap.add_argument("--cond-text", type=str, default="")
    ap.add_argument("--cond-img-emb", type=str, default="")
    ap.add_argument("--cond-txt-emb", type=str, default="")

    # Perception args
    ap.add_argument("--goal", type=str, default="pick the cube")
    ap.add_argument("--ground-every", type=int, default=5)
    ap.add_argument("--det-model", type=str, default=None)
    ap.add_argument("--det-conf", type=float, default=0.35)
    ap.add_argument("--det-max", type=int, default=50)
    ap.add_argument("--min-iou-keep", type=float, default=0.10)
    ap.add_argument("--lambda-fusion", dest="lambda_fusion", type=float, default=None)
    ap.add_argument("--tmpdir", type=str, default="experiments/tmp")
    ap.add_argument("--keep-tmp", action="store_true")

    # Camera config (match dataset defaults)
    ap.add_argument("--cam-name", type=str, default="main_cam")
    ap.add_argument("--cam-width", type=int, default=384)
    ap.add_argument("--cam-height", type=int, default=384)
    ap.add_argument("--cam-fov", type=float, default=45.0)

    # Offline args
    ap.add_argument("--inputs", nargs="+", default=[])
    ap.add_argument("--out-dir", type=str, default="experiments/analysis")
    ap.add_argument("--smooth", type=int, default=7)

    args = ap.parse_args()
    if args.online:
        run_online(args)
    else:
        if not args.inputs:
            raise SystemExit("Offline mode requires --inputs <one or more JSONL files>")
        run_offline(args)


if __name__ == "__main__":
    main()
