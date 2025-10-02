import os
import sys
import time
from pathlib import Path

print(f"[INFO] Python: {sys.executable}")

# Clean GL backend (trim whitespace to avoid 'glfw ')
os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL", "glfw").strip().lower() or "glfw"

import gymnasium as gym
import numpy as np

from sim.custom_fetchreach_env import register_fetchreach_with_xml
from sim.mujoco_env import MujocoSim, CameraConfig

# Use the resolved XML; this copies it into package assets and registers the env id
ENV_ID = register_fetchreach_with_xml("scenes/fetchreach_custom.resolved.xml")
PNG_PATH = Path("test_main_cam.png")


# -------------------------
# Off-screen capture (main_cam)
# -------------------------
def save_offscreen_from_main_cam(env_id: str, out_path: Path, width: int = 384, height: int = 384, fov: float = 45.0):
    """
    Save an RGB image rendered from 'main_cam' using a separate off-screen env.
    MujocoSim.render_rgb() uses MuJoCo's native off-screen renderer and forces camera_id.
    """
    sim = MujocoSim(
        env_id=env_id,
        camera=CameraConfig(width=width, height=height, fov=fov, cam_name="main_cam"),
        strict_camera=True,
    )
    try:
        sim.reset(seed=0)
        img = sim.render_rgb()
        _save_img(img, out_path)
        print(f"[INFO] Saved offscreen frame from main_cam → {out_path.resolve()}")
    finally:
        sim.close()


def _save_img(img: np.ndarray, out_path: Path):
    try:
        from PIL import Image
        Image.fromarray(img).save(out_path.as_posix())
    except Exception:
        import matplotlib.pyplot as plt
        plt.imsave(out_path.as_posix(), img)


# -------------------------
# Human viewer utilities
# -------------------------
def _get_renderer(env):
    uw = env.unwrapped
    r = getattr(uw, "mujoco_renderer", None) or getattr(uw, "renderer", None)
    if r is None:
        raise RuntimeError("No mujoco renderer on this env.")
    return r


def render_human_stable(env):
    """
    Paint the GUI window directly via the underlying renderer.
    We do NOT call env.render(), and we do NOT touch the camera each frame.
    This avoids per-frame resets that cause flicker on some builds.
    """
    r = _get_renderer(env)
    try:
        r.render("human")
    except TypeError:
        r.render()

def debug_dump_camera_and_table(env):
    import mujoco as mj
    import numpy as np

    uw = env.unwrapped
    model = getattr(uw, "model", None) or getattr(getattr(uw, "sim", None), "model", None)
    data  = getattr(uw, "data",  None) or getattr(getattr(uw, "sim", None), "data",  None)
    if model is None or data is None:
        print("[DEBUG] No model/data available"); return

    # Resolve camera id and world pose
    cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "main_cam")
    if cam_id < 0:
        print("[DEBUG] main_cam not found"); return

    cam_pos_world = np.array(data.cam_xpos[cam_id])
    cam_R_world   = np.array(data.cam_xmat[cam_id]).reshape(3,3)
    # In MuJoCo, columns are [right, forward, up] if you read xmat via viewer HUD,
    # but in mjData.cam_xmat it’s a row-major 3x3—use rows; the camera forward is -R[:,2] if you used [right, up, -forward]
    # We built R as [right, up, -forward] (columns), so forward ≈ -(R[:,2])
    cam_fwd_world = -cam_R_world[:,2]

    # Table body & top
    table_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "table0")
    if table_id >= 0:
        top_z = float(data.xpos[table_id][2] + model.geom_size[int(model.body_geomadr[table_id])][2])
        table_pos = np.array(data.xpos[table_id])
        table_center_top = np.array([table_pos[0], table_pos[1], top_z])
    else:
        top_z = 0.40
        table_center_top = np.array([1.30, 0.75, top_z])

    print(f"[DEBUG] main_cam world pos: {cam_pos_world}")
    print(f"[DEBUG] main_cam forward : {cam_fwd_world}   (should point roughly +Y toward table)")
    print(f"[DEBUG] table center top : {table_center_top}")
    # Distance & lateral offset relative to the table center
    d = cam_pos_world - table_center_top
    print(f"[DEBUG] delta (cam - table_center_top) = {d}  |  lateral X = {d[0]:+.3f}  along Y = {d[1]:+.3f}  height = {d[2]:+.3f}")



# -------------------------
# Main
# -------------------------
def main():
    # 1) Do OFF-SCREEN capture first (separate env, then fully close it)
    save_offscreen_from_main_cam(ENV_ID, PNG_PATH)

    # 2) Open the GUI env and let it use its DEFAULT camera (no overrides)
    env = gym.make(ENV_ID, render_mode="human")
    try:
        obs, info = env.reset(seed=0)
        debug_dump_camera_and_table(env)

        # Optional: ensure the viewer isn’t tracking a body (prevents auto jumps)
        try:
            r = _get_renderer(env)
            if hasattr(r, "viewer") and hasattr(r.viewer, "cam"):
                vcam = r.viewer.cam
                vcam.trackbodyid = -1  # disable auto-tracking
        except Exception:
            pass

        # 3) Run a steady render loop (no camera touching, ~60 FPS)
        dt = 1.0 / 60.0
        t_end = time.time() + 5.0
        while time.time() < t_end:
            # Zero action keeps things calm; you can replace with a policy if desired
            action = env.action_space.sample() * 0.0
            obs, reward, terminated, truncated, info = env.step(action)

            render_human_stable(env)

            if terminated or truncated:
                obs, info = env.reset()

            # Simple pacing to avoid hammering the renderer
            time.sleep(dt)

    finally:
        # Tidy shutdown to reduce stray GLFW warnings
        try:
            r = _get_renderer(env)
            try:
                r.close()
            except Exception:
                pass
            if hasattr(r, "viewer"):
                r.viewer = None
        except Exception:
            pass
        env.close()


if __name__ == "__main__":
    main()
