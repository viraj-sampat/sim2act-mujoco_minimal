import os, sys, time, math
from pathlib import Path

# Ensure a GUI backend on Windows before importing mujoco/gym
os.environ.setdefault("MUJOCO_GL", "glfw")

print(f"[INFO] Python: {sys.executable}")

import numpy as np
import gymnasium as gym
import gymnasium_robotics

# ---- utilities ----

def _find_head_or_fixed_cam(env):
    """
    Return (cam_name, cam_id). Prefer a camera whose name contains 'head',
    else pick the first fixed camera.
    """
    import mujoco as mj
    uw = env.unwrapped
    model = getattr(uw, "model", None) or getattr(getattr(uw, "sim", None), "model", None)
    if model is None:
        return ("external_camera_0", -1)

    # Collect camera names
    names = []
    for i in range(int(getattr(model, "ncam", 0))):
        try:
            nm = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, i)
        except Exception:
            nm = None
        names.append(nm if nm is not None else str(i))

    # Prefer something like 'head_camera_rgb'
    for i, nm in enumerate(names):
        if isinstance(nm, str) and "head" in nm.lower():
            return (nm, i)

    # Otherwise just pick the first camera (often external_camera_0)
    if names:
        return (names[0], 0)

    return ("external_camera_0", -1)


def _try_set_viewer_camera(env, cam_name: str) -> bool:
    """
    Best-effort: set the on-screen viewer to a fixed camera by name.
    """
    try:
        import mujoco as mj
        uw = env.unwrapped
        model = getattr(uw, "model", None) or getattr(getattr(uw, "sim", None), "model", None)
        if model is None:
            return False
        cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            print(f"[WARN] camera '{cam_name}' not found in model.")
            return False

        # gymnasium mujoco renderer
        r = getattr(uw, "mujoco_renderer", None) or getattr(uw, "renderer", None)
        if r is not None:
            v = getattr(r, "viewer", None)
            if v is not None and hasattr(v, "cam"):
                # mjtCamera.mjCAMERA_FIXED == 2
                v.cam.type = 2
                v.cam.fixedcamid = cam_id
                return True
            if hasattr(r, "set_camera"):
                try:
                    r.set_camera(camera_id=cam_id)
                    return True
                except Exception:
                    pass

        # legacy
        v2 = getattr(uw, "viewer", None)
        if v2 is not None and hasattr(v2, "cam"):
            v2.cam.type = 2
            v2.cam.fixedcamid = cam_id
            return True

    except Exception as e:
        print(f"[WARN] set viewer camera failed: {e}")
    return False


def _table_top_z(env, default=0.42):
    """
    Try to infer the table top Z from the 'table0' geom; fallback to 0.42 (typical Fetch).
    """
    try:
        import mujoco as mj
        uw = env.unwrapped
        sim = getattr(uw, "sim", None)
        model = getattr(sim, "model", None)
        data = getattr(sim, "data", None)
        if model is None or data is None:
            return default
        gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "table0")
        if gid >= 0:
            pos = np.array(model.geom_pos[gid])
            size = np.array(model.geom_size[gid])  # for box: [sx, sy, sz]
            return float(pos[2] + size[2])
    except Exception:
        pass
    return default


def _place_visible_goal_on_table(env, xy=None):
    """
    In FetchReach, the visible 'object' is the target site (green sphere).
    Place it on the table so it's clearly visible in the head camera.
    """
    uw = env.unwrapped
    z_top = _table_top_z(env, default=0.42)
    if xy is None:
        # a spot roughly in the center of the table in world coords
        xy = (1.30, 0.75)
    goal = np.array([xy[0], xy[1], z_top + 0.02], dtype=np.float32)  # slightly above table
    try:
        # Most GR builds let us set env.goal directly
        uw.goal = goal
        # If there's a setter, use it (optional)
        if hasattr(uw, "_set_goal"):
            try:
                uw._set_goal()  # some versions update the site pose here
            except Exception:
                pass
        # Force forward to update visuals
        sim = getattr(uw, "sim", None)
        if sim is not None:
            sim.forward()
    except Exception as e:
        print(f"[WARN] could not set goal site: {e}")


def _render_from_camera(env, cam_name, width=640, height=480):
    """
    Render an offscreen RGB frame from the given camera using gymnasium's renderer.
    """
    uw = env.unwrapped
    r = getattr(uw, "mujoco_renderer", None) or getattr(uw, "renderer", None)
    if r is None:
        raise RuntimeError("mujoco_renderer not available on this env build")

    # Try to set the renderer camera & size
    try:
        if hasattr(r, "set_camera"):
            r.set_camera(camera=cam_name)  # some builds accept camera name
    except TypeError:
        try:
            # or by id (we’ll compute id in _try_set_viewer_camera anyway)
            pass
        except Exception:
            pass
    try:
        if hasattr(r, "set_render_size"):
            r.set_render_size(width, height)
    except Exception:
        pass

    # Render RGB array
    try:
        img = r.render("rgb_array")
    except TypeError:
        img = r.render()
    return img


def _save_png(img, path: str):
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
        return
    except Exception:
        pass
    # fallback: matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(path, img)
    except Exception as e:
        raise RuntimeError(f"Could not save image to {path}: {e}")


# ---- main demo ----

def main():
    out_dir = Path("experiments/headcam_demo")
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_path = out_dir / "headcam_frame.png"

    # Live window if you want to see it; we’ll also render offscreen once to save a PNG.
    env = gym.make("FetchReach-v4", render_mode="human")  # GUI on
    obs, info = env.reset(seed=0)

    cam_name, cam_id = _find_head_or_fixed_cam(env)
    print(f"[INFO] Using camera: {cam_name} (id={cam_id})")

    # Place the visible goal marker onto the table so it's obvious in the view
    _place_visible_goal_on_table(env)

    # Try to lock the window viewer to that camera
    if not _try_set_viewer_camera(env, cam_name):
        print("[WARN] Could not set GUI viewer to the requested camera; it may show default view.")

    # Also grab an offscreen frame from the same camera and save it
    try:
        img = _render_from_camera(env, cam_name, width=640, height=480)
        _save_png(img, frame_path.as_posix())
        print(f"[INFO] Saved offscreen frame to: {frame_path}")
    except Exception as e:
        print(f"[WARN] Offscreen render failed: {e}")

    # Keep the window up for a few seconds with no-op actions
    t_end = time.time() + 20
    while time.time() < t_end:
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, rew, terminated, truncated, info = env.step(action)
        # human window refresh
        try:
            env.render()
        except Exception:
            pass
        if terminated or truncated:
            env.reset()

    env.close()
    print("[DONE] Closed environment.")


if __name__ == "__main__":
    main()
