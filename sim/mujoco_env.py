# sim/mujoco_env.py
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Any, List

import numpy as np

# Be defensive about the OpenGL backend (common Windows gotcha)
os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL", "glfw").strip().lower() or "glfw"
if os.environ["MUJOCO_GL"] not in {"glfw", "egl", "osmesa"}:
    os.environ["MUJOCO_GL"] = "glfw"

try:
    import gymnasium as gym
except Exception as e:
    raise RuntimeError("Please `pip install gymnasium` in your active environment.") from e

try:
    import mujoco as mj
except Exception as e:
    raise RuntimeError("Please `pip install mujoco` (>=2.3) in your active environment.") from e


@dataclass
class CameraConfig:
    width: int = 384
    height: int = 384
    fov: float = 45.0
    cam_name: str = "main_cam"


class MujocoSim:
    """
    Thin wrapper around a Gymnasium MuJoCo env that:
      - Resolves a fixed camera by name (default 'main_cam')
      - Renders RGB frames from that camera
      - Converts pixels -> world by intersecting the ray with the *actual Fetch table top*
    """

    def __init__(
        self,
        env_id: str,
        camera: CameraConfig = CameraConfig(),
        strict_camera: bool = True,
        max_episode_steps: Optional[int] = None,
        **env_kwargs,
    ) -> None:
        self.env_id = env_id
        self.camera = camera
        self.strict_camera = bool(strict_camera)
        self._closed = False

        # We always build with rgb_array so offscreen perception works everywhere.
        # (If you also want a GUI, your caller should create a *second* env with render_mode='human')
        make_kwargs = dict(render_mode="rgb_array")
        if max_episode_steps is not None:
            make_kwargs["max_episode_steps"] = int(max_episode_steps)
        make_kwargs.update(env_kwargs)

        # Create env
        self.env = gym.make(env_id, **make_kwargs)
        self.unwrapped = self.env.unwrapped

        # Resolve camera id from the loaded model
        self._cam_id = self._resolve_camera_id(self.camera.cam_name)

        # Cache table top z once (Fetch-native)
        self._table_z = self._detect_table_top_z()
        print(f"[INFO] [{self.__class__.__name__}] using camera='{self.camera.cam_name}' (id={self._cam_id}); table_top_z={self._table_z:.3f}")

    # -------------------------
    # Public API
    # -------------------------
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            try:
                obs, info = self.env.reset(seed=seed)
            except TypeError:
                # older gym versions
                obs = self.env.reset()
                info = {}
        else:
            obs, info = self.env.reset()
        # Forward once so model/world transforms are current
        self._forward()
        return obs, info

    def step(self, action):
        return self.env.step(action)

    def close(self):
        if not self._closed:
            try:
                self.env.close()
            finally:
                self._closed = True

    # -------------------------
    # Rendering
    # -------------------------
    def render_rgb(self) -> np.ndarray:
        """
        Render an RGB frame from the configured fixed camera using MuJoCo's
        native off-screen renderer. Compatible with multiple mujoco-python APIs.
        """
        # Make sure transforms are current
        self._forward()

        model, data = self._model_data()

        import mujoco as mj
        W = int(self.camera.width)
        H = int(self.camera.height)

        renderer = mj.Renderer(model, W, H)
        try:
            ok = False

            # 1) Newer API: update_scene(data, camera=<int or str>)
            try:
                renderer.update_scene(data, camera=int(self._cam_id))
                ok = True
            except TypeError:
                # Some builds want positional arg, not keyword
                try:
                    renderer.update_scene(data, int(self._cam_id))
                    ok = True
                except Exception:
                    ok = False
            except Exception:
                ok = False

            # 2) Fallback: force scene.mjvCamera to fixed and set fixedcamid,
            #    then call update_scene(data) with no camera arg.
            if not ok:
                try:
                    # renderer.scene is an mj.MjvScene with .cam (mjvCamera)
                    scene = renderer.scene
                    if hasattr(scene, "cam"):
                        scene.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                        scene.cam.fixedcamid = int(self._cam_id)
                    renderer.update_scene(data)
                    ok = True
                except Exception:
                    ok = False

            if not ok:
                raise RuntimeError("Could not select fixed camera for off-screen render.")

            rgb = renderer.render()
        finally:
            try:
                renderer.close()
            except Exception:
                del renderer

        if not (isinstance(rgb, np.ndarray) and rgb.ndim == 3):
            raise RuntimeError("MuJoCo off-screen renderer did not return an RGB image.")
        return rgb



    # -------------------------
    # Pixel -> world (intersect with table top)
    # -------------------------
    def pixel_to_world_on_table(self, u_px: float, v_px: float) -> Optional[np.ndarray]:
        """
        Cast a ray from active camera through pixel (u,v) and intersect with the
        Fetch table's *top* plane z = z_table. Returns (x,y,z) world coords or None.
        """
        z_plane = float(self._table_z)

        model, data = self._model_data()
        cam_id = int(self._cam_id)

        # Camera origin & orientation in world
        origin, R = self._camera_pose_world(model, data, cam_id)

        # Simple pinhole intrinsics (square pixels assumption)
        W = int(self.camera.width)
        H = int(self.camera.height)
        fovy_deg = float(self.camera.fov)
        # fallback to model fovy if not provided
        if not (fovy_deg > 0.0):
            try:
                fovy_deg = float(model.cam_fovy[cam_id])
            except Exception:
                fovy_deg = 45.0
        fovy = np.deg2rad(fovy_deg)
        fy = (H * 0.5) / np.tan(fovy * 0.5)
        fx = fy

        # Pixel center -> ray in camera coords (OpenGL-style: +x right, +y up, -z forward)
        x = (u_px - (W - 1) * 0.5)
        y = ((H - 1) * 0.5 - v_px)
        z = -fx
        d_cam = np.array([x, y, z], dtype=np.float64)
        d_cam = d_cam / np.linalg.norm(d_cam)

        # Camera -> world; R columns are camera world axes (right, up, forward)
        d_world = R @ d_cam
        d_world = d_world / np.linalg.norm(d_world)

        # Intersect with plane z = z_plane
        denom = d_world[2]
        if abs(denom) < 1e-9:
            return None
        t = (z_plane - origin[2]) / denom
        if t <= 0:
            return None
        p_world = origin + t * d_world
        return p_world.astype(np.float32)

    # -------------------------
    # Internals
    # -------------------------
    def _resolve_camera_id(self, cam_name: str) -> int:
        model, _ = self._model_data()
        # Map name->id via MuJoCo (fixed camera)
        cid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            # list available for debugging
            cams = self._list_cameras(model)
            msg = f"Camera '{cam_name}' not found in model. Available cameras: {cams}"
            if self.strict_camera:
                raise RuntimeError(msg)
            print(f"[WARN] {msg}. Using camera id 0.")
            cid = 0
        return int(cid)

    def _list_cameras(self, model) -> List[str]:
        names: List[str] = []
        for i in range(int(model.ncam)):
            try:
                nm = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, i)
            except Exception:
                nm = None
            names.append(nm if nm else str(i))
        return names

    def _model_data(self) -> Tuple[Any, Any]:
        uw = self.unwrapped
        model = getattr(uw, "model", None) or getattr(getattr(uw, "sim", None), "model", None)
        data = getattr(uw, "data", None) or getattr(getattr(uw, "sim", None), "data", None)
        if model is None or data is None:
            raise RuntimeError("Could not access MuJoCo model/data from the env.")
        return model, data

    def _forward(self):
        # Advance sim->model transforms (for xpose arrays to be valid)
        uw = self.unwrapped
        sim = getattr(uw, "sim", None)
        if sim is not None and hasattr(sim, "forward"):
            sim.forward()

    def _camera_pose_world(self, model, data, cam_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (origin, R) with origin in world and R as world rotation matrix for the camera.
        """
        # Preferred: runtime pose (accounts for any attached body transforms)
        try:
            origin = np.array(data.cam_xpos[cam_id], dtype=np.float64)          # (3,)
            xmat = np.array(data.cam_xmat[cam_id].reshape(3, 3), dtype=np.float64)
            return origin, xmat
        except Exception:
            # Fallback: model parameters (for world-attached cameras this is OK)
            origin = np.array(model.cam_pos[cam_id], dtype=np.float64)
            quat = np.array(model.cam_quat[cam_id], dtype=np.float64)  # (w, x, y, z)
            w, x, y, z = quat
            xmat = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
                [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
            ], dtype=np.float64)
            return origin, xmat

    def _detect_table_top_z(self) -> float:
        """
        Return the z of the top surface of the Fetch table in world coordinates.

        In your installed XML, the table lives under body name 'table0' with an *unnamed* box geom.
        We use the body world position + its first geom's size_z to compute the top height.
        If not found, fall back to scanning for a large box, else a conservative default 0.42.
        """
        try:
            model, data = self._model_data()

            # Preferred: look up body 'table0' directly
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "table0")
            if bid >= 0:
                # first geom index attached to this body
                gid = int(model.body_geomadr[bid])
                sz = np.array(model.geom_size[gid], dtype=float)  # (sx, sy, sz)
                z_top = float(data.xpos[bid][2] + sz[2])
                return z_top

            # Fallback: scan for a "big rectangular table" box
            best = None
            for gid in range(int(model.ngeom)):
                if int(model.geom_type[gid]) != mj.mjtGeom.mjGEOM_BOX:
                    continue
                sx, sy, sz = map(float, model.geom_size[gid])
                if sx >= 0.4 and sy >= 0.2 and sz >= 0.15:
                    bid = int(model.geom_bodyid[gid])
                    z_top = float(data.xpos[bid][2] + sz)
                    best = z_top if (best is None or z_top > best) else best
            if best is not None:
                return float(best)
        except Exception:
            pass

        # Safe default for Fetch table height if all else fails
        return 0.42
