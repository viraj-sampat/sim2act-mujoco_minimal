"""
Custom FetchReach env that loads a patched MJCF containing 'main_cam'.

We avoid gymnasium_robotics.envs.fetch.reach.MujocoFetchReachEnv because that
constructor always injects MODEL_XML_PATH='fetch/reach.xml'. Instead, we build
our own class directly on MujocoFetchEnv and explicitly pass model_path to the
custom XML we copy into the package assets.

Works in your 'sim2act-mujoco' conda env on Windows.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import sys, os, shutil

print(f"[INFO] Python: {sys.executable}")

import gymnasium as gym
from gymnasium.envs.registration import register

# -- Import the base Fetch class that accepts model_path --
from gymnasium_robotics.envs.fetch import MujocoFetchEnv

_CAM_REQUIRED = "main_cam"
_XML_RESOLVED_DEFAULT = "scenes/fetchreach_custom.resolved.xml"

# ---------- helpers ----------
def _package_assets_fetch_dir() -> Path:
    import importlib.util
    spec = importlib.util.find_spec("gymnasium_robotics")
    if not spec or not spec.submodule_search_locations:
        raise RuntimeError("gymnasium_robotics not importable")
    pkg_root = Path(list(spec.submodule_search_locations)[0])
    assets_dir = pkg_root / "envs" / "assets"
    fetch_dir = assets_dir / "fetch"
    if not fetch_dir.exists():
        raise FileNotFoundError(f"Fetch assets dir not found: {fetch_dir}")
    return fetch_dir

def _copy_xml_into_assets(xml_resolved_path: str) -> Tuple[Path, str]:
    """Copy custom XML into package assets/fetch as 'reach_custom.xml' and return (abs_path, rel_path)."""
    fetch_dir = _package_assets_fetch_dir()
    target = fetch_dir / "reach_custom.xml"
    shutil.copyfile(xml_resolved_path, target)
    rel = os.path.join("fetch", "reach_custom.xml")  # what the loader expects
    print(f"[INFO] Copied custom XML into assets: {target}")
    return target, rel

def _list_model_cameras(env) -> List[str]:
    names: List[str] = []
    uw = getattr(env, "unwrapped", env)
    model = getattr(uw, "model", None)
    if model is not None:
        try:
            import mujoco as mj
            for i in range(int(getattr(model, "ncam", 0))):
                try:
                    nm = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, i)
                except Exception:
                    nm = None
                names.append(nm if nm is not None else str(i))
            return names
        except Exception:
            pass
    sim = getattr(uw, "sim", None)
    if sim is not None and hasattr(sim, "model"):
        m = sim.model
        try:
            import mujoco as mj
            for i in range(int(getattr(m, "ncam", 0))):
                try:
                    nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i)
                except Exception:
                    nm = None
                names.append(nm if nm is not None else str(i))
        except Exception:
            pass
    return names

# ---------- our custom Reach class ----------
class FetchReachMainCamEnv(MujocoFetchEnv):
    """
    Minimal reimplementation of 'reach' that directly calls MujocoFetchEnv with
    our desired model_path. Other parameters mirror the upstream reach task.
    """
    def __init__(self, reward_type: str = "sparse", **kwargs):
        initial_qpos = {
            "robot0:slide0": 0.4049,
            "robot0:slide1": 0.48,
            "robot0:slide2": 0.0,
        }
        # model_path is injected by the factory via kwargs['model_path']
        super().__init__(
            model_path=kwargs.pop("model_path"),
            has_object=False,
            block_gripper=True,
            n_substeps=20,
            gripper_extra_height=0.2,
            target_in_the_air=True,
            target_offset=0.0,
            obj_range=0.15,
            target_range=0.15,
            distance_threshold=0.05,
            reward_type=reward_type,
            initial_qpos=initial_qpos,
            **kwargs,
        )

# ---------- registration ----------
def register_fetchreach_with_xml(xml_path: str | None = None, env_id: str = "FetchReachMainCam-v4") -> str:
    """
    Copy the resolved XML into the package assets and register a callable-backed env id
    that loads it via model_path='fetch/reach_custom.xml'.
    """
    if not xml_path:
        xml_path = _XML_RESOLVED_DEFAULT
    xml_path = str(Path(xml_path).resolve())
    if not Path(xml_path).exists():
        alt = Path("scenes/fetchreach_custom.xml").resolve()
        if alt.exists():
            xml_path = str(alt)
        else:
            raise FileNotFoundError(f"Patched XML not found: {xml_path}")

    # Pre-validate XML so include/asset errors show early
    try:
        import mujoco as mj
        mdl = mj.MjModel.from_xml_path(xml_path)
        cams = []
        for i in range(int(getattr(mdl, "ncam", 0))):
            try:
                nm = mj.mj_id2name(mdl, mj.mjtObj.mjOBJ_CAMERA, i)
            except Exception:
                nm = None
            cams.append(nm if nm is not None else str(i))
        print(f"[INFO] XML OK @ {xml_path}. Cameras: {cams}")
        del mdl
    except Exception as e:
        print(f"[WARN] Could not pre-load XML with mujoco: {e}")

    # Copy into assets/fetch and compute relative model_path the loader expects
    _, rel_model_path = _copy_xml_into_assets(xml_path)

    # Reuse id if already registered
    try:
        gym.spec(env_id)
        print(f"[INFO] Env id already registered: {env_id}")
        return env_id
    except Exception:
        pass

    def _factory(**kwargs):
        env = FetchReachMainCamEnv(model_path=rel_model_path, **kwargs)
        # (optional) verify camera
        cams = _list_model_cameras(env)
        if cams and "main_cam" not in cams:
            print(f"[WARN] 'main_cam' not found. Cameras in model: {cams}")
        return env

    try:
        register(id=env_id, entry_point=_factory, max_episode_steps=50)
    except Exception:
        env_id = env_id.replace("-v", "-custom-v") if "-v" in env_id else env_id + "-custom"
        register(id=env_id, entry_point=_factory, max_episode_steps=50)

    print(f"[INFO] Registered env id: {env_id}")
    return env_id
