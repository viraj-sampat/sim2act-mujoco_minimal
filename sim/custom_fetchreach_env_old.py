"""
Custom FetchReach environment that loads a patched MuJoCo XML containing a camera named 'main_cam'.

Use register_fetchreach_with_xml(xml_path) to register an env ID you can pass to gym.make.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import sys

try:
    import gymnasium as gym
    from gymnasium.envs.registration import register
    import gymnasium_robotics  # noqa: F401 - ensure Fetch envs are registered
except Exception as e:  # pragma: no cover - runtime dependency
    gym = None
    register = None  # type: ignore
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None

# --- Robustly import the FetchReach base class ---
_BaseReach = None
_import_attempts: list[str] = []
_candidates = [
    # Common modern/legacy locations and class names
    "gymnasium_robotics.envs.fetch.reach.FetchReachEnv",
    "gymnasium_robotics.envs.fetch.reach.MujocoFetchReachEnv",
    "gymnasium_robotics.envs.fetch.fetch_reach.FetchReachEnv",
    "gymnasium_robotics.envs.fetch.fetch_reach.MujocoFetchReachEnv",
    "gymnasium_robotics.envs.fetch.env.FetchReachEnv",
    "gymnasium_robotics.envs.fetch.env.MujocoFetchReachEnv",
    "gymnasium_robotics.envs.fetch.FetchReachEnv",
    "gymnasium_robotics.envs.fetch.MujocoFetchReachEnv",
    "gymnasium_robotics.envs.FetchReachEnv",
    "gymnasium_robotics.envs.MujocoFetchReachEnv",
]
for _path in _candidates:
    try:
        _mod, _cls = _path.rsplit(".", 1)
        _BaseReach = __import__(_mod, fromlist=[_cls]).__dict__[_cls]
        break
    except Exception as e:
        _import_attempts.append(f"{_path}: {e}")
        _BaseReach = None

if _BaseReach is None:
    _import_err_msg = (
        "Could not import FetchReachEnv from gymnasium-robotics.\n" +
        "Attempted import paths:\n" + "\n".join(_import_attempts) +
        "\nPlease verify gymnasium-robotics is installed and compatible."
    )
    raise ImportError(_import_err_msg)

# Shared module-level storage for XML path (factory fallback)
_XML_PATH: Optional[str] = None


def _find_fetch_assets_root() -> Optional[Path]:
    """Locate gymnasium_robotics' Fetch assets directory (contains shared.xml, robot.xml)."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("gymnasium_robotics")
        if not spec or not spec.submodule_search_locations:
            return None
        pkg_dir = Path(list(spec.submodule_search_locations)[0])
    except Exception:
        return None
    candidates: list[Path] = []
    for p in pkg_dir.rglob("shared.xml"):
        # Prefer paths that contain 'assets' and 'fetch'
        s = str(p.parent).replace("\\", "/").lower()
        if "assets" in s and "fetch" in s:
            candidates.append(p.parent)
    # Fallbacks: look for robot.xml
    if not candidates:
        for p in pkg_dir.rglob("robot.xml"):
            s = str(p.parent).replace("\\", "/").lower()
            if "assets" in s and "fetch" in s:
                candidates.append(p.parent)
    if not candidates:
        return None
    # Choose shortest path (likely the canonical one)
    candidates.sort(key=lambda x: len(str(x)))
    return candidates[0]


def _ensure_resolved_xml(xml_path: Path) -> Path:
    """Rewrite relative <include file="..."> paths to absolute paths under Fetch assets.
    Also rewrites <compiler meshdir=… texturedir=…> to absolute asset paths.
    Additionally, replaces unsupported camera attributes (e.g., lookat) with an equivalent
    orientation using a computed quaternion, to be compatible across MuJoCo versions.
    Writes a sibling file with suffix '.resolved.xml' and returns its path.
    If no changes are needed or assets root not found, returns the original path.
    """
    try:
        import xml.etree.ElementTree as ET
    except Exception:
        return xml_path

    assets_root = _find_fetch_assets_root()
    if assets_root is None:
        print("[WARN custom_fetchreach_env] Could not locate gymnasium_robotics Fetch assets root; using XML as-is.")
        return xml_path

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print(f"[WARN custom_fetchreach_env] Failed to parse XML for include rewrite: {e}")
        return xml_path

    changed = False

    # Helper: compute quat (w x y z) to make camera look towards target from pos
    def _vec3_from_attr(val: str) -> Optional[tuple[float, float, float]]:
        try:
            xs = [float(s) for s in val.replace(",", " ").split() if s.strip()]
            if len(xs) >= 3:
                return float(xs[0]), float(xs[1]), float(xs[2])
        except Exception:
            return None
        return None

    def _normalize(v):
        import math
        n = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
        if n < 1e-12:
            return (0.0, 0.0, 1.0)
        return (v[0]/n, v[1]/n, v[2]/n)

    def _cross(a, b):
        return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

    def _mat_to_quat(R):
        # Convert 3x3 rotation matrix (with columns = camera axes in world) to quat (w, x, y, z)
        import math
        r00, r01, r02 = R[0]
        r10, r11, r12 = R[1]
        r20, r21, r22 = R[2]
        tr = r00 + r11 + r22
        if tr > 0.0:
            S = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * S
            qx = (r21 - r12) / S
            qy = (r02 - r20) / S
            qz = (r10 - r01) / S
        elif (r00 > r11) and (r00 > r22):
            S = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
            qw = (r21 - r12) / S
            qx = 0.25 * S
            qy = (r01 + r10) / S
            qz = (r02 + r20) / S
        elif r11 > r22:
            S = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
            qw = (r02 - r20) / S
            qx = (r01 + r10) / S
            qy = 0.25 * S
            qz = (r12 + r21) / S
        else:
            S = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
            qw = (r10 - r01) / S
            qx = (r02 + r20) / S
            qy = (r12 + r21) / S
            qz = 0.25 * S
        # Normalize
        n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
        return (qw/n, qx/n, qy/n, qz/n)

    # Rewrite compiler directories to absolute
    comp = root.find("compiler")
    if comp is not None:
        try:
            assets_base = assets_root.parent  # .../envs/assets
            meshdir_abs = (assets_base / "stls" / "fetch").resolve()
            texturedir_abs = (assets_base / "textures").resolve()
            prev_mesh = comp.attrib.get("meshdir")
            prev_tex = comp.attrib.get("texturedir")
            comp.set("meshdir", meshdir_abs.as_posix())
            comp.set("texturedir", texturedir_abs.as_posix())
            print(f"[DEBUG custom_fetchreach_env] rewrite compiler dirs: meshdir {prev_mesh} -> {meshdir_abs} | texturedir {prev_tex} -> {texturedir_abs}")
            changed = True
        except Exception as e:
            print(f"[WARN custom_fetchreach_env] compiler dir rewrite failed: {e}")

    # Rewrite all <include file="..."> recursively
    try:
        for inc in root.iter("include"):
            f = inc.attrib.get("file")
            if not f:
                continue
            p = Path(f)
            if not p.is_absolute():
                abs_f = (assets_root / p.name).resolve()
                if abs_f.exists():
                    print(f"[DEBUG custom_fetchreach_env] rewrite include: {f} -> {abs_f}")
                    inc.set("file", abs_f.as_posix())
                    changed = True
                else:
                    print(f"[WARN custom_fetchreach_env] include target not found under assets: {f}")
    except Exception as e:
        print(f"[WARN custom_fetchreach_env] include rewrite failed: {e}")

    # Replace unsupported camera lookat with quat orientation (keep fovy/pos)
    try:
        for cam in root.iter("camera"):
            if "lookat" in cam.attrib:
                pos_attr = cam.attrib.get("pos", None)
                lookat_attr = cam.attrib.get("lookat", None)
                if pos_attr and lookat_attr:
                    pos = _vec3_from_attr(pos_attr)
                    tgt = _vec3_from_attr(lookat_attr)
                    if pos and tgt:
                        # Build camera axes in world: forward = -dir, right = up x forward, up = forward x right
                        dirv = _normalize((tgt[0]-pos[0], tgt[1]-pos[1], tgt[2]-pos[2]))
                        fwd = (-dirv[0], -dirv[1], -dirv[2])
                        up_ref = (0.0, 0.0, 1.0)
                        # If nearly colinear, choose alternate up
                        cross_mag = _cross(up_ref, fwd)
                        if abs(cross_mag[0]) + abs(cross_mag[1]) + abs(cross_mag[2]) < 1e-6:
                            up_ref = (0.0, 1.0, 0.0)
                        right = _normalize(_cross(up_ref, fwd))
                        up = _cross(fwd, right)
                        # Rotation matrix columns are the camera axes in world frame
                        R = ((right[0], up[0], fwd[0]),
                             (right[1], up[1], fwd[1]),
                             (right[2], up[2], fwd[2]))
                        qw, qx, qy, qz = _mat_to_quat(R)
                        cam.set("quat", f"{qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f}")
                        # Remove unsupported lookat
                        del cam.attrib["lookat"]
                        print(f"[DEBUG custom_fetchreach_env] rewrote camera '{cam.attrib.get('name','')}' lookat -> quat")
                        changed = True
                else:
                    # If lookat present but invalid, just drop it to satisfy schema
                    del cam.attrib["lookat"]
                    print("[WARN custom_fetchreach_env] dropped invalid camera lookat attribute (missing pos/target)")
                    changed = True
    except Exception as e:
        print(f"[WARN custom_fetchreach_env] camera lookat->quat rewrite failed: {e}")

    if not changed:
        return xml_path

    out_path = xml_path.with_suffix(".resolved.xml")
    try:
        tree.write(out_path, encoding="unicode")
        print(f"[DEBUG custom_fetchreach_env] wrote resolved XML: {out_path}")
        return out_path
    except Exception as e:
        print(f"[WARN custom_fetchreach_env] Failed writing resolved XML: {e}")
        return xml_path


def _debug_list_cameras(env) -> Optional[list[str]]:
    try:
        uw = getattr(env, "unwrapped", env)
        # Prefer modern mujoco model path
        model = getattr(uw, "model", None)
        names: list[str] = []
        if model is not None:
            try:
                import mujoco as mj  # type: ignore
            except Exception:
                mj = None  # type: ignore
            ncam = int(getattr(model, "ncam", 0))
            for i in range(ncam):
                nm = None
                if mj is not None:
                    try:
                        nm = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, i)  # type: ignore[attr-defined]
                    except Exception:
                        nm = None
                if not nm:
                    try:
                        nm = model.cam_name[i].decode() if hasattr(model.cam_name[i], 'decode') else str(model.cam_name[i])
                    except Exception:
                        nm = f"{i}"
                names.append(str(nm))
            return names
        # mujoco-py fallback
        sim = getattr(uw, "sim", None)
        if sim is not None and hasattr(sim, "model"):
            m = sim.model
            try:
                import mujoco as mj  # type: ignore
            except Exception:
                mj = None  # type: ignore
            ncam = int(getattr(m, "ncam", 0))
            for i in range(ncam):
                nm = None
                if mj is not None:
                    try:
                        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i)  # type: ignore[attr-defined]
                    except Exception:
                        nm = None
                names.append(str(nm) if nm else str(i))
            return names
    except Exception:
        return None
    return None


def _make_fetchreach_maincam_env(**kwargs):
    """Factory to build FetchReach env using the patched XML path.

    Tries multiple known constructor kwarg names to forward the XML path.
    """
    if _BaseReach is None:
        raise RuntimeError("gymnasium-robotics FetchReachEnv class not available")
    xml_path = FetchReachMainCamEnv.MODEL_XML_PATH or _XML_PATH
    print(f"[DEBUG custom_fetchreach_env] factory called. resolved xml_path={xml_path}")
    if not xml_path:
        raise RuntimeError("Patched XML path not configured before factory call")

    # Best-effort: also patch the defining module constants if present
    try:
        modname = getattr(_BaseReach, "__module__", None)
        modules_to_patch = []
        if modname:
            modules_to_patch.append(modname)
        # Also patch common modules that supply model_path to the base env
        modules_to_patch.extend([
            "gymnasium_robotics.envs.fetch.reach",
            "gymnasium_robotics.envs.fetch.fetch_env",
        ])
        for mn in modules_to_patch:
            try:
                mod = sys.modules.get(mn) or __import__(mn, fromlist=["*"])
            except Exception:
                continue
            for name in ("MODEL_XML_PATH", "MODEL_PATH", "MODEL_XML", "XML_PATH"):
                try:
                    setattr(mod, name, xml_path)
                    print(f"[DEBUG custom_fetchreach_env] set {mn}.{name} -> {xml_path}")
                except Exception:
                    pass
    except Exception as e:
        print(f"[WARN custom_fetchreach_env] failed to set module MODEL_XML_PATH: {e}")

    # First try explicit ctor kwargs
    ctor_errors: list[str] = []
    for key in ("model_xml_path", "model_path", "xml_path"):
        try:
            print(f"[DEBUG custom_fetchreach_env] trying ctor kwarg '{key}' -> {xml_path}")
            env = _BaseReach(**{**kwargs, key: xml_path})
            try:
                cams = _debug_list_cameras(env)
                print(f"[DEBUG custom_fetchreach_env] constructed env with '{key}'. cameras={cams}")
                if cams is not None and 'main_cam' not in cams:
                    print("[WARN custom_fetchreach_env] 'main_cam' not found in cameras list after ctor.")
            except Exception:
                pass
            return env
        except TypeError as e:
            ctor_errors.append(f"{key}: {e}")
        except Exception as e:
            ctor_errors.append(f"{key}: {e}")

    # Fallback: set attributes some versions read
    print("[DEBUG custom_fetchreach_env] ctor kwargs failed, trying attribute fallbacks")
    try:
        setattr(_BaseReach, "MODEL_XML_PATH", xml_path)
    except Exception:
        pass
    try:
        env = _BaseReach(**kwargs)
        # As a last resort, try to patch env attributes (used by some variants)
        try:
            setattr(env, "MODEL_XML_PATH", xml_path)
            setattr(env, "model_xml_path", xml_path)
        except Exception:
            pass
        try:
            cams = _debug_list_cameras(env)
            print(f"[DEBUG custom_fetchreach_env] constructed env via fallback. cameras={cams}")
            if cams is not None and 'main_cam' not in cams:
                print("[WARN custom_fetchreach_env] 'main_cam' not found in cameras list after fallback.")
        except Exception:
            pass
        return env
    except Exception as e:
        raise RuntimeError(
            "Failed to construct FetchReach with custom XML. Tried ctor kwargs (" + 
            ", ".join(ctor_errors) + ") and attribute fallbacks. Last error: " + str(e)
        )


class FetchReachMainCamEnv(_BaseReach):  # type: ignore[misc]
    """Subclass of Gymnasium Robotics FetchReachEnv that ensures custom MODEL_XML_PATH is used."""
    MODEL_XML_PATH: Optional[str] = None

    def __init__(self, **kwargs):
        # Prefer factory path; keep subclass init for backward compatibility
        if not self.MODEL_XML_PATH and not _XML_PATH:
            raise RuntimeError(
                "FetchReachMainCamEnv.MODEL_XML_PATH not set. Call register_fetchreach_with_xml first."
            )
        print(f"[DEBUG custom_fetchreach_env] subclass __init__ called. deferring to base. kwargs={list(kwargs.keys())}")
        # Defer to base init without forcing xml here, factory handles xml when registered via callable
        super().__init__(**kwargs)


def register_fetchreach_with_xml(xml_path: Optional[str] = None, env_id: str = "FetchReachMainCam-v4") -> str:
    """Register a custom FetchReach env that loads the provided XML.

    If xml_path is None, defaults to scenes/fetchreach_custom.xml (falls back to ./fetchreach_custom.xml).
    Returns the (possibly amended) env_id you can pass to gym.make.
    """
    if gym is None or register is None:
        raise RuntimeError(
            f"gymnasium is required to register envs. Import error: {_IMPORT_ERROR}"
        )

    # Default to the generated XML under scenes/
    if not xml_path:
        candidate = Path("scenes/fetchreach_custom.xml")
        if not candidate.exists():
            alt = Path("fetchreach_custom.xml")
            xml_path = str(alt.resolve()) if alt.exists() else str(candidate.resolve())
        else:
            xml_path = str(candidate.resolve())

    xml_path = str(Path(xml_path).resolve())
    print(f"[DEBUG custom_fetchreach_env] register_fetchreach_with_xml -> xml_path={xml_path}")
    if not Path(xml_path).exists():
        raise FileNotFoundError(f"Patched XML not found: {xml_path}")

    # Resolve include paths to absolute asset files if needed
    resolved_path = _ensure_resolved_xml(Path(xml_path))
    if resolved_path.as_posix() != Path(xml_path).as_posix():
        print(f"[DEBUG custom_fetchreach_env] using resolved XML for registration: {resolved_path}")
        xml_path = str(resolved_path)

    # Preload/validate XML with mujoco to expose include issues and list cameras
    try:
        import mujoco as mj  # type: ignore
        print("[DEBUG custom_fetchreach_env] attempting mj.MjModel.from_xml_path pre-load…")
        _mdl = mj.MjModel.from_xml_path(xml_path)  # type: ignore[attr-defined]
        try:
            ncam = int(getattr(_mdl, "ncam", 0))
            cams = []
            for i in range(ncam):
                try:
                    nm = mj.mj_id2name(_mdl, mj.mjtObj.mjOBJ_CAMERA, i)  # type: ignore[attr-defined]
                except Exception:
                    nm = None
                cams.append(nm if nm is not None else str(i))
            print(f"[DEBUG custom_fetchreach_env] XML pre-load OK. cameras={cams}")
        except Exception:
            print("[DEBUG custom_fetchreach_env] XML pre-load OK. (camera names unavailable)")
        del _mdl
    except Exception as e:
        print(f"[WARN custom_fetchreach_env] XML pre-load failed: {e}")

    # Configure subclass and factory with the given path
    FetchReachMainCamEnv.MODEL_XML_PATH = xml_path
    global _XML_PATH
    _XML_PATH = xml_path

    # If ID is already registered, reuse it; else register a new one.
    try:
        gym.spec(env_id)  # type: ignore[attr-defined]
        print(f"[DEBUG custom_fetchreach_env] env id already registered: {env_id}")
        return env_id
    except Exception:
        pass

    # Some versions require max_episode_steps; default for FetchReach-v4 is 50
    try:
        print(f"[DEBUG custom_fetchreach_env] registering env id={env_id} with callable entry_point")
        register(
            id=env_id,
            entry_point=_make_fetchreach_maincam_env,
            max_episode_steps=50,
        )
    except Exception:
        # If registration fails (e.g., ID clash), append a suffix
        env_id = env_id.replace("-v", "-custom-v") if "-v" in env_id else env_id + "-custom"
        print(f"[DEBUG custom_fetchreach_env] retry registering with id={env_id}")
        register(
            id=env_id,
            entry_point=_make_fetchreach_maincam_env,
            max_episode_steps=50,
        )
    return env_id
