"""
Extract the FetchReach MuJoCo XML from gymnasium-robotics, add or update a <camera name='main_cam' .../>
with the dataset-matching parameters, and save as a custom XML for use in your workspace.

Usage:
    python extract_fetchreach_with_camera.py [output_path.xml]

- Requires gymnasium and mujoco installed.
- Default output: fetchreach_custom.xml in current directory.
"""
import sys
import os
from pathlib import Path
import xml.etree.ElementTree as ET

# Camera parameters to match dataset
CAM_NAME = "main_cam"
CAM_POS = "0.0 -0.35 0.55"
CAM_LOOKAT = "0.0 0.0 0.15"
CAM_FOV = "45"

# Try to import gymnasium and mujoco
try:
    import gymnasium as gym
    import gymnasium_robotics  # <-- Ensure Fetch envs are registered
    import mujoco
except ImportError:
    print("[ERROR] gymnasium, gymnasium-robotics, and mujoco must be installed.")
    sys.exit(1)


def _find_fetchreach_asset_path_from_pkg() -> Path | None:
    """Best-effort search inside gymnasium_robotics package for FetchReach XML asset.

    We look for a file named 'reach.xml' (or 'fetchreach.xml' as a fallback) under an 'assets' path
    that also contains 'fetch' in its directory components.
    """
    try:
        import importlib.util
    except Exception:
        return None

    spec = importlib.util.find_spec("gymnasium_robotics")
    if not spec or not spec.submodule_search_locations:
        return None

    pkg_dir = Path(list(spec.submodule_search_locations)[0])

    candidates = []
    for root, dirs, files in os.walk(pkg_dir):
        # Only consider asset folders
        root_norm = root.replace("\\", "/").lower()
        if "assets" not in root_norm:
            continue
        if "fetch" not in root_norm:
            continue
        for fname in files:
            lower = fname.lower()
            if lower in ("reach.xml", "fetchreach.xml"):
                candidates.append(Path(root) / fname)

    # Prefer reach.xml if both exist
    if candidates:
        # Sort to make reach.xml preferred
        candidates.sort(key=lambda p: (p.name.lower() != "reach.xml", len(str(p))))
        return candidates[0]

    return None


def _read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def get_fetchreach_xml():
    """Get the FetchReach MuJoCo XML string.

    1) Try extracting from a live env (varies across gymnasium-robotics versions).
    2) Fallback: locate the asset XML within the installed gymnasium_robotics package and read it.
    """
    # First attempt: create the env and try to locate XML via attributes
    try:
        env = gym.make("FetchReach-v4")
    except Exception as e:
        env = None
        print(f"[WARN] Could not instantiate FetchReach-v4 via gym.make: {e}")

    if env is not None:
        try:
            # Try to get the XML string (modern gymnasium)
            if hasattr(env.unwrapped, 'model') and hasattr(env.unwrapped.model, 'xml'):
                return env.unwrapped.model.xml
            elif hasattr(env.unwrapped, 'model') and hasattr(env.unwrapped.model, 'get_xml'):
                return env.unwrapped.model.get_xml()
            elif hasattr(env.unwrapped, 'sim') and hasattr(env.unwrapped.sim, 'model'):
                model = env.unwrapped.sim.model
                if hasattr(model, 'get_xml'):
                    return model.get_xml()
                elif hasattr(model, 'xml'):
                    return model.xml
                else:
                    xml_path = getattr(model, 'xml_path', None)
                    if xml_path and os.path.exists(xml_path):
                        return _read_text(Path(xml_path))
            else:
                # Try to get the XML from env.model if present (some gymnasium-robotics versions)
                if hasattr(env, 'model') and hasattr(env.model, 'xml'):
                    return env.model.xml
                elif hasattr(env, 'model') and hasattr(env.model, 'get_xml'):
                    return env.model.get_xml()
        finally:
            try:
                env.close()
            except Exception:
                pass

    # Fallback: search the installed package for the asset file
    print("[INFO] Falling back to locate FetchReach XML inside gymnasium_robotics package assets...")
    asset_path = _find_fetchreach_asset_path_from_pkg()
    if asset_path and asset_path.exists():
        print(f"[INFO] Found asset XML: {asset_path}")
        return _read_text(asset_path)

    raise RuntimeError(
        "Could not extract XML from FetchReach env or locate it in gymnasium_robotics assets."
    )


def patch_camera(xml_str):
    # Parse XML
    root = ET.fromstring(xml_str)
    worldbody = root.find('worldbody')
    if worldbody is None:
        raise RuntimeError("No <worldbody> found in XML.")
    # Remove any existing camera with the same name
    for cam in list(worldbody.findall('camera')):
        if cam.attrib.get('name') == CAM_NAME:
            worldbody.remove(cam)
    # Add new camera
    cam_elem = ET.Element('camera', {
        'name': CAM_NAME,
        'pos': CAM_POS,
        'lookat': CAM_LOOKAT,
        'fovy': CAM_FOV
    })
    # Insert camera as first child (before any bodies)
    worldbody.insert(0, cam_elem)
    # Return pretty XML string
    return ET.tostring(root, encoding='unicode')


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "fetchreach_custom.xml"
    print(f"[INFO] Extracting FetchReach XML and patching camera → {out_path}")
    xml = get_fetchreach_xml()
    xml_patched = patch_camera(xml)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(xml_patched)
    print(f"[DONE] Wrote patched XML to {out_path}\nYou can now use this as a custom MuJoCo model.")


if __name__ == "__main__":
    main()
