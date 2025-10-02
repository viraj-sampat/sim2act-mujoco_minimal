#!/usr/bin/env python3
"""
Extract FetchReach MJCF from gymnasium-robotics, add camera 'main_cam',
and save as a custom XML. Also supports writing a '.resolved.xml' copy with
absolute include/asset paths.

Usage:
  python extract_fetchreach_with_camera.py [output_path.xml]

Defaults to: scenes/fetchreach_custom.xml
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import xml.etree.ElementTree as ET

# Camera params (tune as needed)
CAM_NAME  = "main_cam"
CAM_POS   = "0.0 -0.35 0.55"
CAM_EULER = "-35 0 0"
CAM_FOV   = "45"

print(f"[INFO] Python: {sys.executable}")

try:
    import gymnasium as gym
    import gymnasium_robotics  # noqa
except Exception as e:
    print("[ERROR] Please `pip install gymnasium gymnasium-robotics` in this conda env.")
    raise

def _pkg_root() -> Path | None:
    import importlib.util
    spec = importlib.util.find_spec("gymnasium_robotics")
    if not spec or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])

def _find_fetch_assets_root() -> Path | None:
    root = _pkg_root()
    if not root:
        return None
    # Look for the directory that contains shared.xml and robot.xml for fetch
    for p in root.rglob("shared.xml"):
        s = str(p.parent).replace("\\", "/").lower()
        if "assets" in s and "fetch" in s:
            if (p.parent / "robot.xml").exists():
                return p.parent
    return None

def _find_reach_xml_in_pkg() -> Path | None:
    root = _pkg_root()
    if not root:
        return None
    best = None
    for dirpath, _, files in os.walk(root):
        dn = dirpath.replace("\\", "/").lower()
        if "assets" not in dn or "fetch" not in dn:
            continue
        for f in files:
            if f.lower() == "reach.xml":
                cand = Path(dirpath) / f
                if best is None or len(str(cand)) < len(str(best)):
                    best = cand
    return best

def _read_text(p: Path) -> str:
    with open(p, "r", encoding="utf-8") as fh:
        return fh.read()

def get_fetchreach_xml_text() -> str:
    # Try instantiating the env (works for some builds)
    try:
        env = gym.make("FetchReach-v4")
    except Exception:
        env = None
    if env is not None:
        try:
            uw = getattr(env, "unwrapped", env)
            model = getattr(uw, "model", None)
            if model is not None:
                if hasattr(model, "get_xml"): return model.get_xml()
                if hasattr(model, "xml"):     return model.xml
            sim = getattr(uw, "sim", None)
            if sim is not None and hasattr(sim, "model"):
                mdl = sim.model
                if hasattr(mdl, "get_xml"): return mdl.get_xml()
                if hasattr(mdl, "xml"):     return mdl.xml
                path = getattr(mdl, "xml_path", None)
                if path and Path(path).exists():
                    return _read_text(Path(path))
        finally:
            try: env.close()
            except Exception: pass

    # Fallback to packaged asset
    asset = _find_reach_xml_in_pkg()
    if not asset or not asset.exists():
        raise RuntimeError("Could not locate FetchReach reach.xml in gymnasium_robotics.")
    print(f"[INFO] Using package asset: {asset}")
    return _read_text(asset)

def add_or_replace_main_cam(xml_text: str) -> ET.ElementTree:
    import numpy as np
    root = ET.fromstring(xml_text)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("No <worldbody> in XML")

    # ---- table0: center-top (world) ----
    table_body = next((b for b in worldbody.iter("body") if b.attrib.get("name") == "table0"), None)
    if table_body is None:
        table_pos = np.array([1.30, 0.75, 0.20], dtype=np.float64)
        table_sz  = np.array([0.25, 0.35, 0.20], dtype=np.float64)
    else:
        table_pos = np.fromstring(table_body.attrib.get("pos", "1.30 0.75 0.20"), sep=" ", dtype=np.float64)
        g = next(iter(table_body.findall("geom")), None)
        table_sz = (np.fromstring(g.attrib["size"], sep=" ", dtype=np.float64)
                    if (g is not None and "size" in g.attrib)
                    else np.array([0.25, 0.35, 0.20], dtype=np.float64))

    z_top = float(table_pos[2] + table_sz[2])
    table_center_top = np.array([table_pos[0], table_pos[1], z_top], dtype=np.float64)

    # ====== Place camera: from table center, go along -X (robot side), then up ======
    # Use your preferred values; these reproduce the good view you shared.
    dist_from_center = 0.25    # meters along -X from the table center (toward robot)
    height_above     = 0.45    # meters above the tabletop

    # World axes in this asset: +X toward table, +Z up. We want -X offset.
    offset = np.array([-dist_from_center, 0.0, 0.0], dtype=np.float64)
    up     = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    cam_pos = table_center_top + offset + up * height_above
    look    = table_center_top

    # ---- Build look-at rotation -> quaternion (w,x,y,z) ----
    f = (look - cam_pos); f /= np.linalg.norm(f)       # forward
    r = np.cross(f, up);  r /= np.linalg.norm(r)       # right
    u = np.cross(r, f)                                 # up
    R = np.column_stack([r, u, -f])

    def mat2quat(R):
        m00, m01, m02 = R[0]; m10, m11, m12 = R[1]; m20, m21, m22 = R[2]
        t = m00 + m11 + m22
        if t > 0:
            s = (t + 1.0) ** 0.5 * 2
            w = 0.25 * s; x = (m21 - m12) / s; y = (m02 - m20) / s; z = (m10 - m01) / s
        elif (m00 > m11) and (m00 > m22):
            s = (1.0 + m00 - m11 - m22) ** 0.5 * 2
            w = (m21 - m12) / s; x = 0.25 * s; y = (m01 + m10) / s; z = (m02 + m20) / s
        elif m11 > m22:
            s = (1.0 - m00 + m11 - m22) ** 0.5 * 2
            w = (m02 - m20) / s; x = (m01 + m10) / s; y = 0.25 * s; z = (m12 + m21) / s
        else:
            s = (1.0 - m00 - m11 + m22) ** 0.5 * 2
            w = (m10 - m01) / s; x = (m02 + m20) / s; y = (m12 + m21) / s; z = 0.25 * s
        return np.array([w, x, y, z], dtype=np.float64)

    quat = mat2quat(R)

    # ---- Replace/create camera element ----
    for c in list(worldbody.findall("camera")):
        if c.attrib.get("name") == "main_cam":
            worldbody.remove(c)
    cam = ET.Element("camera", {
        "name": "main_cam",
        "pos":  f"{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}",
        "quat": f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}",
        "fovy": "70",
    })
    worldbody.insert(0, cam)
    return ET.ElementTree(root)



def write_with_optional_resolution(tree: ET.ElementTree, out_xml: Path, write_resolved=True) -> Path:
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml, encoding="unicode")
    print(f"[DONE] Wrote {out_xml}")

    if not write_resolved:
        return out_xml

    assets_root = _find_fetch_assets_root()
    if not assets_root:
        print("[WARN] Could not find fetch assets root in package; skipping resolution.")
        return out_xml

    root = tree.getroot()
    changed = False

    # Resolve <include file="…">
    for inc in root.iter("include"):
        f = inc.attrib.get("file")
        if not f:
            continue
        p = Path(f)
        if not p.is_absolute():
            guess = (assets_root / p.name).resolve()
            if guess.exists():
                inc.set("file", guess.as_posix())
                changed = True

    # Resolve compiler meshdir/texturedir to absolute
    comp = root.find("compiler")
    if comp is not None:
        for attr in ("meshdir", "texturedir"):
            v = comp.attrib.get(attr)
            if v:
                pv = Path(v)
                if not pv.is_absolute():
                    absdir = (assets_root / pv).resolve()
                    if absdir.exists():
                        comp.set(attr, absdir.as_posix())
                        changed = True

    if changed:
        resolved = out_xml.with_suffix(".resolved.xml")
        ET.ElementTree(root).write(resolved, encoding="unicode")
        print(f"[DONE] Wrote {resolved} (absolute includes/asset dirs)")
        return resolved
    else:
        print("[INFO] No resolution changes needed.")
        return out_xml

def main():
    out_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scenes/fetchreach_custom.xml")
    out_arg = out_arg.resolve()

    print(f"[INFO] Extracting & patching → {out_arg}")
    xml_in  = get_fetchreach_xml_text()
    tree    = add_or_replace_main_cam(xml_in)  # Fetch-native: no dataset plane/object
    final_p = write_with_optional_resolution(tree, out_arg, write_resolved=True)
    print(f"[INFO] Final XML path to use: {final_p}")

if __name__ == "__main__":
    main()
