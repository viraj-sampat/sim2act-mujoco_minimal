# Usage: python sim/gen_dataset.py --num 2000 --res 384 --seed 0
from __future__ import annotations
import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import mujoco

from sim2act.config import load_config
from sim2act.geometry import clip_bbox, project_points, xyxy_to_xywh
from sim2act.io import ensure_dir, write_jsonl
from sim2act.logging import create_logger, log_config
from sim2act.random import rng, seed_everything

COLORS = {
    "red": (1.0, 0.1, 0.1, 1.0),
    "green": (0.1, 0.9, 0.2, 1.0),
    "blue": (0.1, 0.2, 0.9, 1.0),
    "yellow": (0.95, 0.95, 0.1, 1.0),
    "magenta": (0.9, 0.1, 0.9, 1.0),
    "cyan": (0.1, 0.9, 0.9, 1.0),
}

SHAPE_SYNONYMS = {
    "box": ["box", "cube", "block"],
    "cylinder": ["cylinder", "can"],
    "sphere": ["sphere", "ball"],
}

@dataclass
class ObjectSpec:
    name: str
    shape: str
    color: str
    size_params: Tuple[float, ...]
    quat: Tuple[float, float, float, float]
    pos: Tuple[float, float, float]


@dataclass
class CameraPose:
    pos: Tuple[float, float, float]
    lookat: Tuple[float, float, float]


@dataclass
class LightConfig:
    dir: Tuple[float, float, float]
    diffuse: Tuple[float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthesize MuJoCo dataset")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--num", type=int, default=None, help="Number of frames")
    parser.add_argument("--res", type=int, default=None, help="Square resolution")
    parser.add_argument("--out", type=str, default=None, help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_objs", type=int, default=6)
    parser.add_argument("--cam-jitter-deg", type=float, default=8.0)
    parser.add_argument("--light-jitter", type=float, default=0.3)
    parser.add_argument("--min_occlusion", type=float, default=0.15)
    parser.add_argument("--save-masks", action="store_true")
    return parser.parse_args()


def quat_from_euler(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> Tuple[float, float, float, float]:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_euler2Quat(quat, np.array([roll, pitch, yaw], dtype=np.float64), "XYZ")
    return tuple(float(q) for q in quat)


def sample_objects(r: np.random.Generator, max_objs: int) -> List[ObjectSpec]:
    num_objects = int(r.integers(2, max_objs + 1))
    colors = list(COLORS.keys())
    r.shuffle(colors)
    colors = colors[:num_objects]
    specs: List[ObjectSpec] = []
    attempts = 0
    while len(specs) < num_objects and attempts < 100:
        attempts += 1
        shape = random.choice(["box", "cylinder", "sphere"])
        color = colors[len(specs)]
        if shape == "box":
            edge = float(r.uniform(0.03, 0.07))
            size = (edge / 2, edge / 2, edge / 2)
        elif shape == "cylinder":
            radius = float(r.uniform(0.015, 0.035))
            height = float(r.uniform(0.03, 0.08))
            size = (radius, height / 2)
        else:
            radius = float(r.uniform(0.015, 0.04))
            size = (radius,)
        x = float(r.uniform(-0.18, 0.18))
        y = float(r.uniform(-0.18, 0.18))
        if shape == "sphere":
            z = size[0]
        elif shape == "cylinder":
            z = size[1]
        else:
            z = size[2]
        yaw = float(r.uniform(-math.pi, math.pi))
        quat = quat_from_euler(0.0, 0.0, yaw)
        spec = ObjectSpec(
            name=f"obj_{len(specs)}",
            shape=shape,
            color=color,
            size_params=size,
            quat=quat,
            pos=(x, y, z),
        )
        if not _intersects(spec, specs):
            specs.append(spec)
    return specs


def _intersects(candidate: ObjectSpec, existing: Sequence[ObjectSpec]) -> bool:
    for other in existing:
        dx = candidate.pos[0] - other.pos[0]
        dy = candidate.pos[1] - other.pos[1]
        dist = math.hypot(dx, dy)
        if dist < 0.05:
            return True
    return False


def jitter_camera(r: np.random.Generator, jitter_deg: float) -> CameraPose:
    base_pos = np.array([0.0, -0.35, 0.55], dtype=np.float32)
    base_look = np.array([0.0, 0.0, 0.15], dtype=np.float32)
    # Use very small jitter for both position and lookat
    pos = base_pos + r.normal(0.0, 0.005, size=3)
    look = base_look + r.normal(0.0, 0.005, size=3)
    return CameraPose(pos=tuple(float(v) for v in pos), lookat=tuple(float(v) for v in look))


def jitter_light(r: np.random.Generator, jitter: float) -> LightConfig:
    base_dir = np.array([0.0, 0.0, -1.0])
    direction = base_dir + r.normal(0.0, jitter, size=3)
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction /= norm
    diffuse = np.clip(1.0 + r.normal(0.0, jitter, size=3), 0.4, 1.2)
    return LightConfig(dir=tuple(direction.tolist()), diffuse=tuple(diffuse.tolist()))


def build_scene(objects: Sequence[ObjectSpec], cam: CameraPose, light: LightConfig) -> str:
    # Calculate forward vector from pos to lookat
    forward = np.array(cam.lookat) - np.array(cam.pos)
    forward = forward / np.linalg.norm(forward)
    # Calculate right vector (assuming world up is [0,0,1])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    # Calculate camera up vector
    up = np.cross(right, forward)
    # Build rotation matrix and convert to quaternion (MuJoCo expects [right, up, -forward])
    R = np.column_stack([right, up, -forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())

    xml_lines = [
        "<mujoco model='tabletop'>",
        "  <compiler angle='degree' coordinate='local'/>",
        "  <option timestep='0.002'/>",
        "  <size nstack='10000'/>",
        "  <asset>",
        "    <texture name='texplane' type='2d' builtin='checker' width='512' height='512' rgb1='0.8 0.8 0.8' rgb2='0.9 0.9 0.9'/>",
        "    <material name='matplane' texture='texplane' texrepeat='4 4'/>",
        "  </asset>",
        "  <worldbody>",
        "    <light name='light0' pos='0 0 2' dir='%.3f %.3f %.3f' diffuse='%.3f %.3f %.3f'/>" % (*light.dir, *light.diffuse),
        "    <camera name='main_cam' pos='%.3f %.3f %.3f' quat='%.5f %.5f %.5f %.5f' fovy='45'/>" % (*cam.pos, *quat),
        "    <body name='table' pos='0 0 0'>",
        "      <geom type='plane' size='0.6 0.6 0.02' material='matplane'/>",
        "    </body>",
    ]
    for obj in objects:
        rgba = COLORS[obj.color]
        xml_lines.append(f"    <body name='{obj.name}' pos='{obj.pos[0]:.4f} {obj.pos[1]:.4f} {obj.pos[2]:.4f}'>")
        if obj.shape == "box":
            size_str = "%.4f %.4f %.4f" % obj.size_params
            xml_lines.append(
                "      <geom name='" + obj.name + "_geom' type='box' size='%s' rgba='%.3f %.3f %.3f %.3f' quat='%.5f %.5f %.5f %.5f'/>"
                % (size_str, *rgba, *obj.quat)
            )
        elif obj.shape == "cylinder":
            size_str = "%.4f %.4f" % obj.size_params
            xml_lines.append(
                "      <geom name='" + obj.name + "_geom' type='cylinder' size='%s' rgba='%.3f %.3f %.3f %.3f' quat='%.5f %.5f %.5f %.5f'/>"
                % (size_str, *rgba, *obj.quat)
            )
        else:
            size_str = "%.4f" % obj.size_params[0]
            xml_lines.append(
                "      <geom name='" + obj.name + "_geom' type='sphere' size='%s' rgba='%.3f %.3f %.3f %.3f'/>"
                % (size_str, *rgba)
            )
        xml_lines.append("    </body>")
    xml_lines.append("  </worldbody>")
    xml_lines.append("</mujoco>")
    return "\n".join(xml_lines)


def compute_intrinsics(model: mujoco.MjModel, res: int) -> np.ndarray:
    fovy = float(model.cam_fovy[0])
    fy = 0.5 * res / math.tan(math.radians(fovy / 2.0))
    fx = fy
    cx = cy = res / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def collect_bbox_info(model: mujoco.MjModel, data: mujoco.MjData, res: int, frame_idx: int) -> Dict[str, Dict[str, np.ndarray]]:
    cam_pos = data.cam_xpos[0]
    cam_rot = data.cam_xmat[0].reshape(3, 3)
    rot_world_cam = cam_rot.T  # Transpose for world-to-camera
    K = compute_intrinsics(model, res)
    info: Dict[str, Dict[str, np.ndarray]] = {}
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if not name or not name.startswith("obj_"):
            continue
        geom_type = model.geom_type[geom_id]
        size = model.geom_size[geom_id]
        xpos = data.geom_xpos[geom_id]
        xmat = data.geom_xmat[geom_id].reshape(3, 3)
        corners = _geom_corners(geom_type, size)
        world_pts = xpos + corners @ xmat.T
        cam_pts = (rot_world_cam @ (world_pts - cam_pos).T).T  # Use transpose for world-to-camera
        mask = cam_pts[:, 2] < -1e-4  # MuJoCo: points in front of camera have negative Z
        if not np.any(mask):
            continue
        projected = project_points(K, cam_pts[mask].T)
        umin, vmin = projected[:, 0].min(), projected[:, 1].min()
        umax, vmax = projected[:, 0].max(), projected[:, 1].max()
        bbox = xyxy_to_xywh([umin, vmin, umax, vmax])
        bbox = clip_bbox(bbox, res, res)
        info[name] = {"bbox": bbox, "geom_type": geom_type}
    return info


def _geom_corners(geom_type: int, size: np.ndarray) -> np.ndarray:
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        sx, sy, sz = size
        return np.array(
            [[sx, sy, sz], [sx, sy, -sz], [sx, -sy, sz], [sx, -sy, -sz],
             [-sx, sy, sz], [-sx, sy, -sz], [-sx, -sy, sz], [-sx, -sy, -sz]],
            dtype=np.float32,
        )
    if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        if size.shape[0] == 2:
            r, h = size
        else:
            r, _, h = size
        return np.array(
            [[r, r, h], [r, -r, h], [-r, r, h], [-r, -r, h],
             [r, r, -h], [r, -r, -h], [-r, r, -h], [-r, -r, -h]],
            dtype=np.float32,
        )
    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        r = size[0]
        samples = []
        for theta in np.linspace(0, np.pi, 4):
            for phi in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                x = r * math.sin(theta) * math.cos(phi)
                y = r * math.sin(theta) * math.sin(phi)
                z = r * math.cos(theta)
                samples.append([x, y, z])
        return np.asarray(samples, dtype=np.float32)
    raise ValueError(f"Unsupported geom type: {geom_type}")


def build_caption(shape: str, color: str, obj_name: str, bbox_pairs: Sequence[Tuple[str, Dict[str, np.ndarray]]], relational: bool) -> str:
    synonyms = SHAPE_SYNONYMS[shape]
    noun = random.choice(synonyms if random.random() < 0.3 else synonyms[:1])
    descriptor = f"{color} {noun}"
    if relational and len(bbox_pairs) > 1:
        if random.random() < 0.5:
            leftmost = min(bbox_pairs, key=lambda kv: kv[1]["bbox"][0])[0]
            if leftmost == obj_name:
                descriptor = f"leftmost {descriptor}"
        else:
            closest = min(bbox_pairs, key=lambda kv: kv[1]["bbox"][0] ** 2 + kv[1]["bbox"][1] ** 2)[0]
            if closest == obj_name:
                descriptor = f"closest {descriptor}"
    if random.random() < 0.5:
        descriptor = f"a photo of a {descriptor}"
    return descriptor


def main() -> None:
    args = parse_args()
    cfg_overrides: Dict[str, Dict[str, Optional[int | str]]] = {"data": {}}
    if args.num is not None:
        cfg_overrides["data"]["n_images"] = args.num
    if args.res is not None:
        cfg_overrides["data"]["image_size"] = args.res
    if args.out is not None:
        cfg_overrides["data"]["output_dir"] = args.out
    cfg = load_config(args.config, overrides=cfg_overrides)
    data_cfg = cfg["data"]
    n_images = int(data_cfg["n_images"])
    res = int(data_cfg["image_size"])
    out_dir = Path(data_cfg.get("output_dir", "data"))

    logger = create_logger("dataset")
    seed_everything(args.seed)
    log_config(
        logger,
        "Resolved config",
        {
            "seed": args.seed,
            "frames": n_images,
            "resolution": res,
            "output": str(out_dir),
            "max_objs": args.max_objs,
        },
    )

    ensure_dir(out_dir / "images")
    scenes_dir = Path("scenes")
    scenes_dir.mkdir(exist_ok=True)
    boxes_records = []
    captions_records = []
    stats_classes = {shape: 0 for shape in SHAPE_SYNONYMS}
    total_objects = 0
    occluded_count = 0

    generator = rng(args.seed)

    renderer = None
    last_model_xml = None
    for frame_idx in tqdm(range(n_images), desc="render"):
        objects = sample_objects(generator, args.max_objs)
        cam_pose = jitter_camera(generator, args.cam_jitter_deg)
        light_cfg = jitter_light(generator, args.light_jitter)
        # Check for NaN/Inf in camera pose or object positions
        cam_ok = np.all(np.isfinite(cam_pose.pos)) and np.all(np.isfinite(cam_pose.lookat))
        objs_ok = all(np.all(np.isfinite(obj.pos)) for obj in objects)
        if not cam_ok or not objs_ok:
            print(f"[WARN] Skipping frame {frame_idx} due to invalid camera or object pose.")
            continue
        xml = build_scene(objects, cam_pose, light_cfg)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        # Only recreate renderer if model changes
        if renderer is not None or xml != last_model_xml:
            if renderer is not None:
                del renderer
                import gc
                gc.collect()
            renderer = mujoco.Renderer(model, width=res, height=res)
            last_model_xml = xml
        renderer.update_scene(data, camera=0)
        rgb = renderer.render()
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        frame_name = f"frame_{frame_idx:06d}.png"
        Image.fromarray(rgb).save(out_dir / "images" / frame_name)
        rgb_is_black = np.all(rgb == 0)
        if rgb_is_black:
            with open(scenes_dir / f"scene_black_{frame_idx:06d}.xml", "w") as f:
                f.write(xml)

        bbox_info = collect_bbox_info(model, data, res, frame_idx)
        if not bbox_info:
            continue
        bbox_pairs = sorted(bbox_info.items(), key=lambda kv: kv[0])
        payload_objects = []
        for obj_id, (name, info) in enumerate(bbox_pairs):
            bbox = info["bbox"].tolist()
            if bbox[2] <= 4 or bbox[3] <= 4:
                continue
            base_name = name
            if base_name.endswith("_geom"):
                base_name = base_name[:-5]
            original_spec = next(o for o in objects if o.name == base_name)
            stats_classes[original_spec.shape] += 1
            total_objects += 1
            payload_objects.append(
                {
                    "id": obj_id,
                    "class": original_spec.shape,
                    "color": original_spec.color,
                    "bbox": bbox,
                }
            )
            captions_records.append(
                {
                    "frame": str((out_dir / "images" / frame_name).as_posix()),
                    "object_id": obj_id,
                    "text": build_caption(
                        original_spec.shape,
                        original_spec.color,
                        name,
                        bbox_pairs,
                        relational=random.random() < 0.2,
                    ),
                }
            )
        if not payload_objects:
            continue
        boxes_records.append(
            {
                "frame": str((out_dir / "images" / frame_name).as_posix()),
                "objects": payload_objects,
            }
        )
        if len(payload_objects) > 1:
            occluded_pairs = 0
            for i in range(len(payload_objects)):
                for j in range(i + 1, len(payload_objects)):
                    bi = payload_objects[i]["bbox"]
                    bj = payload_objects[j]["bbox"]
                    inter_w = max(0.0, min(bi[0] + bi[2] / 2, bj[0] + bj[2] / 2) - max(bi[0] - bi[2] / 2, bj[0] - bj[2] / 2))
                    inter_h = max(0.0, min(bi[1] + bi[3] / 2, bj[1] + bj[3] / 2) - max(bi[1] - bi[3] / 2, bj[1] - bj[3] / 2))
                    inter_area = inter_w * inter_h
                    if inter_area > args.min_occlusion * min(bi[2] * bi[3], bj[2] * bj[3]):
                        occluded_pairs += 1
            if occluded_pairs > 0:
                occluded_count += 1

    write_jsonl(out_dir / "boxes.jsonl", boxes_records)
    write_jsonl(out_dir / "captions.jsonl", captions_records)

    splits = build_splits([rec["frame"] for rec in boxes_records], cfg["data"]["train_val_test"])
    with (out_dir / "split.json").open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    logger.info("Generated %d usable frames", len(boxes_records))
    logger.info("Class frequency: %s", stats_classes)
    logger.info("Average objects/frame: %.2f", total_objects / max(1, len(boxes_records)))
    logger.info("Frames with occlusion >= %.2f: %d", args.min_occlusion, occluded_count)
    if boxes_records:
        logger.info("Example record: %s", json.dumps(boxes_records[0], indent=2))


def build_splits(frames: Sequence[str], ratios: Sequence[float]) -> Dict[str, List[str]]:
    total = len(frames)
    order = list(range(total))
    random.shuffle(order)
    train_n = int(ratios[0] * total)
    val_n = int(ratios[1] * total)
    train_idx = order[:train_n]
    val_idx = order[train_n:train_n + val_n]
    test_idx = order[train_n + val_n:]
    return {
        "train": [frames[i] for i in train_idx],
        "val": [frames[i] for i in val_idx],
        "test": [frames[i] for i in test_idx],
    }


if __name__ == "__main__":
    main()
