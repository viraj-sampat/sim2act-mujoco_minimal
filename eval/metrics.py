# Usage: python eval/metrics.py --logs experiments/
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import median
from typing import Dict, List

import numpy as np
from tabulate import tabulate

from sim2act.config import load_config
from sim2act.geometry import iou_xywh
from sim2act.io import read_jsonl, ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.torch_utils import Detection, compute_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute perception / grounding / control metrics")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--logs", type=str, default="experiments")
    return parser.parse_args()


def load_ground_truth(data_dir: Path):
    boxes = {}
    for rec in read_jsonl(data_dir / "boxes.jsonl"):
        boxes[rec["frame"]] = rec["objects"]
    captions = {}
    for rec in read_jsonl(data_dir / "captions.jsonl"):
        captions.setdefault(rec["frame"], []).append(rec)
    split = json.loads((data_dir / "split.json").read_text())
    return boxes, captions, split


def evaluate_detection(det_path: Path, gt_boxes: Dict[str, List[Dict]], split: Dict[str, List[str]]) -> Dict:
    frames_test = sorted(set(split.get("test", [])))
    frame_id_map = {frame: idx for idx, frame in enumerate(frames_test)}
    targets = {}
    for frame in frames_test:
        objs = gt_boxes.get(frame, [])
        targets[frame_id_map[frame]] = [
            {"bbox": obj["bbox"], "label": label_from_class(obj.get("class"))}
            for obj in objs
        ]
    preds = []
    for rec in read_jsonl(det_path):
        frame = rec.get("frame")
        if frame not in frame_id_map:
            continue
        image_id = frame_id_map[frame]
        for obj in rec.get("objects", []):
            preds.append(
                Detection(
                    image_id=image_id,
                    bbox=obj["bbox"],
                    score=float(obj.get("score", 0.0)),
                    label=label_from_class(obj.get("class")),
                )
            )
    map50, per_class = compute_map(preds, targets, num_classes=3)
    return {"map50": map50, "per_class": per_class}


def label_from_class(name: str) -> int:
    mapping = {"box": 0, "cylinder": 1, "sphere": 2}
    return mapping.get(name, 0)


def evaluate_grounding(ground_path: Path, captions: Dict[str, List[Dict]], split: Dict[str, List[str]], gt_boxes: Dict[str, List[Dict]]) -> float:
    frames_test = set(split.get("test", []))
    gt_lookup = {frame: {obj["id"]: obj for obj in objs} for frame, objs in gt_boxes.items()}
    caption_map = {frame: captions.get(frame, []) for frame in frames_test}
    total = 0
    correct = 0
    for rec in read_jsonl(ground_path):
        frame = rec.get("frame")
        if frame not in frames_test:
            continue
        total += 1
        grounded = rec.get("grounded")
        if not grounded:
            continue
        candidates = caption_map.get(frame, [])
        matched = next((cap for cap in candidates if cap["text"] == rec.get("text")), None)
        if not matched:
            continue
        obj_id = int(matched.get("object_id", -1))
        gt_obj = gt_lookup.get(frame, {}).get(obj_id)
        if not gt_obj:
            continue
        gt_bbox = gt_obj.get("bbox")
        if gt_bbox and iou_xywh(gt_bbox, grounded["bbox"]) >= 0.5:
            correct += 1
    return correct / max(total, 1)


def evaluate_control(log_path: Path, cfg) -> Dict:
    records = list(read_jsonl(log_path))
    if not records:
        return {"success": 0.0, "ttr": None, "latencies": []}
    radius = cfg["control"]["success_radius"]
    hold = cfg["control"]["success_hold"]
    success = False
    counter = 0
    ttr = None
    latencies = []
    for rec in records:
        latencies.append(rec.get("dt_ms", 0.0))
        err = np.linalg.norm(rec.get("err", [1.0, 1.0, 1.0]))
        if err < radius:
            counter += 1
            if counter >= hold and ttr is None:
                success = True
                ttr = rec["t"]
        else:
            counter = 0
    return {"success": 1.0 if success else 0.0, "ttr": ttr, "latencies": latencies}


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    arr = np.array(values)
    return float(np.percentile(arr, p))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logger = create_logger("metrics")
    log_config(logger, "Resolved config", cfg)

    data_dir = Path("data")
    gt_boxes, captions, split = load_ground_truth(data_dir)

    logs_dir = Path(args.logs)
    det_metrics = evaluate_detection(logs_dir / "logs" / "perception.jsonl", gt_boxes, split)
    ground_acc = evaluate_grounding(logs_dir / "logs" / "grounded.jsonl", captions, split, gt_boxes)
    pid_metrics = evaluate_control(logs_dir / "logs" / "control_pid.jsonl", cfg)
    diff_metrics = evaluate_control(logs_dir / "logs" / "control_diffusion.jsonl", cfg)

    det_latencies = [rec.get("dt_ms", 0.0) for rec in read_jsonl(logs_dir / "logs" / "perception.jsonl")]
    ground_latencies = [rec.get("dt_ms", 0.0) for rec in read_jsonl(logs_dir / "logs" / "grounded.jsonl")]
    pid_latencies = pid_metrics["latencies"]
    diff_latencies = diff_metrics["latencies"]

    latency_table = {
        "p50": {
            "perception": percentile(det_latencies, 50),
            "grounding": percentile(ground_latencies, 50),
            "control": percentile(pid_latencies + diff_latencies, 50),
        },
        "p90": {
            "perception": percentile(det_latencies, 90),
            "grounding": percentile(ground_latencies, 90),
            "control": percentile(pid_latencies + diff_latencies, 90),
        },
    }
    latency_table["p50"]["end2end"] = latency_table["p50"]["perception"] + latency_table["p50"]["grounding"] + latency_table["p50"]["control"]
    latency_table["p90"]["end2end"] = latency_table["p90"]["perception"] + latency_table["p90"]["grounding"] + latency_table["p90"]["control"]

    table = tabulate([
        ["Perception mAP@0.5", f"{det_metrics['map50']:.3f}"],
        ["Grounding Top-1", f"{ground_acc:.3f}"],
        ["PID Success", f"{pid_metrics['success']:.2f}"],
        ["PID Time-To-Reach", pid_metrics['ttr']],
        ["Diff Success", f"{diff_metrics['success']:.2f}"],
        ["Diff Time-To-Reach", diff_metrics['ttr']],
    ], headers=["Metric", "Value"], tablefmt="github")
    print(table)

    report = {
        "map50": det_metrics["map50"],
        "ap_per_class": {"box": det_metrics["per_class"].get(0, 0.0), "cylinder": det_metrics["per_class"].get(1, 0.0), "sphere": det_metrics["per_class"].get(2, 0.0)},
        "grounding_top1": ground_acc,
        "control": {
            "pid": {"success": pid_metrics["success"], "ttr_mean": pid_metrics["ttr"]},
            "diff": {"success": diff_metrics["success"], "ttr_mean": diff_metrics["ttr"]},
        },
        "latency_ms": latency_table,
    }
    ensure_dir(Path(cfg["reports"]["checkpoints_dir"]).parent)
    with open(Path(cfg["reports"]["report_path"]), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Report written to %s", cfg["reports"]["report_path"])


if __name__ == "__main__":
    main()
