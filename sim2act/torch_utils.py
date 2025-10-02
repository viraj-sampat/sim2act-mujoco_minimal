"""PyTorch helpers for training and evaluation."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np
import torch
from torch import Tensor
from sim2act.geometry import iou_xywh


@dataclass
class Detection:
    image_id: int
    bbox: Sequence[float]
    score: float
    label: int


def match_detections(
    preds: Iterable[Detection],
    targets: Dict[int, List[Dict[str, any]]],
    iou_thr: float = 0.5,
) -> Tuple[List[float], List[int], List[int]]:
    """Return scores, matches (0/1), and labels for global mAP computation."""
    preds_sorted = sorted(preds, key=lambda d: d.score, reverse=True)
    used: Dict[Tuple[int, int], bool] = {}
    scores: List[float] = []
    matches: List[int] = []
    labels: List[int] = []
    for det in preds_sorted:
        scores.append(det.score)
        labels.append(det.label)
        matched = 0
        image_targets = targets.get(det.image_id, [])
        best_iou, best_idx = 0.0, -1
        for idx, tgt in enumerate(image_targets):
            if tgt["label"] != det.label:
                continue
            key = (det.image_id, idx)
            if used.get(key):
                continue
            iou = iou_xywh(det.bbox, tgt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_thr and best_idx >= 0:
            used[(det.image_id, best_idx)] = True
            matched = 1
        matches.append(matched)
    return scores, matches, labels


def average_precision(scores: Sequence[float], matches: Sequence[int], num_gt: int) -> float:
    if num_gt == 0:
        return float("nan")
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    matches_arr = np.asarray(matches)[order]
    tp = matches_arr
    fp = 1 - matches_arr
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(num_gt, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = np.maximum(precisions[i - 1], precisions[i])
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return float(ap)


def compute_map(preds: Iterable[Detection], targets: Dict[int, List[Dict[str, any]]], num_classes: int, iou_thr: float = 0.5) -> Tuple[float, Dict[int, float]]:
    scores, matches, labels = match_detections(preds, targets, iou_thr)
    per_class_scores: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
    per_class_matches: Dict[int, List[int]] = {c: [] for c in range(num_classes)}
    per_class_gt: Dict[int, int] = {c: 0 for c in range(num_classes)}
    for image_targets in targets.values():
        for tgt in image_targets:
            per_class_gt[tgt["label"]] += 1
    for score, match, label in zip(scores, matches, labels):
        per_class_scores[label].append(score)
        per_class_matches[label].append(match)
    per_class_ap: Dict[int, float] = {}
    for cls in range(num_classes):
        ap = average_precision(per_class_scores[cls], per_class_matches[cls], per_class_gt[cls])
        per_class_ap[cls] = 0.0 if math.isnan(ap) else ap
    valid_aps = [ap for ap in per_class_ap.values() if not math.isnan(ap)]
    map50 = float(np.mean(valid_aps)) if valid_aps else 0.0
    return map50, per_class_ap


def get_device(device_str: str | None = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

