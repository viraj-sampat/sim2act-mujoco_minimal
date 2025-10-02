"""Geometry helpers for bounding boxes and projections."""
from __future__ import annotations
import math
from typing import Iterable, Sequence
import numpy as np


def xywh_to_xyxy(box: Sequence[float]) -> np.ndarray:
    cx, cy, w, h = box
    half_w, half_h = w / 2.0, h / 2.0
    return np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dtype=np.float32)


def xyxy_to_xywh(box: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    cx, cy = x1 + w / 2.0, y1 + h / 2.0
    return np.array([cx, cy, w, h], dtype=np.float32)


def clip_bbox(box: Sequence[float], width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = xywh_to_xyxy(box)
    x1 = float(np.clip(x1, 0, width - 1))
    y1 = float(np.clip(y1, 0, height - 1))
    x2 = float(np.clip(x2, 0, width - 1))
    y2 = float(np.clip(y2, 0, height - 1))
    if x2 <= x1 or y2 <= y1:
        return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return xyxy_to_xywh([x1, y1, x2, y2])


def bbox_area(box: Sequence[float]) -> float:
    _, _, w, h = box
    return float(max(0.0, w) * max(0.0, h))


def iou_xywh(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(box_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return float(inter / union)


def project_points(K: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Project 3D points in camera frame to pixel coordinates."""
    assert K.shape == (3, 3)
    if points.shape[-1] == 3:
        points = points.T
    x = K @ points
    x[:2] /= x[2:3]
    return x[:2].T


def rotation_matrix(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    x, y, z = axis
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0:
        raise ValueError("Axis vector cannot be zero")
    x, y, z = x / norm, y / norm, z / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float32)

