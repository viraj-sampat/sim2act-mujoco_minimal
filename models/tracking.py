# Usage: python models/tracking.py to run a simple tracker self-test.
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from sim2act.geometry import iou_xywh


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    label: Optional[str] = None
    score: float = 0.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    age: int = 0
    miss: int = 0

    def predict(self) -> None:
        self.bbox = self.bbox + self.velocity
        self.age += 1
        self.miss += 1

    def update(self, bbox: np.ndarray, score: float, beta: float) -> None:
        delta = bbox - self.bbox
        self.velocity = beta * self.velocity + (1.0 - beta) * delta
        self.bbox = bbox
        self.score = score
        self.age += 1
        self.miss = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.5, velocity_beta: float = 0.8, max_age: int = 5, class_gating: bool = True):
        self.iou_threshold = iou_threshold
        self.velocity_beta = velocity_beta
        self.max_age = max_age
        self.class_gating = class_gating
        self.tracks: Dict[int, Track] = {}
        self.next_id: int = 0

    def update(self, detections: List[Dict]) -> List[Dict]:
        matches = self._associate(detections)
        updated_tracks = []
        assigned = set()
        for track_id, det_idx in matches.items():
            track = self.tracks[track_id]
            det = detections[det_idx]
            bbox = np.array(det["bbox"], dtype=np.float32)
            track.update(bbox, det.get("score", 0.0), self.velocity_beta)
            track.label = det.get("class")
            assigned.add(det_idx)
            updated_tracks.append(self._pack(track))
        for track_id, track in list(self.tracks.items()):
            if track_id not in matches:
                track.predict()
                if track.miss <= self.max_age:
                    updated_tracks.append(self._pack(track, predicted=True))
                else:
                    self.tracks.pop(track_id, None)
        for idx, det in enumerate(detections):
            if idx in assigned:
                continue
            track = Track(
                track_id=self.next_id,
                bbox=np.array(det["bbox"], dtype=np.float32),
                label=det.get("class"),
                score=det.get("score", 0.0),
            )
            self.tracks[self.next_id] = track
            self.next_id += 1
            updated_tracks.append(self._pack(track))
        return sorted(updated_tracks, key=lambda t: t["track_id"])

    def _associate(self, detections: List[Dict]) -> Dict[int, int]:
        matches: Dict[int, int] = {}
        if not self.tracks or not detections:
            return matches
        iou_matrix = np.zeros((len(self.tracks), len(detections)), dtype=np.float32)
        track_ids = list(self.tracks.keys())
        for ti, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for di, det in enumerate(detections):
                if self.class_gating and track.label is not None and det.get("class") is not None and track.label != det.get("class"):
                    continue
                iou_matrix[ti, di] = iou_xywh(track.bbox, det["bbox"])
        while True:
            ti, di = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            if iou_matrix[ti, di] < self.iou_threshold:
                break
            track_id = track_ids[ti]
            matches[track_id] = di
            iou_matrix[ti, :] = -1
            iou_matrix[:, di] = -1
        return matches

    def _pack(self, track: Track, predicted: bool = False) -> Dict:
        return {
            "track_id": track.track_id,
            "bbox": track.bbox.tolist(),
            "class": track.label,
            "score": float(track.score),
            "age": track.age,
            "predicted": predicted,
        }


if __name__ == "__main__":
    tracker = IoUTracker()
    frame0 = [
        {"bbox": [100, 100, 40, 40], "score": 0.9, "class": "box"},
        {"bbox": [220, 120, 50, 50], "score": 0.8, "class": "sphere"},
    ]
    frame1 = [
        {"bbox": [108, 102, 40, 40], "score": 0.88, "class": "box"},
        {"bbox": [228, 125, 50, 50], "score": 0.82, "class": "sphere"},
    ]
    print("Frame 0", tracker.update(frame0))
    print("Frame 1", tracker.update(frame1))
