"""Timestamp-aware, two-stage detection association for fixed-camera footage.

Detections are Nx5 pixel boxes [x1,y1,x2,y2,confidence]. Hungarian assignment
uses a constant-velocity prediction, box overlap, center distance and size.
High-confidence boxes initialize tracks. Low-confidence boxes may only repair
an existing confirmed track. Lost tracks remain available for a bounded time.

This deliberately small original tracker does not implement the full ByteTrack,
OC-SORT or BoT-SORT algorithms and has no learned appearance/re-ID model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _center(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) * 0.5


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    wh = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(wh[0] * wh[1])
    area_a = float(np.prod(np.maximum(0.0, a[2:] - a[:2])))
    area_b = float(np.prod(np.maximum(0.0, b[2:] - b[:2])))
    return intersection / max(area_a + area_b - intersection, 1e-12)


@dataclass
class _Track:
    id: int
    bbox: np.ndarray
    score: float
    first_seen: float
    last_seen: float
    last_detection: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    hits: int = 1
    age: int = 1
    observed: bool = True
    velocity_ready: bool = False


class MotionTracker:
    """Configurable CPU tracker with monotonically increasing integer IDs.

    Config (seconds and pixels): high_threshold=.45, low_threshold=.10,
    max_lost_s=.8, min_hits=2, max_center_distance=60 (hard pixel bound),
    center_gate_scale=1.1, max_size_ratio=3, velocity_alpha=.7.

    Returned lost predictions have ``observed=False`` and must not create
    line-crossing events. Call ``reset`` on seeks, camera cuts and new videos.
    """

    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any):
        cfg = dict(config or {})
        cfg.update(kwargs)
        self.high_threshold = float(cfg.get("high_threshold", 0.45))
        self.low_threshold = float(cfg.get("low_threshold", 0.10))
        self.max_lost_s = float(cfg.get("max_lost_s", 0.8))
        self.min_hits = int(cfg.get("min_hits", 2))
        self.max_center_distance = float(cfg.get("max_center_distance", 60.0))
        self.center_gate_scale = float(cfg.get("center_gate_scale", 1.1))
        self.max_size_ratio = float(cfg.get("max_size_ratio", 3.0))
        self.velocity_alpha = float(cfg.get("velocity_alpha", 0.7))
        if not 0 <= self.low_threshold <= self.high_threshold <= 1:
            raise ValueError("Require 0 <= low_threshold <= high_threshold <= 1")
        if self.max_lost_s < 0 or self.min_hits < 1:
            raise ValueError("max_lost_s must be nonnegative and min_hits positive")
        if self.max_center_distance <= 0 or self.center_gate_scale <= 0:
            raise ValueError("Association distances must be positive")
        if self.max_size_ratio < 1 or not 0 < self.velocity_alpha <= 1:
            raise ValueError("Invalid size ratio or velocity smoothing")
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._timestamp: float | None = None

    def _assign(self, tracks: list[_Track], detections: np.ndarray, low: bool = False):
        if not tracks or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))
        costs = np.full((len(tracks), len(detections)), 1e6, dtype=float)
        for i, track in enumerate(tracks):
            wh_t = np.maximum(track.bbox[2:] - track.bbox[:2], 1e-6)
            # This is an absolute bound on the predicted-center residual.
            # A tall box must not expand an 80 px configured limit to >500 px:
            # such matches can jump between bottles and invent line crossings.
            gate = min(self.max_center_distance, self.center_gate_scale * float(np.linalg.norm(wh_t)))
            if low:
                gate *= 0.75
            for j, detection in enumerate(detections):
                box = detection[:4]
                wh_d = np.maximum(box[2:] - box[:2], 1e-6)
                ratio = float(np.max(np.maximum(wh_t / wh_d, wh_d / wh_t)))
                distance = float(np.linalg.norm(_center(track.bbox) - _center(box)))
                if ratio > self.max_size_ratio or distance > gate:
                    continue
                overlap = _iou(track.bbox, box)
                # Center prediction can reconnect boxes even after an occlusion
                # with no overlap. Size limits and a hard distance gate bound it.
                costs[i, j] = 0.48 * (1 - overlap) + 0.47 * distance / gate + 0.05 * abs(np.log(ratio))
        rows, cols = linear_sum_assignment(costs)
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if costs[i, j] < 1e5]
        used_t = {i for i, _ in pairs}
        used_d = {j for _, j in pairs}
        return pairs, [i for i in range(len(tracks)) if i not in used_t], [j for j in range(len(detections)) if j not in used_d]

    def _observe(self, track: _Track, detection: np.ndarray, timestamp: float):
        elapsed = timestamp - track.last_seen
        if elapsed > 1e-9:
            velocity = (_center(detection[:4]) - _center(track.last_detection)) / elapsed
            if track.velocity_ready:
                a = self.velocity_alpha
                track.velocity = a * velocity + (1 - a) * track.velocity
            else:
                track.velocity = velocity
                track.velocity_ready = True
        track.bbox = detection[:4].copy()
        track.last_detection = detection[:4].copy()
        track.score = float(detection[4])
        track.last_seen = timestamp
        track.hits += 1
        track.observed = True

    def update(self, detections: Any, timestamp: float) -> list[dict[str, Any]]:
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._timestamp is not None and timestamp < self._timestamp:
            raise ValueError("Timestamp moved backwards; reset tracker before seeking")
        detections = np.asarray(detections, dtype=float)
        if detections.size == 0:
            detections = np.empty((0, 5), dtype=float)
        if detections.ndim != 2 or detections.shape[1] != 5:
            raise ValueError("detections must have shape Nx5")
        if not np.all(np.isfinite(detections)):
            raise ValueError("detections must be finite")
        if len(detections):
            valid = ((detections[:, 2] > detections[:, 0]) &
                     (detections[:, 3] > detections[:, 1]) &
                     (detections[:, 4] >= self.low_threshold) &
                     (detections[:, 4] <= 1.0))
            detections = detections[valid]
        dt = 0.0 if self._timestamp is None else timestamp - self._timestamp
        self._timestamp = timestamp
        # Expire before matching so stale identities cannot be revived arbitrarily.
        self._tracks = [t for t in self._tracks if timestamp - t.last_seen <= self.max_lost_s + 1e-9]
        for track in self._tracks:
            track.age += 1
            track.observed = False
            shift = track.velocity * dt
            track.bbox = track.bbox + np.array([shift[0], shift[1], shift[0], shift[1]])
        high = detections[detections[:, 4] >= self.high_threshold]
        low = detections[detections[:, 4] < self.high_threshold]
        pairs, unmatched_tracks, unmatched_high = self._assign(self._tracks, high)
        for ti, di in pairs:
            self._observe(self._tracks[ti], high[di], timestamp)
        recovery_tracks = [self._tracks[i] for i in unmatched_tracks if self._tracks[i].hits >= self.min_hits]
        pairs_low, _, _ = self._assign(recovery_tracks, low, low=True)
        for ti, di in pairs_low:
            self._observe(recovery_tracks[ti], low[di], timestamp)
        for index in unmatched_high:
            detection = high[index]
            self._tracks.append(_Track(
                id=self._next_id, bbox=detection[:4].copy(), score=float(detection[4]),
                first_seen=timestamp, last_seen=timestamp,
                last_detection=detection[:4].copy(),
            ))
            self._next_id += 1
        return [
            {"id": t.id, "bbox": [float(v) for v in t.bbox], "score": t.score,
             "confirmed": t.hits >= self.min_hits, "observed": t.observed,
             "age": t.age, "hits": t.hits, "last_seen": t.last_seen,
             "velocity": [float(v) for v in t.velocity]}
            for t in self._tracks
        ]
