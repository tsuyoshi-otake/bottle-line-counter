"""Observed-box tracking with robust, confidence-aware velocity estimation.

The v1 association and hard distance bound remain unchanged. A single noisy
box, especially a low-confidence partial detection, must not set a large motion
extrapolation that transfers an already-counted identity to a following bottle.
This implementation estimates velocity from a short history of reliable boxes.
It is an original small tracker, not an implementation of OC-SORT or ByteTrack.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .motion import MotionTracker, _center


class RobustMotionTracker(MotionTracker):
    """Use median pairwise slopes of recent high-confidence observations.

    Low-confidence matches can recover an existing track and are still exposed
    as observations. They do not change its velocity. Sudden box-size changes
    are also excluded from the velocity history. Predictions alone never count.
    No direction is hard-coded: sustained reversal and restart remain possible.
    Units are source-image pixels and video seconds.
    """

    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any):
        cfg = dict(config or {})
        cfg.update(kwargs)
        self.velocity_window_s = float(cfg.get("velocity_window_s", .4))
        self.velocity_min_span_s = float(cfg.get("velocity_min_span_s", .06))
        self.velocity_size_ratio = float(cfg.get("velocity_size_ratio", 1.6))
        self.velocity_history_size = int(cfg.get("velocity_history_size", 15))
        self.max_speed_px_s = float(cfg.get("max_speed_px_s", 2000.))
        if (not np.isfinite([self.velocity_window_s, self.velocity_min_span_s,
                             self.velocity_size_ratio, self.max_speed_px_s]).all()
                or self.velocity_window_s <= 0
                or not 0 < self.velocity_min_span_s <= self.velocity_window_s
                or self.velocity_size_ratio < 1 or self.velocity_history_size < 3
                or self.max_speed_px_s <= 0):
            raise ValueError("Invalid robust velocity configuration")
        super().__init__(cfg)

    def reset(self) -> None:
        super().reset()
        self._histories: dict[int, deque] = {}
        self._reliable_sizes: dict[int, np.ndarray] = {}

    def _append(self, track, timestamp, box):
        history = self._histories.setdefault(
            track.id, deque(maxlen=self.velocity_history_size))
        while history and timestamp - history[0][0] > self.velocity_window_s:
            history.popleft()
        if not history or timestamp > history[-1][0] + 1e-9:
            history.append((float(timestamp), _center(box).copy()))
        self._reliable_sizes[track.id] = np.maximum(box[2:] - box[:2], 1e-6)
        slopes = []
        for i, (ta, ca) in enumerate(history):
            for tb, cb in list(history)[i + 1:]:
                if tb - ta >= self.velocity_min_span_s - 1e-9:
                    slopes.append((cb - ca) / (tb - ta))
        if slopes:
            velocity = np.median(np.asarray(slopes), axis=0)
            speed = float(np.linalg.norm(velocity))
            if speed > self.max_speed_px_s:
                velocity *= self.max_speed_px_s / speed
            track.velocity = velocity
            track.velocity_ready = True
        else:
            # A long gap can leave only this new reliable observation. The
            # previous velocity has no support in the current short history.
            track.velocity = np.zeros(2,dtype=float)
            track.velocity_ready = False

    def _observe(self, track, detection, timestamp):
        previous_velocity = track.velocity.copy()
        previous_ready = track.velocity_ready
        size = np.maximum(detection[2:4] - detection[:2], 1e-6)
        reference = self._reliable_sizes.get(track.id)
        shape_stable = (reference is None or float(np.max(np.maximum(
            size / reference, reference / size))) <= self.velocity_size_ratio)
        super()._observe(track, detection, timestamp)
        track.velocity = previous_velocity
        track.velocity_ready = previous_ready
        if detection[4] >= self.high_threshold and shape_stable:
            self._append(track, timestamp, detection[:4])
        elif track.id in self._histories:
            # Stale samples cannot influence a later reacquisition indefinitely.
            history = self._histories[track.id]
            while history and timestamp - history[0][0] > self.velocity_window_s:
                history.popleft()
            if not history:
                self._reliable_sizes.pop(track.id, None)
                track.velocity = np.zeros(2,dtype=float)
                track.velocity_ready = False

    def update(self, detections, timestamp):
        result = super().update(detections, timestamp)
        live_ids = {track.id for track in self._tracks}
        for track_id in set(self._histories) - live_ids:
            self._histories.pop(track_id, None)
            self._reliable_sizes.pop(track_id, None)
        for track in self._tracks:
            if track.id not in self._histories and track.observed:
                self._append(track, timestamp, track.last_detection)
        return result
