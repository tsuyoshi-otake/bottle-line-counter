"""Line-crossing state machine operating on observed tracking positions.

Coordinates and hysteresis are in source-image pixels, time is video seconds.
Signed distance is cross(line_end-line_start, point-line_start)/line_length.
direction=+1 counts negative -> positive; -1 counts positive -> negative.
For a vertical top-to-bottom line, direction=-1 counts left -> right.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class _Identity:
    canonical_id: int
    aliases: set[int]
    point: np.ndarray
    bbox: np.ndarray
    time: float
    distance: float
    observations: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    armed: bool = False
    counted: bool = False
    crossing: tuple[float, np.ndarray, float] | None = None


class LineCounter:
    """One count per physical track identity after a confirmed forward crossing.

    Lost predictions are ignored. An object must be seen on the approach side
    beyond hysteresis and then on the departure side beyond hysteresis. Objects
    initially on the line are not counted until a full observed approach occurs.

    Identity reconciliation is a bounded spatial/motion heuristic, not guaranteed
    re-identification. It only joins one missing identity to one new ID when
    proximity, size and direction agree and the match is sufficiently unique.
    Dense, indistinguishable bottles can remain ambiguous; measure on real video.
    """

    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any):
        cfg = dict(config or {})
        cfg.update(kwargs)
        self.line = np.asarray(cfg.get("line", [[320, 0], [320, 480]]), dtype=float)
        if self.line.shape != (2, 2) or not np.all(np.isfinite(self.line)):
            raise ValueError("line must be two finite pixel coordinates")
        self.delta = self.line[1] - self.line[0]
        self.length = float(np.linalg.norm(self.delta))
        if self.length <= 1e-9:
            raise ValueError("Counting line must have nonzero length")
        self.direction = int(cfg.get("direction", -1))
        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        self.hysteresis_px = float(cfg.get("hysteresis_px", 5.0))
        self.max_gap_s = float(cfg.get("max_gap_s", 0.8))
        self.id_switch_radius_px = float(cfg.get("id_switch_radius_px", 18.0))
        self.id_switch_window_s = float(cfg.get("id_switch_window_s", 0.5))
        self.id_switch_uniqueness_px = float(cfg.get("id_switch_uniqueness_px", 5.0))
        self.anchor = str(cfg.get("anchor", "center"))
        if self.anchor not in ("center", "bottom_center"):
            raise ValueError("anchor must be center or bottom_center")
        if self.hysteresis_px <= 0 or self.max_gap_s < 0:
            raise ValueError("hysteresis_px must be positive and max_gap_s nonnegative")
        if min(self.id_switch_radius_px, self.id_switch_window_s, self.id_switch_uniqueness_px) < 0:
            raise ValueError("Identity reconciliation settings must be nonnegative")
        self.reset()

    @property
    def count(self) -> int:
        return len(self.events)

    @property
    def counted_ids(self) -> set[int]:
        return {alias for entity in self._identities.values() if entity.counted for alias in entity.aliases}

    def reset(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._identities: dict[int, _Identity] = {}
        self._aliases: dict[int, int] = {}
        self._timestamp: float | None = None
        self.stats = {"identity_reconciliations": 0, "ambiguous_reconciliations": 0,
                      "gap_resets": 0, "outside_segment": 0}

    def _point(self, bbox: np.ndarray) -> np.ndarray:
        y = bbox[3] if self.anchor == "bottom_center" else (bbox[1] + bbox[3]) / 2
        return np.array([(bbox[0] + bbox[2]) / 2, y], dtype=float)

    def _distance(self, point: np.ndarray) -> float:
        relative = point - self.line[0]
        return self.direction * float(self.delta[0] * relative[1] - self.delta[1] * relative[0]) / self.length

    def _reconcile(self, tid: int, bbox: np.ndarray, point: np.ndarray,
                   timestamp: float, observed_ids: set[int], used_entities: set[int],
                   new_points: dict[int, np.ndarray]) -> _Identity | None:
        if self.id_switch_radius_px == 0 or self.id_switch_window_s == 0:
            return None
        candidates = []
        for entity in self._identities.values():
            gap = timestamp - entity.time
            if (entity.canonical_id in used_entities or entity.aliases & observed_ids or
                    gap <= 0 or gap > min(self.max_gap_s, self.id_switch_window_s) or entity.observations < 2):
                continue
            predicted = entity.point + entity.velocity * gap
            residual = float(np.linalg.norm(point - predicted))
            if residual > self.id_switch_radius_px:
                continue
            # Require uniqueness in both directions. If two new tracks are
            # similarly close to this missing identity, neither gets to steal
            # it merely because it appeared first in the input list.
            alternatives = [float(np.linalg.norm(other - predicted))
                            for other_id, other in new_points.items() if other_id != tid]
            if alternatives and min(alternatives) - residual < self.id_switch_uniqueness_px:
                self.stats["ambiguous_reconciliations"] += 1
                continue
            sizes_old = np.maximum(entity.bbox[2:] - entity.bbox[:2], 1e-6)
            sizes_new = np.maximum(bbox[2:] - bbox[:2], 1e-6)
            if np.max(np.maximum(sizes_old / sizes_new, sizes_new / sizes_old)) > 1.8:
                continue
            # Reject a strong opposite-direction jump. A stopped line is allowed.
            displacement = point - entity.point
            if np.linalg.norm(entity.velocity) > 2 and np.dot(displacement, entity.velocity) < -self.hysteresis_px * np.linalg.norm(entity.velocity):
                continue
            candidates.append((residual, entity))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            return None
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < self.id_switch_uniqueness_px:
            self.stats["ambiguous_reconciliations"] += 1
            return None
        entity = candidates[0][1]
        entity.aliases.add(tid)
        self._aliases[tid] = entity.canonical_id
        self.stats["identity_reconciliations"] += 1
        return entity

    def update(self, tracks: list[dict[str, Any]], timestamp: float) -> list[dict[str, Any]]:
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._timestamp is not None and timestamp < self._timestamp:
            raise ValueError("Timestamp moved backwards; reset counter before seeking")
        self._timestamp = timestamp
        observed = [t for t in tracks if t.get("observed", True) and t.get("confirmed", True)]
        observed_ids = {int(t["id"]) for t in observed}
        if len(observed_ids) != len(observed):
            raise ValueError("Track IDs must be unique within a frame")
        new_points = {int(t["id"]): self._point(np.asarray(t["bbox"], dtype=float))
                      for t in observed if int(t["id"]) not in self._aliases}
        used_entities: set[int] = set()
        new_events: list[dict[str, Any]] = []
        for track in observed:
            tid = int(track["id"])
            bbox = np.asarray(track["bbox"], dtype=float)
            if bbox.shape != (4,) or not np.all(np.isfinite(bbox)) or np.any(bbox[2:] <= bbox[:2]):
                raise ValueError("Track bbox must be a positive finite xyxy box")
            point = self._point(bbox)
            distance = self._distance(point)
            canonical = self._aliases.get(tid)
            entity = self._identities.get(canonical) if canonical is not None else None
            if entity is None:
                entity = self._reconcile(tid, bbox, point, timestamp, observed_ids, used_entities, new_points)
            if entity is None:
                entity = _Identity(tid, {tid}, point, bbox, timestamp, distance,
                                   armed=distance <= -self.hysteresis_px)
                self._identities[tid] = entity
                self._aliases[tid] = tid
                used_entities.add(tid)
                continue
            if entity.canonical_id in used_entities:
                # A previously aliased ID and its replacement both resurfaced.
                # Do not process a physical identity twice in the same frame.
                continue
            used_entities.add(entity.canonical_id)
            gap = timestamp - entity.time
            if gap > self.max_gap_s:
                entity.armed = False
                entity.crossing = None
                self.stats["gap_resets"] += 1
            elif gap > 0 and entity.armed and entity.distance < 0 <= distance:
                alpha = -entity.distance / max(distance - entity.distance, 1e-12)
                cross_point = entity.point + alpha * (point - entity.point)
                line_parameter = float(np.dot(cross_point - self.line[0], self.delta)) / (self.length ** 2)
                cross_time = entity.time + alpha * gap
                entity.crossing = (cross_time, cross_point, line_parameter)
            if distance <= -self.hysteresis_px:
                entity.armed = True
                entity.crossing = None
            elif distance >= self.hysteresis_px and entity.armed:
                if entity.crossing is not None and not entity.counted:
                    cross_time, cross_point, line_parameter = entity.crossing
                    if -1e-9 <= line_parameter <= 1 + 1e-9:
                        entity.counted = True
                        event = {
                            "event_id": self.count + 1, "track_id": tid,
                            "canonical_id": entity.canonical_id, "timestamp": float(cross_time),
                            "confirmed_at": timestamp, "point": cross_point.tolist(),
                            "direction": self.direction, "count": self.count + 1,
                            "score": float(track.get("score", 1.0)),
                            "aliases": sorted(entity.aliases),
                        }
                        self.events.append(event)
                        new_events.append(event)
                    else:
                        self.stats["outside_segment"] += 1
                entity.armed = False
                entity.crossing = None
            if gap > 1e-9:
                velocity = (point - entity.point) / gap
                entity.velocity = velocity if entity.observations == 1 else 0.7 * velocity + 0.3 * entity.velocity
            entity.point, entity.bbox = point, bbox
            entity.time, entity.distance = timestamp, distance
            entity.observations += 1
        return new_events
