"""One-to-one directed line-crossing evaluation without net-count cancellation."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .detection import ratios


def _point(event):
    values = event.get("point")
    if values is None and "x" in event and "y" in event:
        values = [event["x"], event["y"]]
    if values is None:
        raise ValueError("Event coordinates are required for spatially gated matching.")
    point = np.asarray(values, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Event point must contain two finite pixel coordinates.")
    return point


def evaluate_events(predicted_events: list[dict], gt_events: list[dict], *,
                    line: dict | None = None, time_tolerance_s: float = 0.25,
                    line_tolerance_px: float = 80.0) -> dict:
    """Maximize valid matches, then minimize normalized timing/spatial error.

    Coordinates are projected along the measurement line. A second normal-axis
    gate rejects events that were generated at a different physical line.
    The fixed 80px gate was chosen before inspecting model predictions.
    """
    if time_tolerance_s <= 0 or line_tolerance_px <= 0:
        raise ValueError("Event tolerances must be positive.")
    ng, npred = len(gt_events), len(predicted_events)
    tangent = np.array([0.0, 1.0])
    line_origin = None
    default_direction = None
    if line:
        default_direction = line.get("direction")
        if "pixel_a" in line and "pixel_b" in line:
            line_origin = np.asarray(line["pixel_a"], dtype=float)
            vector = np.asarray(line["pixel_b"], dtype=float) - line_origin
            if np.linalg.norm(vector) <= 0:
                raise ValueError("Event measurement line must be nonzero.")
            tangent = vector / np.linalg.norm(vector)
    normal = np.array([-tangent[1], tangent[0]])
    gt_points = np.asarray([_point(event) for event in gt_events]).reshape(-1, 2)
    pred_points = np.asarray([_point(event) for event in predicted_events]).reshape(-1, 2)
    gt_times = np.asarray([float(event["timestamp"]) for event in gt_events])
    pred_times = np.asarray([float(event["timestamp"]) for event in predicted_events])
    if not np.isfinite(gt_times).all() or not np.isfinite(pred_times).all():
        raise ValueError("Event timestamps must be finite.")
    valid = np.zeros((ng, npred), dtype=bool)
    cost = np.full((ng, npred), 3 * (ng + npred + 1), dtype=float)
    time_errors = np.zeros((ng, npred))
    spatial_errors = np.zeros((ng, npred))
    for i, ground in enumerate(gt_events):
        for j, predicted in enumerate(predicted_events):
            dt = abs(gt_times[i] - pred_times[j])
            delta = pred_points[j] - gt_points[i]
            along = abs(float(delta @ tangent))
            normal_error = abs(float(delta @ normal))
            gt_direction = ground.get("direction", default_direction)
            pred_direction = predicted.get("direction", default_direction)
            direction_ok = gt_direction is None or pred_direction == gt_direction
            valid[i, j] = (dt <= time_tolerance_s + 1e-12 and along <= line_tolerance_px + 1e-12
                           and normal_error <= line_tolerance_px + 1e-12 and direction_ok)
            time_errors[i, j], spatial_errors[i, j] = dt, along
            if valid[i, j]:
                cost[i, j] = dt / time_tolerance_s + along / line_tolerance_px
    rows, cols = linear_sum_assignment(cost) if ng and npred else ([], [])
    matches = [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]
    matched_gt = {i for i, _ in matches}
    matched_pred = {j for _, j in matches}
    duplicates, false_positives = [], []
    for index in range(npred):
        if index in matched_pred:
            continue
        nearby_matched = [i for i in matched_gt if valid[i, index]]
        item = {"prediction_index": index, "event": predicted_events[index]}
        if nearby_matched:
            nearest = min(nearby_matched, key=lambda i: cost[i, index])
            duplicates.append({**item, "nearby_gt_index": nearest,
                               "classification": "extra_prediction_near_already_matched_gt"})
        else:
            false_positives.append({**item, "classification": "no_eligible_already_matched_gt"})
    missed = [{"gt_index": i, "event": gt_events[i]} for i in range(ng) if i not in matched_gt]
    tp, fp, fn = len(matches), npred - len(matches), ng - len(matches)
    absolute_error = abs(npred - ng)
    match_details = [{"gt_index": i, "prediction_index": j,
                      "gt_id": gt_events[i].get("gt_id", gt_events[i].get("physical_id")),
                      "track_id": predicted_events[j].get("track_id"),
                      "gt_timestamp": float(gt_times[i]), "predicted_timestamp": float(pred_times[j]),
                      "absolute_time_error_s": float(time_errors[i, j]),
                      "line_coordinate_error_px": float(spatial_errors[i, j])} for i, j in matches]
    return {"ground_truth_count": ng, "predicted_count": npred,
            "absolute_error": absolute_error, "relative_error": absolute_error / ng if ng else None,
            "relative_error_percent": absolute_error / ng * 100 if ng else None,
            "net_count_agreement": max(0, 1 - absolute_error / ng) if ng else None,
            "tp": tp, "fp": fp, "fn": fn, **ratios(tp, fp, fn),
            "duplicate_count": len(duplicates), "missed_count": len(missed),
            "false_count": len(false_positives),
            "duplicate_rate_per_gt": len(duplicates) / ng if ng else None,
            "missed_rate_per_gt": len(missed) / ng if ng else None,
            "false_rate_per_gt": len(false_positives) / ng if ng else None,
            "event_error_rate_per_gt": (fp + fn) / ng if ng else None,
            "matching": {"method": "maximum-cardinality then minimum-cost Hungarian one-to-one",
                         "time_tolerance_s": time_tolerance_s, "line_coordinate_tolerance_px": line_tolerance_px,
                         "normal_axis_tolerance_px": line_tolerance_px,
                         "time_definition": "geometric crossing timestamp, not confirmed_at",
                         "duplicate_definition": "Unmatched prediction eligible for an already matched GT; an operational event-level classification, not proof of physical identity."},
            "matches": match_details, "duplicates": duplicates, "false_events": false_positives,
            "missed_events": missed,
            "warning": "Net count agreement can conceal equal numbers of false and missed events. Event F1 and all error counts must be reported alongside it."}
