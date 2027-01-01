"""Single-class bbox AP with COCO's 101-point and crowd/IoA conventions.

All annotated images remain in the evaluation, including negative images and
images containing unresolved crowd regions. Crowd exclusions are quantified.
Reference: https://github.com/cocodataset/cocoapi (cocoeval.py and maskApi.c).
"""
from __future__ import annotations
from collections import defaultdict
from typing import Any
import numpy as np
from src.detection.common import pairwise_iou


def ratios(tp: int, fp: int, fn: int) -> dict:
    """Undefined empty denominators remain null, never perfect by convention."""
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def parse_detections(values) -> np.ndarray:
    rows = []
    for value in values:
        row = [*value["bbox"], value["score"]] if isinstance(value, dict) else list(value)
        if len(row) != 5:
            raise ValueError("Each raw detection must be pixel xyxy + score (five values).")
        rows.append(row)
    array = np.asarray(rows, dtype=float).reshape(-1, 5)
    if not np.isfinite(array).all():
        raise ValueError("Detection coordinates and scores must be finite.")
    if len(array) and ((array[:, 2:4] <= array[:, :2]).any() or (array[:, 4] < 0).any() or (array[:, 4] > 1).any()):
        raise ValueError("Detection boxes must have positive area and scores in [0,1].")
    return array


def interpolated_ap(tp_flags: np.ndarray, fp_flags: np.ndarray, gt_count: int) -> float | None:
    if not gt_count:
        return None
    if len(tp_flags) == 0:
        return 0.0
    cumulative_tp = np.cumsum(tp_flags)
    precision = cumulative_tp / np.maximum(1, cumulative_tp + np.cumsum(fp_flags))
    recall = cumulative_tp / gt_count
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    sampled = np.zeros(101)
    valid = indices < len(envelope)
    sampled[valid] = envelope[indices[valid]]
    return float(sampled.mean())


def _intersection_over_detection_area(detections: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """COCO bbox crowd overlap, not ordinary intersection-over-union."""
    top_left = np.maximum(detections[:, None, :2], regions[None, :, :2])
    bottom_right = np.minimum(detections[:, None, 2:], regions[None, :, 2:])
    intersection = np.maximum(0, bottom_right - top_left).prod(axis=2)
    detection_area = (detections[:, 2:] - detections[:, :2]).prod(axis=1)
    return intersection / np.maximum(detection_area[:, None], 1e-12)


def _rectangle_union_area(boxes: list, width: float, height: float) -> float:
    clipped = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 > x1 and y2 > y1:
            clipped.append((float(x1), float(y1), float(x2), float(y2)))
    edges = sorted({box[i] for box in clipped for i in (0, 2)})
    area = 0.0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((y1, y2) for x1, y1, x2, y2 in clipped if x1 < right and x2 > left)
        covered, start, end = 0.0, None, None
        for low, high in intervals:
            if start is None:
                start, end = low, high
            elif low <= end:
                end = max(end, high)
            else:
                covered += end - start
                start, end = low, high
        if start is not None:
            covered += end - start
        area += (right - left) * covered
    return area


def evaluate_detection(coco: dict, predictions_by_image: dict[int, Any], max_dets: int = 100) -> dict:
    if max_dets < 1:
        raise ValueError("max_dets must be positive.")
    images = sorted(coco.get("images", []), key=lambda x: x["id"])
    image_ids = {image["id"] for image in images}
    if len(images) != len(image_ids):
        raise ValueError("COCO image IDs must be unique.")
    categories = coco.get("categories", [])
    if len(categories) != 1:
        raise ValueError("This evaluator requires exactly one bottle category.")
    category_id = categories[0]["id"]
    regular_boxes, crowd_boxes = defaultdict(list), defaultdict(list)
    for annotation in coco.get("annotations", []):
        if annotation["image_id"] not in image_ids:
            continue
        if annotation.get("category_id") != category_id:
            raise ValueError("A GT annotation belongs to an unexpected category.")
        crowd = bool(annotation.get("iscrowd", 0))
        if annotation.get("ignore", 0) and not crowd:
            raise ValueError("Standalone ignore=1 without iscrowd=1 has ambiguous bbox semantics; encode unresolved regions explicitly as COCO crowds.")
        x, y, width, height = map(float, annotation["bbox"])
        if not all(np.isfinite([x, y, width, height])) or width <= 0 or height <= 0:
            raise ValueError("GT bounding boxes must be finite and nonempty.")
        destination = crowd_boxes if crowd else regular_boxes
        destination[annotation["image_id"]].append([x, y, x + width, y + height])
    gt_count = sum(map(len, regular_boxes.values()))
    crowd_count = sum(map(len, crowd_boxes.values()))
    predictions, dropped = {}, 0
    for image in images:
        image_id = image["id"]
        values = parse_detections(predictions_by_image.get(image_id, []))
        indices = np.argsort(-values[:, 4], kind="stable")[:max_dets]
        predictions[image_id] = values[indices]
        dropped += max(0, len(values) - max_dets)
    thresholds = np.linspace(0.5, 0.95, 10)
    per_threshold, per_image_at_50 = [], []
    for threshold in thresholds:
        flags, scores, ignored_total = [], [], 0
        for image in images:
            image_id = image["id"]
            detections = predictions[image_id]
            ground = np.asarray(regular_boxes[image_id], dtype=float).reshape(-1, 4)
            crowds = np.asarray(crowd_boxes[image_id], dtype=float).reshape(-1, 4)
            overlaps = pairwise_iou(detections[:, :4], ground)
            crowd_overlap = _intersection_over_detection_area(detections[:, :4], crowds)
            matched, local_tp, local_ignored = set(), 0, 0
            for index, detection in enumerate(detections):
                eligible = [j for j in range(len(ground)) if j not in matched and overlaps[index, j] >= threshold - 1e-12]
                best = max(eligible, key=lambda j: (overlaps[index, j], j)) if eligible else None
                # COCO always prefers an unmatched regular GT to any crowd, even
                # when the latter has higher overlap. A crowd can absorb multiple DTs.
                if best is not None:
                    matched.add(best)
                    local_tp += 1
                    flags.append(1)
                elif len(crowds) and np.any(crowd_overlap[index] >= threshold - 1e-12):
                    local_ignored += 1
                    continue
                else:
                    flags.append(0)
                scores.append(float(detection[4]))
            ignored_total += local_ignored
            if threshold == thresholds[0]:
                per_image_at_50.append({"image_id": image_id, "gt_count": len(ground), "crowd_region_count": len(crowds),
                    "prediction_count": len(detections), "ignored_prediction_count": local_ignored, "tp": local_tp,
                    "fp": len(detections) - local_tp - local_ignored, "fn": len(ground) - local_tp})
        ordering = np.argsort(-np.asarray(scores), kind="stable")
        tps = np.asarray(flags, dtype=int)[ordering]
        fps = 1 - tps
        tp, fp = int(tps.sum()), int(fps.sum())
        per_threshold.append({"iou": round(float(threshold), 2), "ap": interpolated_ap(tps, fps, gt_count),
                              "tp": tp, "fp": fp, "fn": gt_count - tp, "ignored_prediction_count": ignored_total})
    first = per_threshold[0]
    values = [entry["ap"] for entry in per_threshold if entry["ap"] is not None]
    total_pixels = sum(float(image["width"]) * float(image["height"]) for image in images)
    ignored_area_per_image = [{"image_id": image["id"],
        "crowd_union_area_px": _rectangle_union_area(crowd_boxes[image["id"]], image["width"], image["height"]),
        "image_area_px": image["width"] * image["height"]} for image in images]
    ignored_area = sum(item["crowd_union_area_px"] for item in ignored_area_per_image)
    return {"image_count": len(images), "gt_count": gt_count, "regular_gt_count": gt_count,
            "crowd_region_count": crowd_count, "prediction_count": sum(map(len, predictions.values())),
            "ignored_prediction_count_at_50": first["ignored_prediction_count"],
            "evaluated_prediction_count_at_50": first["tp"] + first["fp"],
            "tp": first["tp"], "fp": first["fp"], "fn": first["fn"],
            **ratios(first["tp"], first["fp"], first["fn"]),
            "map50": first["ap"], "map50_95": float(np.mean(values)) if values else None,
            "iou_threshold": 0.5, "ap_recall_points": 101, "ap_max_detections_per_image": max_dets,
            "detections_exceeding_max_dets": dropped, "ap_by_iou": per_threshold, "per_image": per_image_at_50,
            "annotation_coverage": {
                "regular_individual_annotations": gt_count, "uncertain_crowd_regions": crowd_count,
                "images_with_crowd": sum(bool(crowd_boxes[image["id"]]) for image in images),
                "crowd_only_images": sum(bool(crowd_boxes[i["id"]]) and not regular_boxes[i["id"]] for i in images),
                "negative_images": sum(not crowd_boxes[i["id"]] and not regular_boxes[i["id"]] for i in images),
                "images_excluded_due_to_crowd": 0, "crowd_union_area_px": ignored_area,
                "total_image_area_px": total_pixels,
                "crowd_union_area_fraction": ignored_area / total_pixels if total_pixels else None,
                "per_image_area": ignored_area_per_image,
                "labelable_individual_fraction": None if crowd_count else (1.0 if gt_count else None),
                "labelable_fraction_reason": "The number of physical bottles inside uncertain regions is not verified; region counts are not individual counts." if crowd_count else "No unresolved crowd regions are annotated; this describes the supplied labels, not hidden objects.",
            },
            "crowd_policy": "COCO bbox: regular GT first, then intersection / detection-area overlap against crowd; multiple detections may be ignored by one crowd. Ignored predictions are neither TP nor FP, and crowd regions are not positive instances.",
            "scope": "One-class bbox evaluation on labeled sampled frames. Metrics describe identifiable individuals; unresolved regions remain explicitly quantified and do not demonstrate successful detection.",
            "empty_policy": "Undefined ratios/AP are null; no evaluable GT is not scored as perfect."}
