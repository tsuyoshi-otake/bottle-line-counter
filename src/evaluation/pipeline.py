"""Evaluate frozen predictions against source-inspected detection/event labels."""
from __future__ import annotations
from copy import deepcopy
from .detection import evaluate_detection
from .events import evaluate_events
from .tracking import evaluate_sampled_tracking

SPLITS = {"train": (0.0, 9.0, False), "validation": (9.8, 12.7, True),
          "test": (13.5, None, False), "all": (0.0, None, False)}


def in_split(timestamp: float, split: str) -> bool:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    start, end, end_inclusive = SPLITS[split]
    return timestamp >= start and (end is None or (timestamp <= end if end_inclusive else timestamp < end))


def evaluate_pipeline(predictions: dict, coco: dict, events_gt: dict | None = None, *, split: str = "test",
                      time_tolerance_s: float = .25, line_tolerance_px: float = 80.0,
                      include_sampled_tracking: bool = True) -> dict:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if any(annotation.get("review_status") == "unreviewed" for annotation in coco.get("annotations", [])):
        raise ValueError("Unreviewed pseudo labels cannot be used as independently inspected evaluation GT.")
    info, metadata = coco.get("info", {}), predictions.get("metadata", {})
    source_hash = metadata.get("source_sha256")
    for label, expected_hash in (("detection GT", info.get("source_sha256")),
                                 ("event GT", (events_gt or {}).get("source_sha256"))):
        # Existing synthetic fixtures need no file provenance. When real source
        # fingerprints are present, equal FPS/dimensions alone are insufficient.
        if source_hash and expected_hash and str(source_hash).lower() != str(expected_hash).lower():
            raise ValueError(f"Prediction source hash differs from {label} source hash.")
    fps = float(info.get("frame_rate", metadata.get("fps", 25)))
    if metadata.get("fps") is not None and abs(float(metadata["fps"]) - fps) > 0.001:
        raise ValueError("Prediction and GT frame rates differ; frame-index alignment is not valid.")
    # A dataset-level split/independence declaration selects by its frozen labels,
    # not the capping video's temporal schedule.
    dataset_split = bool(info.get("split") or info.get("independence") or info.get("independent_video")) and not bool(info.get("split_decision"))
    selected = []
    for image in coco.get("images", []):
        timestamp = float(image.get("timestamp", image.get("frame_index", image["id"]) / fps))
        if dataset_split:
            belongs = split == "all" or image.get("split", info.get("split")) == split
        else:
            belongs = in_split(timestamp, split)
            if belongs and split != "all" and image.get("split", split) != split:
                raise ValueError("GT split label conflicts with the fixed temporal split.")
        if belongs:
            for axis in ("width", "height"):
                if metadata.get(axis) is not None and int(metadata[axis]) != int(image[axis]):
                    raise ValueError("Prediction and GT image dimensions differ.")
            selected.append(image)
    ids = {image["id"] for image in selected}
    subset = {**deepcopy(coco), "images": selected,
              "annotations": [annotation for annotation in coco.get("annotations", []) if annotation["image_id"] in ids]}
    frames_by_index = {}
    for frame in predictions.get("frames", []):
        index = int(frame["frame_index"])
        if index in frames_by_index:
            raise ValueError("Prediction frame_index values must be unique.")
        frames_by_index[index] = frame
    detections_by_image, frames_by_image, missing_frames, timestamp_discrepancies = {}, {}, [], []
    for image in selected:
        index = int(image.get("frame_index", image["id"]))
        frame = frames_by_index.get(index)
        if frame is None:
            missing_frames.append(index)
            continue
        if "detections" not in frame:
            raise ValueError(f"Frame {index} lacks raw detections; tracker boxes are not substituted as detector predictions.")
        if "timestamp" in frame:
            difference = abs(float(frame["timestamp"]) - float(image.get("timestamp", index / fps)))
            if difference > .51 / fps:
                timestamp_discrepancies.append({"frame_index": index, "absolute_difference_s": difference,
                    "note": "Exact frame-index matching is retained; decoder PTS can differ from nominal index/fps."})
        detections_by_image[image["id"]] = frame["detections"]
        frames_by_image[image["id"]] = frame
    detection = evaluate_detection(subset, detections_by_image)
    detection["pipeline_score_filter"] = predictions.get("config", {}).get("detection_threshold")
    detection["ap_input_note"] = "AP is computed from retained pipeline detections after deployed score/NMS filtering; it does not recover proposals removed by the detector."
    if events_gt is not None:
        line = events_gt.get("line", {})
        configured_line = predictions.get("config", {}).get("line")
        if configured_line and line:
            for key in ("a", "b"):
                if key in configured_line and key in line and any(abs(float(x) - float(y)) > 1e-6 for x, y in zip(configured_line[key], line[key])):
                    raise ValueError("Prediction and GT measurement lines differ.")
            if configured_line.get("direction", line.get("direction")) != line.get("direction"):
                raise ValueError("Prediction and GT counting directions differ.")
        def select_event(event):
            if dataset_split:
                return split == "all" or event.get("split", info.get("split")) == split
            return in_split(float(event["timestamp"]), split)
        true_events = [event for event in events_gt.get("events", []) if select_event(event)]
        predicted_events = [event for event in predictions.get("events", []) if select_event(event)]
        counting = evaluate_events(predicted_events, true_events, line=line,
                                  time_tolerance_s=time_tolerance_s, line_tolerance_px=line_tolerance_px)
        counting["status"] = "evaluated"
    else:
        counting = {key: None for key in ("ground_truth_count", "predicted_count", "absolute_error", "relative_error",
                    "relative_error_percent", "net_count_agreement", "tp", "fp", "fn", "precision", "recall", "f1",
                    "duplicate_count", "missed_count", "false_count")}
        counting.update(status="not_evaluated", reason="No line-crossing ground truth supplied; detection-only evaluation is not a count benchmark.")
    if dataset_split:
        window = {"selection": "frozen dataset/image split labels", "split": split,
                  "annotated_timestamps_s": [image.get("timestamp") for image in selected]}
    else:
        start, end, end_inclusive = SPLITS[split]
        window = {"start_s": start, "end_s": end, "end_inclusive": end_inclusive}
    all_have_ids = bool(subset["annotations"]) and all(a.get("track_id", a.get("physical_id")) is not None for a in subset["annotations"])
    result = {"schema_version": 2, "split": split, "window": window,
              "evaluation_scope": info.get("description", "Dataset-declared independent split") if dataset_split else "Same-video temporal adaptation demonstration; not independent-video or identity-disjoint validation.",
              "data_leakage_policy": info.get("independence", "Frozen dataset/image split labels") if dataset_split else "Frozen temporal windows; no random neighboring-frame split; no result-dependent threshold changes.",
              "annotation_source": info, "detection": detection, "counting": counting,
              "alignment": {"method": "exact frame_index", "missing_prediction_frames": missing_frames,
                            "timestamp_discrepancies": timestamp_discrepancies,
                            "missing_policy": "Missing frames produce no predictions; their GT remains in all denominators."},
              "tracking": {"mota": None, "idf1": None, "hota": None, "id_switches": None,
                           "reason": "Only sparse sampled-frame boxes and identities are annotated; dense full-frame identity GT is unavailable." if all_have_ids else "Physical identity ground truth is unavailable; no tracking metrics can be established."},
              "limitations": list(info.get("limitations", info.get("scope_limitations", []))),
              "inference_config": predictions.get("config"), "model": metadata.get("model_name", predictions.get("model_name", predictions.get("detector_mode"))),
              "performance_as_recorded": predictions.get("performance", predictions.get("metrics", predictions.get("benchmark")))}
    if include_sampled_tracking:
        result["sampled_tracking"] = evaluate_sampled_tracking(subset, frames_by_image)
    return result
