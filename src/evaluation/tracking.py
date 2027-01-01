"""Diagnostic metrics on sparse annotated frames, separated from full-video MOT.

The adapter calls TrackEval's published algorithms. The PyPI distribution used
here is the MIT-licensed kovalp/TrackEval fork; it is not described as a distinct
new implementation or as proof of dense-frame tracking quality.
"""
from __future__ import annotations
from collections import defaultdict
from contextlib import redirect_stdout
import importlib.metadata
import io
import numpy as np
from src.detection.common import pairwise_iou

SCOPE_WARNING = (
    "Computed only at the manually labeled sample instants, with intervening frames omitted. "
    "Transient misses, ID changes and fragments between samples are unobservable. "
    "These diagnostic values are not full-video MOTA/IDF1/HOTA or independent-video validation."
)


def evaluate_sampled_tracking(coco: dict, frames_by_image: dict) -> dict:
    images = sorted(coco.get("images", []), key=lambda x: (x.get("timestamp", x.get("frame_index", x["id"])), x["id"]))
    gt = defaultdict(list)
    for annotation in coco.get("annotations", []):
        if annotation.get("track_id", annotation.get("physical_id")) is None:
            return {"mota": None, "idf1": None, "hota": None, "id_switches": None,
                    "reason": "Sampled annotations do not contain physical identity labels.", "scope_warning": SCOPE_WARNING}
        gt[annotation["image_id"]].append(annotation)
    if not images:
        return {"mota": None, "idf1": None, "hota": None, "id_switches": None,
                "reason": "No annotated sample frames in this split.", "scope_warning": SCOPE_WARNING}
    predicted = {image["id"]: frames_by_image.get(image["id"], {}).get("tracks", []) for image in images}
    gt_all_ids = {a.get("track_id", a.get("physical_id")) for image in images for a in gt[image["id"]]}
    pred_all_ids = {track["id"] for tracks in predicted.values() for track in tracks}
    gt_mapping = {value: i for i, value in enumerate(sorted(gt_all_ids, key=str))}
    pred_mapping = {value: i for i, value in enumerate(sorted(pred_all_ids, key=str))}
    gt_ids, pred_ids, similarities = [], [], []
    for image in images:
        image_id = image["id"]
        annotations, tracks = gt[image_id], predicted[image_id]
        gids = np.array([gt_mapping[a.get("track_id", a.get("physical_id"))] for a in annotations], dtype=int)
        pids = np.array([pred_mapping[t["id"]] for t in tracks], dtype=int)
        if len(set(gids)) != len(gids) or len(set(pids)) != len(pids):
            raise ValueError("Tracking evaluation requires each identity at most once per frame.")
        boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in annotations]
        pred_boxes = np.asarray([t["bbox"] for t in tracks], dtype=float).reshape(-1, 4)
        if not np.isfinite(pred_boxes).all() or (pred_boxes[:, 2:] <= pred_boxes[:, :2]).any():
            raise ValueError("Reported tracking boxes must be finite and nonempty.")
        gt_ids.append(gids)
        pred_ids.append(pids)
        similarities.append(pairwise_iou(boxes, pred_boxes))
    data = {"gt_ids": gt_ids, "tracker_ids": pred_ids, "similarity_scores": similarities,
            "num_timesteps": len(images), "num_gt_ids": len(gt_mapping), "num_tracker_ids": len(pred_mapping),
            "num_gt_dets": sum(map(len, gt_ids)), "num_tracker_dets": sum(map(len, pred_ids))}
    try:
        # TrackEval imports unrelated dataset plugins that may print optional-dep notices.
        with redirect_stdout(io.StringIO()):
            from trackeval.metrics import CLEAR, Identity, HOTA
            clear = CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}).eval_sequence(data)
            identity = Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}).eval_sequence(data)
            hota = HOTA().eval_sequence(data)
        package_version = importlib.metadata.version("trackeval")
    except (ImportError, ModuleNotFoundError) as error:
        return {"mota": None, "idf1": None, "hota": None, "id_switches": None,
                "reason": f"Optional TrackEval dependency unavailable: {error}", "scope_warning": SCOPE_WARNING}
    any_gt = data["num_gt_dets"] > 0
    return {"mota": float(clear["MOTA"]) if any_gt else None,
            "idf1": float(identity["IDF1"]) if data["num_gt_dets"] + data["num_tracker_dets"] else None,
            "hota": float(np.mean(hota["HOTA"])) if any_gt else None,
            "id_switches": int(clear["IDSW"]), "sampled_frame_count": len(images),
            "gt_detections": data["num_gt_dets"], "predicted_detections": data["num_tracker_dets"],
            "gt_identities": data["num_gt_ids"], "predicted_identities": data["num_tracker_ids"],
            "clear_tp": int(clear["CLR_TP"]), "clear_fp": int(clear["CLR_FP"]), "clear_fn": int(clear["CLR_FN"]),
            "id_tp": int(identity["IDTP"]), "id_fp": int(identity["IDFP"]), "id_fn": int(identity["IDFN"]),
            "hota_by_alpha": [{"alpha": round(float(alpha), 2), "hota": float(h), "deta": float(d), "assa": float(a)}
                              for alpha, h, d, a in zip(np.linspace(.05, .95, 19), hota["HOTA"], hota["DetA"], hota["AssA"])],
            "implementation": {"package": "trackeval", "version": package_version, "license": "MIT",
                               "distribution_repository": "https://github.com/kovalp/TrackEval",
                               "algorithm_reference": "https://github.com/JonathonLuiten/TrackEval"},
            "output_policy": "All emitted tracks are evaluated, including unobserved prediction boxes; none are interpolated at unlabeled instants.",
            "scope_warning": SCOPE_WARNING}
