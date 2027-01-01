#!/usr/bin/env python3
"""Evaluate frozen result JSON against manual COCO and line-event GT."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.evaluation.pipeline import evaluate_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Pipeline results.json")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/annotations/capping_manual_coco.json")
    parser.add_argument("--events-gt", type=Path, default=None, help="Optional line-event GT; omit for detection-only evaluation")
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-sampled-tracking", action="store_true")
    args = parser.parse_args()
    paths = {"predictions": args.predictions, "annotations": args.annotations}
    if args.events_gt is not None:
        paths["events_gt"] = args.events_gt
    payloads = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in paths.items()}
    result = evaluate_pipeline(payloads["predictions"], payloads["annotations"], payloads.get("events_gt"),
                               split=args.split, include_sampled_tracking=not args.no_sampled_tracking)
    result["input_provenance"] = {key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                  for key, path in paths.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "split": result["split"],
                      "map50": result["detection"]["map50"], "counting_status": result["counting"]["status"],
                      "crowd_regions": result["detection"]["crowd_region_count"],
                      "ignored_predictions_at_50": result["detection"]["ignored_prediction_count_at_50"], "map50_95": result["detection"]["map50_95"],
                      "gt_count": result["counting"]["ground_truth_count"],
                      "predicted_count": result["counting"]["predicted_count"],
                      "event_f1": result["counting"]["f1"],
                      "duplicates": result["counting"]["duplicate_count"],
                      "missed": result["counting"]["missed_count"],
                      "false_events": result["counting"]["false_count"]}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
