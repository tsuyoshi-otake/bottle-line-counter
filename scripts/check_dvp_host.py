#!/usr/bin/env python3
"""PC reference for a future P4 firmware test using the same ordered JPEGs."""
import hashlib
import json
from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference.pipeline import create_detector, infer_frame, make_tracker, make_counter
from src.evaluation.events import evaluate_events


def run(fps):
    path = ROOT / f"data/processed/esp-emu/capping-640x360-{fps}fps"
    source = json.loads(path.with_suffix(".json").read_text())
    config = json.loads((ROOT / "configs/v3/capping_primary.json").read_text())
    gt = json.loads((ROOT / "data/annotations/capping_events_gt.json").read_text())
    assert source["source_sha256"] == gt["source_sha256"]
    assert len(source["sha256"]) == round(517 * fps / 25)
    detector = create_detector("tiny5k", config, None, config["tracking"]["low_threshold"])
    tracker = make_tracker(config["tracking"])
    counter = make_counter(config, 640, 360)
    entries = sorted(source["sha256"].items())
    for i, (name, digest) in enumerate(entries):
        file = path / name
        if file.stem != f"{i:06d}" or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frame sequence mismatch at {i}")
        image = cv2.imread(str(file))
        assert image.shape[:2] == (360, 640)
        predictions = infer_frame(detector, image, "tiny5k", config)
        counter.update(tracker.update(predictions, i / fps), i / fps)
    # Convert observed points to native coordinates before applying the original GT gates.
    events = [dict(e, point=[float(x * 3) for x in e["point"]]) for e in counter.events]
    metrics = evaluate_events(events, gt["events"], line=gt["line"])
    return dict(source_sha256=source["source_sha256"], input_fps=fps, input_size=[640, 360],
                frames=len(entries), events_native_coordinates=events, metrics=metrics)


if __name__ == "__main__":
    print(json.dumps(dict(scope="PC FP32 only. One pass through each JPEG directory. "
                                "No ESP Emulator or physical board execution. "
                                "Same tracking pixel thresholds as published config.",
                          tests=[run(25), run(15)]), indent=2, allow_nan=False))
