#!/usr/bin/env python3
"""Analyze the registered demonstration or a local video on the CPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ["ORT_DISABLE_TELEMETRY"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.media_config import CAPPING_URL, capping_original, without_sample_metadata

SAMPLE = ROOT / "data/raw/capping.webm"
PRIMARY = ROOT / "configs/v3/capping_primary.json"


def resolve_config(video: Path, config_path: Path | None = None) -> dict:
    """Only the original receives the demo credits. Keep explicit user geometry."""
    config = json.loads((config_path or PRIMARY).read_text(encoding="utf-8"))
    if config.get("source_url") == CAPPING_URL and not capping_original(video):
        config = without_sample_metadata(config, reset_geometry=config_path is None)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", default=SAMPLE,
                        help="input video (default: data/raw/capping.webm)")
    parser.add_argument("--config", type=Path, help="JSON settings for ROI, line and detector")
    # Older local experiments may still use explicit modes and their own weights.
    modes = ("tiny5k", "tiny5k_features", "opencv", "overflow", "standard", "yolox",
             "yolox_finetuned", "standard_v2", "overflow_v2", "bottlenet_v2",
             "yolox_v2", "yolox_adaptive_v2")
    parser.add_argument("--mode", choices=modes, metavar="{tiny5k,tiny5k_features,opencv}",
                        help="override the detector and use its configured threshold")
    parser.add_argument("--output", type=Path, default=Path("demo/run"))
    parser.add_argument("--no-video", action="store_true", help="only write results.json and events.csv")
    parser.add_argument("--start", type=float, help="start in seconds")
    parser.add_argument("--end", type=float, help="exclusive end in seconds")
    parser.add_argument("--threshold", type=float, help="override the detection threshold in [0, 1]")
    args = parser.parse_args()
    if not args.video.is_file():
        hint = " Run python scripts/setup_demo.py first." if args.video.resolve() == SAMPLE else ""
        parser.error(f"Missing video: {args.video}.{hint}")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    cfg = resolve_config(args.video, args.config)
    if args.no_video:
        cfg["write_video"] = False
    if args.start is not None:
        cfg["start_s"] = args.start
    if args.end is not None:
        cfg["end_s"] = args.end
    mode = args.mode or cfg.get("detector_mode", "tiny5k")
    if args.mode and mode != cfg.get("detector_mode"):
        cfg["detection_threshold"] = cfg.get("model_thresholds", {}).get(mode, 0.35)
    if args.threshold is not None:
        cfg["detection_threshold"] = args.threshold
    cfg["detector_mode"] = mode
    if mode in ("tiny5k", "tiny5k_features"):
        default = "models/v3/selected.bin" if mode == "tiny5k" else "models/v3/features_selected.bin"
        model = cfg.get("model_paths", {}).get(mode) or cfg.get("model_path") or default
        if not (ROOT / model).is_file():
            parser.error(f"Missing model: {model}. Run python scripts/setup_demo.py first.")

    from src.inference.pipeline import VideoProcessor

    def progress(event):
        if event.get("frame_index", 0) % 100 == 0:
            print(json.dumps(event), flush=True)

    result = VideoProcessor(cfg, mode).process_video(args.video, args.output, progress)
    print(json.dumps({
        "output": str(args.output),
        "model_name": result["model_name"],
        "model_file_bytes": result["metadata"].get("model_file_bytes"),
        "total_count": result["total_count"],
        "metrics": result["metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
