#!/usr/bin/env python3
"""Host-only, mixed precision portability experiment. Not ESP32 timing."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection import tiny5k
from src.detection.tiny5k_codec import quantize_array
from src.inference.pipeline import VideoProcessor, infer_frame
from src.evaluation.pipeline import evaluate_pipeline


def load(path):
    return json.loads((ROOT / path).read_text())


def integer_conv(x, weight, scale_x, bias=None, stride=1, dilation=1):
    """Signed 8-bit operands, widened before matrix multiplication. Restore FP32 output."""
    qx = np.clip(np.rint(x / np.float32(scale_x)), -127, 127).astype(np.int8)
    qw, scale_w = quantize_array(weight, 4)
    np.testing.assert_allclose(qw * scale_w[:, None, None, None], weight, atol=1e-6, rtol=1e-6)
    cout, cin, kh, kw = qw.shape
    assert 127 * 7 * cin * kh * kw < 2**31
    if kh > 1:
        pad = (kh // 2) * dilation
        padded = np.pad(qx, ((0, 0), (pad, pad), (pad, pad)))
        patches = np.stack([
            padded[:, i*dilation:i*dilation+x.shape[1]:stride,
                   j*dilation:j*dilation+x.shape[2]:stride]
            for i in range(kh) for j in range(kw)
        ], axis=1)
    else:
        patches = qx[:, ::stride, ::stride]
    flat = patches.reshape(cin * kh * kw, -1)
    accum = qw.reshape(cout, -1).astype(np.int32) @ flat.astype(np.int32)
    out = accum.astype(np.float32).reshape(cout, *patches.shape[-2:])
    out *= (scale_w * np.float32(scale_x))[:, None, None]
    return out if bias is None else out + bias[:, None, None]


def main():
    cfg = load("configs/v3/capping_primary.json")
    cfg["write_video"] = False
    model = ROOT / cfg["model_paths"]["tiny5k"]
    ref = tiny5k.Tiny5kDetector(model, threads=1)
    names = {id(v): k for k, v in ref.tensors.items()}
    scales = {}
    conv = tiny5k._conv

    def calibrate(x, weight, *args, **kwargs):
        key = names[id(weight)]
        scales[key] = max(scales.get(key, 1e-8), float(np.max(np.abs(x))) / 127)
        return conv(x, weight, *args, **kwargs)

    train = load("data/annotations/capping_train_reviewed.json")["images"]
    assert len(train) == 29
    with patch.object(tiny5k, "_conv", calibrate):
        for row in train:
            path = ROOT / row["file_name"]
            if row["split"] != "train" or row["timestamp"] >= 9 or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Unexpected calibration image")
            infer_frame(ref, cv2.imread(str(path)), "tiny5k", cfg)
    assert len(scales) == 13

    # The layer order is fixed by Tiny5kDetector.forward for this exact model.
    sequence = list(scales)
    calls = 0

    def quantized(x, weight, *args, **kwargs):
        nonlocal calls
        key = sequence[calls % len(sequence)]
        calls += 1
        np.testing.assert_array_equal(weight, ref.tensors[key])
        return integer_conv(x, weight, scales[key], *args, **kwargs)

    with tempfile.TemporaryDirectory() as tmp, patch.object(tiny5k, "_conv", quantized):
        result = VideoProcessor(cfg, "tiny5k").process_video(ROOT / "data/raw/capping.webm", Path(tmp))
    assert calls == len(result["frames"]) * len(scales)
    evaluation = evaluate_pipeline(result, load("data/annotations/capping_manual_coco.json"),
                                   load("data/annotations/capping_events_gt.json"), split="all",
                                   include_sampled_tracking=False)
    detection = evaluation["detection"]
    print(json.dumps({
        "scope": "Known Capping clip. CPU integer reference, no hardware timing or ESP-DL execution.",
        "precision": "INT4 weights expanded to INT8, static symmetric INT8 conv inputs, INT32 accumulators. FP32 inter-layer ops, bias, normalization, SiLU and decode.",
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "source_sha256": result["metadata"]["source_sha256"],
        "train_images": len(train), "activation_scales": scales,
        "frames": len(result["frames"]), "convolutions_executed": calls,
        "threshold": cfg["detection_threshold"], "events": result["events"],
        "counting": evaluation["counting"],
        "sampled_video_detection": {k: detection[k] for k in ("map50", "map50_95")},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
