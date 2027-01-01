#!/usr/bin/env python3
"""Count Dense4 convolution MACs from a traced forward pass. No device timing."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection import tiny5k as model


def analyze(path: Path) -> dict:
    detector = model.Tiny5kDetector(path, threads=1)
    if detector.metadata["variant"] != "dense4":
        raise ValueError("This analysis counts dense convolutions only.")
    layers = []
    elements = {"GroupNorm": 0, "SiLU": 0}
    weight_names = {id(v): k for k, v in detector.tensors.items()}
    conv, norm, silu = model._conv, model._group_norm, model._silu

    def trace_conv(x, weight, *args, **kwargs):
        y = conv(x, weight, *args, **kwargs)
        layers.append({
            "name": weight_names[id(weight)].removesuffix(".weight"),
            "weights_oihw": list(weight.shape),
            "output_chw": list(y.shape),
            "mac": y.size * math.prod(weight.shape[1:]),
        })
        return y

    def trace_norm(x, *args, **kwargs):
        elements["GroupNorm"] += x.size
        return norm(x, *args, **kwargs)

    def trace_silu(x):
        elements["SiLU"] += x.size
        return silu(x)

    shape = (3, detector.h, detector.w)
    with patch.object(model, "_conv", trace_conv), patch.object(model, "_group_norm", trace_norm), \
            patch.object(model, "_silu", trace_silu):
        detector.forward(np.zeros(shape, np.float32))
    total = sum(layer["mac"] for layer in layers)
    budgets = []
    for mhz in (360, 400):
        for fps in (15, 30):
            cycles = mhz * 1e6 * 2 / fps
            budgets.append({
                "hp_cores": 2, "mhz_per_core": mhz, "target_fps": fps,
                "ms_per_frame": round(1000 / fps, 4),
                "mac_per_second": total * fps,
                "aggregate_core_cycles_per_frame": round(cycles, 2),
                "gross_core_cycles_per_mac": round(cycles / total, 4),
                "core_cycles_per_mac_if_half_for_conv": round(cycles * 0.5 / total, 4),
            })
    return {
        "scope": "Analytical budgets only. No latency or throughput measured on ESP32-P4.",
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "stored_bytes": path.stat().st_size, "input_chw": list(shape),
        "expanded_parameter_bytes": sum(t.nbytes for t in detector.tensors.values()),
        "layers": layers, "conv_mac_per_frame": total,
        "non_conv_elements_per_frame": elements, "budgets": budgets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/v3/calibrated/cnn_dense4.bin")
    print(json.dumps(analyze(parser.parse_args().model), indent=2))
