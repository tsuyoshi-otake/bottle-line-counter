#!/usr/bin/env python3
"""Optional interoperability ONNX exported from an exact decoded tiny5k bin.

This expanded ONNX is deliberately NOT the <=5,000-byte deployment artifact.
The source bin is the sole parameter source; no .pt or teacher file is read.
"""
from __future__ import annotations
import os
os.environ['ORT_DISABLE_TELEMETRY'] = '1'
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import hashlib
import json
import cv2
import numpy as np
import torch
import onnx
import onnxruntime as ort
from scripts.train_bottlenet_v2 import load_items
from src.detection.tiny5k import Tiny5kDetector, decode
from src.detection.tiny5k_codec import read_model
from src.detection.tiny5k_network import Tiny5kNetwork


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('--output')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if args.threads not in (1, 2):
        raise ValueError('CPU thread cap is two')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    ort.disable_telemetry_events()
    binary = ROOT/args.binary
    output = ROOT/args.output if args.output else ROOT/'models/v3/interop'/f'{binary.stem}_dequantized.onnx'
    report_path = ROOT/'reports/v3/cnn'/f'onnx_{binary.stem}.json'
    if output.exists() or report_path.exists():
        raise FileExistsError('Interoperability exports are immutable')
    output.parent.mkdir(parents=True, exist_ok=True)
    meta, tensors = read_model(binary)
    model = Tiny5kNetwork(metadata=meta)
    model.load_state_dict({key: torch.from_numpy(value.copy()) for key, value in tensors.items()}, strict=True)
    model.regenerate()
    # Values already came from int4/int8 + FP16 decoding. No second quantization.
    model.set_quantized(False)
    model.eval()
    example = torch.zeros((1, 3, meta['input_height'], meta['input_width']), dtype=torch.float32)
    torch.onnx.export(model, example, str(output), input_names=['images'], output_names=['raw_predictions'],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    props = {
        'role': 'expanded interoperability artifact; not the 5000-byte runtime model',
        'source_binary_sha256': sha(binary), 'source_binary_bytes': str(binary.stat().st_size),
        'parameter_source': 'exact decoded tiny5k binary; no checkpoint or teacher',
        'preprocessing_and_decoder_json': json.dumps(meta, separators=(',', ':')),
    }
    onnx.helper.set_model_props(graph, props)
    onnx.save(graph, str(output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), options, providers=['CPUExecutionProvider'])
    detector = Tiny5kDetector(binary, threads=args.threads)
    validation = load_items(ROOT/'data/annotations/capping_manual_validation.json', 'validation', meta['recommended_roi'],
                            (meta['input_width'], meta['input_height']))
    parity = []
    for item in validation:
        x = np.ascontiguousarray(item['image'].transpose(2, 0, 1)[None], np.float32)*np.float32(meta['input_scale'])
        expected = detector.forward(x[0])
        actual = session.run(None, {'images': x})[0][0]
        a, b = decode(expected, meta), decode(actual, meta)
        equal = a.shape == b.shape
        box_error = float(np.abs(a[:, :4]-b[:, :4]).max()) if equal and len(a) else 0. if equal else None
        score_error = float(np.abs(a[:, 4]-b[:, 4]).max()) if equal and len(a) else 0. if equal else None
        row = {'image_id': item['id'], 'image_sha256': item['sha256'],
               'max_raw_absolute_error': float(np.abs(actual-expected).max()),
               'binary_detections': len(a), 'onnx_detections': len(b),
               'max_box_error_pixels': box_error, 'max_score_error': score_error}
        parity.append(row)
        if not equal or box_error > .02 or score_error > 1e-4:
            raise AssertionError(f'Interoperability output does not match binary: {row}')
    report = {
        'source_binary': str(binary.relative_to(ROOT)), 'source_binary_sha256': sha(binary),
        'source_binary_bytes': binary.stat().st_size, 'onnx_path': str(output.relative_to(ROOT)),
        'onnx_sha256': sha(output), 'onnx_bytes': output.stat().st_size,
        'role': 'Expanded interoperability export; excluded from the 5000-byte deployed-bin claim',
        'parameter_source': 'All tensors read exclusively from exact quantized binary; neither raw .pt nor teacher opened',
        'onnx_opset': 17, 'onnx_checked': True, 'runtime': ort.__version__, 'threads': args.threads,
        'validation_images': len(validation), 'parity_per_image': parity,
        'passed': True, 'former_test_read': False, 'fresh_images_read': False,
        'source_export_script_sha256': sha(__file__),
    }
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('source_binary', 'source_binary_bytes', 'onnx_path', 'onnx_bytes', 'onnx_sha256', 'passed')}, indent=2))


if __name__ == '__main__':
    main()
