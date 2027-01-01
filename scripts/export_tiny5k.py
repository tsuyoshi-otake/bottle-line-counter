#!/usr/bin/env python3
"""Export a completed tiny detector and audit binary/runtime parity on val6."""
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
from scripts.train_bottlenet_v2 import load_items
from scripts.train_tiny5k import validate
from src.detection.tiny5k import Tiny5kDetector, decode
from src.detection.tiny5k_codec import byte_budget, encode_model, read_model
from src.detection.tiny5k_network import load_training_model


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads not in (1, 2):
        raise ValueError('CPU thread cap is two')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    path = ROOT/args.checkpoint
    output = ROOT/args.output if args.output else path.with_suffix('.bin')
    report_path = ROOT/'reports/v3/cnn'/f'export_{output.stem}.json'
    if output.exists() or report_path.exists():
        raise FileExistsError('Export artifacts are immutable; choose a new output')
    training_report = ROOT/'reports/v3/cnn'/f'training_{path.stem}.json'
    if not json.loads(training_report.read_text()).get('training_completed'):
        raise ValueError('Training must finish before candidate freeze')
    model, payload = load_training_model(path)
    metadata = payload['metadata']
    blob = encode_model(metadata, {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    output.write_bytes(blob)
    decoded_metadata, tensors = read_model(output)
    detector = Tiny5kDetector(output, threads=args.threads)
    provenance = payload['provenance']
    val_path = ROOT/'data/annotations/capping_manual_validation.json'
    if digest(val_path) != provenance['validation_annotation_sha256']:
        raise ValueError('Validation annotations changed after training')
    size = (metadata['input_width'], metadata['input_height'])
    validation = load_items(val_path, 'validation', metadata['recommended_roi'], size)
    parity = []
    for item in validation:
        x = np.ascontiguousarray(item['image'].transpose(2, 0, 1), np.float32)*np.float32(decoded_metadata['input_scale'])
        with torch.no_grad():
            native = model(torch.from_numpy(x[None]))[0].numpy()
        actual = detector.forward(x)
        a = decode(native, decoded_metadata)
        b = decode(actual, decoded_metadata)
        equal = a.shape == b.shape
        box_error = float(np.max(np.abs(a[:, :4]-b[:, :4]))) if equal and len(a) else 0. if equal else None
        score_error = float(np.max(np.abs(a[:, 4]-b[:, 4]))) if equal and len(a) else 0. if equal else None
        row = {'image_id': item['id'], 'sha256': item['sha256'], 'max_raw_absolute_error': float(np.max(np.abs(native-actual))),
               'native_detections': len(a), 'binary_detections': len(b), 'max_box_error_pixels': box_error, 'max_score_error': score_error}
        parity.append(row)
        if not equal or box_error > .02 or score_error > 1e-4:
            raise AssertionError(f'Native/binary mismatch: {row}')
    class BinaryValidation:
        def eval(self): return self
        def set_quantized(self, value): pass
        def __call__(self, tensor):
            return torch.from_numpy(np.asarray([detector.forward(x) for x in tensor.numpy()], np.float32))
    native_metrics, _ = validate(model, validation, decoded_metadata)
    binary_metrics, all_thresholds = validate(BinaryValidation(), validation, decoded_metadata)
    for key in ('tp', 'fp', 'fn', 'f1', 'threshold'):
        if native_metrics[key] != binary_metrics[key]:
            raise AssertionError('Quantized validation decision changed at binary runtime')
    report = {
        'name': output.stem, 'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': digest(path),
        'binary': str(output.relative_to(ROOT)), 'binary_sha256': digest(output), 'binary_bytes': len(blob),
        'maximum_allowed_bytes': 5000, 'budget_satisfied': len(blob) <= 5000,
        'byte_budget': byte_budget(decoded_metadata), 'metadata_in_binary': decoded_metadata,
        'selected_epoch': payload['epoch'], 'selected_validation': payload['validation'],
        'quantized_native_validation': native_metrics, 'actual_binary_validation': binary_metrics,
        'validation_thresholds': all_thresholds, 'parity_per_image': parity,
        'teacher_used_only_for_training': bool(payload['teacher_training_only']),
        'external_runtime_model_files': [], 'runtime_libraries': ['Python standard library', 'NumPy', 'OpenCV'],
        'storage_arithmetic': 'int4/int8 coefficients; per-output float32 scales; FP16 bias/normalization; uint8 seeds',
        'runtime_arithmetic': 'Dequantized float32 convolution; power64 fixed kernels regenerated once at load',
        'former_test_read': False, 'fresh_images_read': False,
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT/'src/detection/tiny5k_codec.py', ROOT/'src/detection/tiny5k.py', ROOT/'src/detection/tiny5k_network.py']},
        'scope': 'Quantized validation selection; same Capping source and same four physical bottles. No independent accuracy claim.',
    }
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ['binary', 'binary_sha256', 'binary_bytes', 'actual_binary_validation']}, indent=2))


if __name__ == '__main__':
    main()
