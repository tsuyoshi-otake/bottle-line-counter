#!/usr/bin/env python3
"""Calibrate a frozen <=5000-byte checkpoint using only Capping validation.

The input contains the causal observation prefix, frames 0..317. Original model
bytes are retained; the calibrated default and checksum are stored in a new bin.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.calibrate_count_threshold_v2 import validate_calibration_source
from scripts.replay_tracking_v2 import replay
from src.evaluation.pipeline import evaluate_pipeline


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for arg in ('predictions', 'model', 'model-output', 'output', 'config-output', 'candidate-id'):
        parser.add_argument('--' + arg, required=True)
    parser.add_argument('--mode', choices=['tiny5k', 'tiny5k_features'], required=True)
    args = parser.parse_args()
    targets = [ROOT / args.model_output, ROOT / args.output, ROOT / args.config_output]
    if any(path.exists() for path in targets):
        raise FileExistsError('Keep previous calibration records; use a new output path')
    paths = {
        'predictions': ROOT / args.predictions,
        'model': ROOT / args.model,
        'protocol': ROOT / 'configs/v3/protocol.json',
        'annotations': ROOT / 'data/annotations/capping_manual_validation.json',
        'events': ROOT / 'data/annotations/capping_events_gt.json',
    }
    hashes = {name: sha(path) for name, path in paths.items()}
    documents = {key: json.loads(path.read_text()) for key, path in paths.items() if key != 'model'}
    source, coco, events, protocol = [documents[key] for key in ('predictions', 'annotations', 'events', 'protocol')]
    if len(source['frames']) != 318:
        raise ValueError('v3 calibration requires exactly the 318-frame causal prefix')
    if source['metadata'].get('model_sha256') != hashes['model']:
        raise ValueError('Observation log must identify the exact frozen model bytes')
    validation_protocol = {
        'validation_interval_seconds': [9.8, 12.7],
        'replay_observation_end_seconds': 12.7,
        'ground_truth_event_count': 2,
    }
    checks = validate_calibration_source(source, coco, events, validation_protocol)
    if args.mode == 'tiny5k':
        from src.detection.tiny5k_codec import rewrite_threshold
    else:
        from src.detection.tiny5k_features import rewrite_threshold
    original = paths['model'].read_bytes()
    if not 0 < len(original) <= 5000:
        raise ValueError('Model is outside the 5000-byte budget')
    rows = []
    for requested in protocol['validation_calibration']['threshold_grid']:
        # Both supported codecs store their threshold as IEEE float32.
        threshold = struct.unpack('<f', struct.pack('<f', requested))[0]
        predictions = replay(source, 'motion', threshold, end_time=12.7)
        metrics = evaluate_pipeline(predictions, coco, events, split='validation', include_sampled_tracking=False)
        if metrics['alignment']['missing_prediction_frames'] or metrics['alignment']['timestamp_discrepancies']:
            raise RuntimeError('Validation observations do not align with ground truth')
        c, d = metrics['counting'], metrics['detection']
        rows.append({
            'requested_threshold': requested, 'threshold': threshold,
            'implementation': 'motion', 'event_f1': c['f1'],
            'event_tp': c['tp'], 'event_fp': c['fp'], 'event_fn': c['fn'],
            'ground_truth_count': c['ground_truth_count'], 'predicted_count': c['predicted_count'],
            'absolute_count_error': c['absolute_error'], 'detection_f1': d['f1'],
            'detection_tp': d['tp'], 'detection_fp': d['fp'], 'detection_fn': d['fn'],
        })
    # Low-floor AP is constant while changing only this checkpoint's operating
    # threshold. It is measured separately for the between-candidate ranking.
    selected = max(rows, key=lambda row: (
        row['event_f1'] or 0, -row['absolute_count_error'], row['detection_f1'] or 0,
        row['threshold']))
    calibrated = rewrite_threshold(original, selected['threshold'])
    if len(calibrated) != len(original) or len(calibrated) > 5000:
        raise RuntimeError('Threshold rewrite changed the model byte budget')
    cfg = copy.deepcopy(source['config'])
    for field in ('start_s', 'end_s'):
        cfg.pop(field, None)
    cfg.update(detector_mode=args.mode, detection_threshold=selected['threshold'],
               threads=1, write_video=True, record_tracking_detections=True,
               evaluation_scope='Known same-recording development regression; not independent factory validation')
    cfg['model_paths'] = {args.mode: args.model_output}
    cfg.pop('model_path', None)
    cfg['model_thresholds'] = {args.mode: selected['threshold']}
    cfg['tracking'].update(implementation='motion', high_threshold=selected['threshold'])
    cfg['v3_calibration'] = args.output
    report = {
        'candidate_id': args.candidate_id, 'mode': args.mode,
        'scope': 'Validation-only calibration of a frozen compact checkpoint; all prior test data remain known development material.',
        'input_hashes': hashes, 'prefix_integrity_checks': checks,
        'rows': rows, 'selected': selected,
        'original_model': args.model, 'calibrated_model': args.model_output,
        'calibrated_model_bytes': len(calibrated),
        'calibrated_model_sha256': hashlib.sha256(calibrated).hexdigest(),
        'config': args.config_output,
        'threshold_storage': 'float32; requested and decoded values are both recorded',
        'old_test_and_full_recording_results_used': False,
    }
    if any(sha(path) != hashes[key] for key, path in paths.items()):
        raise RuntimeError('Calibration input changed during evaluation')
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
    targets[0].write_bytes(calibrated)
    targets[2].write_text(json.dumps(cfg, indent=2, allow_nan=False))
    report['config_sha256'] = sha(targets[2])
    targets[1].write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({'candidate': args.candidate_id, 'bytes': len(calibrated), 'selected': selected}))


if __name__ == '__main__':
    main()
