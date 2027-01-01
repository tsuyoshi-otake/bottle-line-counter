#!/usr/bin/env python3
"""Run the declared validation-only phase for one frozen compact finalist."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['ORT_DISABLE_TELEMETRY'] = '1'
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference.pipeline import VideoProcessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate-id', required=True)
    parser.add_argument('--mode', choices=['tiny5k', 'tiny5k_features'], required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    name = args.candidate_id
    if not re.fullmatch(r'[a-z0-9_]+', name):
        raise ValueError('Use an alphanumeric candidate ID')
    source = ROOT / args.model
    if not 0 < source.stat().st_size <= 5000:
        raise ValueError('Candidate binary exceeds the byte budget')
    prefix_name = f'configs/v3/candidates/{name}_prefix.json'
    observation_name = f'reports/v3/validation/{name}_prefix'
    cfg = json.loads((ROOT / 'configs/capping.json').read_text())
    cfg.update(detector_mode=args.mode, detection_threshold=.05, threads=1,
               model_paths={args.mode: args.model}, start_s=0, end_s=12.72,
               write_video=False, record_tracking_detections=True,
               timing_scope='Validation observations; may overlap training and are not a controlled speed benchmark')
    cfg['tracking'].update(implementation='motion', high_threshold=.05)
    prefix_path = ROOT / prefix_name
    if prefix_path.exists() or (ROOT / observation_name).exists():
        raise FileExistsError('This candidate already has validation observations')
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    prefix_path.write_text(json.dumps(cfg, indent=2))
    result = VideoProcessor(cfg, args.mode).process_video(ROOT / 'data/raw/capping.webm', ROOT / observation_name)
    if len(result['frames']) != 318:
        raise RuntimeError('The validation prefix did not have exactly 318 frames')
    report = f'reports/v3/validation/{name}_calibration.json'
    config = f'configs/v3/candidates/{name}.json'
    commands = [
        [sys.executable, 'scripts/calibrate_tiny5k.py', '--predictions', observation_name + '/results.json',
         '--model', args.model, '--model-output', f'models/v3/calibrated/{name}.bin',
         '--output', report, '--config-output', config, '--candidate-id', name, '--mode', args.mode],
        [sys.executable, 'scripts/evaluate_v2_images.py', '--config', config,
         '--annotations', 'data/annotations/capping_manual_validation.json', '--mode', args.mode,
         '--scope', 'v3_validation_only_known_recording', '--output', f'reports/v3/validation/{name}_images.json'],
    ]
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
