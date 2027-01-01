# SPDX-License-Identifier: MIT
"""Compare 5 Hz replay UART accuracy to the released Dense4 logs. No model fitting.

This evaluator runs separately from the two emulated architectures. Its floating-
point calculations score recorded results only. --host expects the same UART units.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from firmware.esp32s3.verify import INDICES, associations, events, frames, require
from src.evaluation.pipeline import evaluate_pipeline

ANNOTATIONS = ROOT / 'data/annotations'
EVENT_GT = ANNOTATIONS / 'capping_events_gt.json'
BOX_GT = [ANNOTATIONS / name for name in ('capping_train_reviewed.json', 'capping_manual_coco.json')]
CHIPS = ('s3', 'p4')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sampled_annotations(gt, indices=INDICES):
    """Keep all and only labeled replay instants. Include empty frames and clipped boxes."""
    coco = dict(images=[], annotations=[], categories=[dict(id=1, name='bottle')],
                info=dict(frame_rate=gt['frame_rate'], source_sha256=gt['source_sha256']))
    for path in BOX_GT:
        data = json.loads(path.read_text())
        require(data['info']['source_sha256'] == gt['source_sha256'], 'Unexpected video source')
        ids = {}
        for image in data['images']:
            frame = image['frame_index']
            if frame in indices:
                ids[image['id']] = frame
                coco['images'].append({**image, 'id': frame})
        for box in data['annotations']:
            if box['image_id'] in ids:
                coco['annotations'].append({**box, 'id': len(coco['annotations']) + 1,
                                            'image_id': ids[box['image_id']]})
    return coco


def parse_log(path, indices=INDICES, dense_host=False):
    """Use the same UART fields, scales, measurement line and events for both algorithms."""
    text = path.read_text()
    boxes, crossings = frames(text), events(text)
    require(list(boxes) == list(indices), f'{path}: expected every 5th frame from 0 through 515')
    tracks = associations(text, boxes, crossings)
    counts = re.findall(r'^(?:RESULT|END) .*?\bcount=(\d+)\b', text, re.M)
    require(counts == [str(len(crossings))], f'{path}: missing or inconsistent final count')
    predictions = []
    for frame, rows in boxes.items():
        found, assigned = [], []
        for (cx, cy, width, height, score), (tid, _) in zip(rows, tracks[frame], strict=True):
            # UART centre xywh × 10 in original 1920×1080 pixels, confidence × 10000.
            if dense_host:
                cx,cy,width,height=(x*10 for x in (cx,cy,width,height))
                score *= 10000
            box = [(cx - width/2)/10, (cy - height/2)/10,
                   (cx + width/2)/10, (cy + height/2)/10]
            require(width > 0 and height > 0 and 0 <= score <= 10000, f'{path}: malformed box')
            found.append(dict(bbox=box, score=score/10000))
            if tid:
                assigned.append(dict(id=tid, bbox=box, score=score/10000))
        predictions.append(dict(frame_index=frame, detections=found, tracks=assigned))
    predicted_events = []
    for tid, frame, at, confirm, y, n in crossings:
        require(tid > 0 and n == len(predicted_events) + 1 and at <= confirm,
                f'{path}: inconsistent crossing record')
        predicted_events.append(dict(track_id=tid, frame_index=frame, timestamp=at/1000,
                                     confirmed_at=confirm/1000, count=n, direction=1,
                                     point=[652.8, y]))
    return dict(metadata=dict(fps=25, width=1920, height=1080),
                frames=predictions, events=predicted_events)


def summarize(predictions, coco, gt, include_tracking):
    """The test segment keeps the stream's original tracking state."""
    # Dense4 may emit low-score proposals for association that are never drawn.
    # Quantify the boxes actually assigned a track ID as a second operating point.
    visible = dict(frames=[dict(frame_index=f['frame_index'], detections=f['tracks'])
                           for f in predictions['frames']])
    fields = ('image_count', 'gt_count', 'prediction_count', 'tp', 'fp', 'fn',
              'precision', 'recall', 'f1', 'map50', 'map50_95')
    result = {}
    for split in ('all', 'train', 'validation', 'test'):
        report = evaluate_pipeline(predictions, coco, gt, split=split,
                                   include_sampled_tracking=include_tracking)
        require(not report['alignment']['missing_prediction_frames'], 'Unmatched input frames')
        detection = report['detection']
        metrics = {k: detection[k] for k in fields}
        assigned = evaluate_pipeline(visible, coco, split=split, include_sampled_tracking=False)['detection']
        metrics['frame_indices'] = [i['image_id'] for i in detection['per_image']]
        counting = report['counting']
        errors = [item['absolute_time_error_s'] * 1000 for item in counting['matches']]
        counting['matched_time_mae_ms'] = round(sum(errors) / len(errors), 6) if errors else None
        result[split] = dict(detection=metrics, counting=counting,
                             assigned_boxes={k: assigned[k] for k in fields})
        if include_tracking:
            mot = dict(report['sampled_tracking'])
            mot.pop('hota_by_alpha', None)
            result[split]['sampled_tracking'] = mot
    return result


def compare(heuristic, include_tracking=True):
    gt = json.loads(EVENT_GT.read_text())
    require(gt['frame_rate'] == 25 and gt['line']['direction'] == 1
            and gt['line']['pixel_a'][0] == gt['line']['pixel_b'][0] == 652.8,
            'The released UART protocol requires the original line and frame rate')
    coco = sampled_annotations(gt)
    logs, tensors = {}, set()
    for chip in CHIPS:
        evidence = ROOT / f'firmware/esp32{chip}/evidence'
        runs = json.loads((evidence / 'runs.json').read_text())
        tensors.add(runs['source_tensor_sha256'])
        run = runs['runs'][1]
        path = evidence / run['log']
        require(run['workers'] == 2 and digest(path) == run['log_sha256'], 'Dense4 reference changed')
        logs[f'dense4_{chip}'] = path
    require(len(tensors) == 1, 'Dense4 S3/P4 inputs differ')
    descriptions = [
        'Capping machine in action. One known recording with four physical crossings.',
        'Ground truth is a single assistant visual review, not two-person adjudication.',
        'All 104 sampled inputs per run. All includes reviewed train, validation and test images.',
        'Only exact source-frame intersections are used for box and sparse identity scoring.',
        'Test t >= 13.5 s is a same-recording temporal slice with continuous track history.',
        'The same physical bottles may occur in several slices. No independent-line claim.',
        'The evaluator uses every FRAME candidate including track ID 0. P/R/F1 at IoU 0.50.',
        'assigned_boxes repeats detection scoring for displayed boxes only, excluding track ID 0.',
        'One-class AP uses 101 recall points and scores emitted by each firmware after filtering.',
        'Events use geometric crossing time with ±250 ms and ±80 px gates, not confirmation time.',
        'Sparse MOT uses assigned detections only. Intermediate ID changes can go unobserved.',
    ]
    result = dict(protocol=descriptions, annotations_sha256={p.name: digest(p) for p in [*BOX_GT, EVENT_GT]},
                  dense4_input_sha256=tensors.pop(), runs={})
    logs.update({f'hl_{device}': path for device, path in heuristic.items()})
    traces = {}
    for name, path in logs.items():
        stream = parse_log(path)
        traces[name] = stream
        result['runs'][name] = dict(
            log_name=path.name, log_sha256=digest(path), frame_count=len(stream['frames']),
            candidates=sum(len(f['detections']) for f in stream['frames']),
            predictions=stream['events'], **summarize(stream, coco, gt, include_tracking))
    result['same_outputs_between_chips'] = {}
    for model in ('dense4', 'hl'):
        if all(f'{model}_{chip}' in traces for chip in CHIPS):
            result['same_outputs_between_chips'][model] = traces[f'{model}_s3'] == traces[f'{model}_p4']
    if 'hl_host' in traces:
        result['host_parity'] = {chip: traces['hl_host'] == traces[f'hl_{chip}']
                                 for chip in CHIPS if f'hl_{chip}' in traces}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for device in (*CHIPS, 'host'):
        parser.add_argument('--' + device, type=Path, help='Heuristic log, same integer UART scales as Dense4')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--no-tracking', action='store_true', help='Do not compute sparse TrackEval diagnostics')
    args = parser.parse_args()
    inputs = {k: v for k, v in vars(args).items() if k in (*CHIPS, 'host') and v is not None}
    report = compare(inputs, not args.no_tracking)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(payload + '\n')
        for name, run in report['runs'].items():
            for split in ('all', 'test'):
                values = run[split]
                d, c = values['detection'], values['counting']
                print(name, split, 'event TP/FP/FN', c['tp'], c['fp'], c['fn'],
                      'MAE ms', c['matched_time_mae_ms'], 'boxes TP/FP/FN', d['tp'], d['fp'], d['fn'],
                      'F1/AP50/AP50-95', d['f1'], d['map50'], d['map50_95'])
    else:
        print(payload)


if __name__ == '__main__':
    main()
