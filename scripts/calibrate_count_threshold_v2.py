#!/usr/bin/env python3
"""Select a deployed threshold/tracker from a verified validation prefix.

The neural checkpoint is already frozen. No detector is run here. Only complete,
source-matched observations from frame zero through the validation end are
replayed, and every tested threshold/tracker is reported.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.replay_tracking_v2 import replay
from src.evaluation.detection import parse_detections
from src.evaluation.pipeline import SPLITS, evaluate_pipeline

CODE_FILES=(
    'scripts/calibrate_count_threshold_v2.py', 'scripts/replay_tracking_v2.py',
    'src/inference/pipeline.py', 'src/tracking/__init__.py',
    'src/tracking/motion.py', 'src/tracking/robust.py',
    'src/counting/__init__.py', 'src/counting/line_counter.py',
    'src/evaluation/pipeline.py', 'src/evaluation/detection.py',
    'src/evaluation/events.py', 'src/detection/common.py',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _positive_number(value,name):
    try:
        result=float(value)
    except (TypeError,ValueError) as exc:
        raise ValueError(f'{name} must be a positive finite number') from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'{name} must be a positive finite number')
    return result


def validate_calibration_source(source,coco,events,protocol):
    """Validate source identity and the complete causal prefix before selection.

    This check reads only prefix detection arrays, never future frame results.
    It returns the actual checks for the saved calibration provenance.
    """
    metadata=source.get('metadata',{})
    info=coco.get('info',{})
    hashes={
        'predictions':metadata.get('source_sha256'),
        'validation_annotations':info.get('source_sha256'),
        'event_ground_truth':events.get('source_sha256'),
    }
    for name,value in hashes.items():
        if not isinstance(value,str) or not re.fullmatch(r'[0-9a-fA-F]{64}',value):
            raise ValueError(f'Missing or invalid source_sha256 in {name}')
    if len({value.lower() for value in hashes.values()}) != 1:
        raise ValueError('Prediction, validation annotation and event source hashes differ')

    fps=_positive_number(metadata.get('fps'),'Prediction FPS')
    for name,value in [('Validation FPS',info.get('frame_rate')),
                       ('Event GT FPS',events.get('frame_rate'))]:
        if not math.isclose(_positive_number(value,name),fps,rel_tol=0,abs_tol=1e-6):
            raise ValueError(f'{name} differs from prediction FPS')
    dimensions={}
    for axis in ('width','height'):
        expected=_positive_number(metadata.get(axis),f'Prediction {axis}')
        if not expected.is_integer():
            raise ValueError(f'Prediction {axis} must be an integer')
        dimensions[axis]=int(expected)
        for name,value in [('Validation',info.get(axis)),('Event GT',events.get(axis))]:
            if _positive_number(value,f'{name} {axis}') != expected:
                raise ValueError(f'{name} {axis} differs from prediction dimensions')

    start,end,inclusive=SPLITS['validation']
    declared=protocol.get('validation_interval_seconds')
    if declared != [start,end] or not inclusive:
        raise ValueError('Calibration protocol must match the frozen inclusive validation interval')
    if protocol.get('replay_observation_end_seconds') != end:
        raise ValueError('Replay endpoint must equal the validation endpoint')
    final_index=math.floor(end*fps+1e-9)
    required_count=final_index+1
    frames=source.get('frames')
    if not isinstance(frames,list) or len(frames)<required_count:
        raise ValueError(f'Complete validation prefix requires frames 0 through {final_index}')
    if metadata.get('start_frame',0) != 0:
        raise ValueError('Calibration observations must start at frame zero')
    for index,frame in enumerate(frames[:required_count]):
        value=frame.get('frame_index')
        if isinstance(value,bool) or not isinstance(value,int) or value != index:
            raise ValueError(f'Calibration frames must be ordered and contiguous from zero; expected {index}')
        try:
            timestamp=float(frame.get('timestamp'))
        except (TypeError,ValueError) as exc:
            raise ValueError(f'Missing/invalid timestamp at frame {index}') from exc
        if not math.isfinite(timestamp) or not math.isclose(timestamp,index/fps,rel_tol=0,abs_tol=1e-6):
            raise ValueError(f'Timestamp/frame-index mismatch at frame {index}')
        if 'tracking_detections' not in frame or not isinstance(frame['tracking_detections'],list):
            raise ValueError(f'Frame {index} requires stored tracking_detections')
        if any(not isinstance(row,(list,tuple)) for row in frame['tracking_detections']):
            raise ValueError(f'Frame {index} tracking_detections must be pixel xyxy+score rows')
        parse_detections(frame['tracking_detections'])

    images=coco.get('images',[])
    if len(images)!=6:
        raise ValueError('The frozen Capping validation set must contain all six images')
    validation_indices=[]
    image_ids=set()
    for image in images:
        index=image.get('frame_index')
        if isinstance(index,bool) or not isinstance(index,int) or not 0<=index<=final_index:
            raise ValueError('Validation frame index is outside the complete replay prefix')
        if index in validation_indices or image.get('id') in image_ids:
            raise ValueError('Validation frame indices and image IDs must be unique')
        if image.get('split')!='validation':
            raise ValueError('Every supplied validation image must declare split=validation')
        try:
            timestamp=float(image.get('timestamp'))
        except (TypeError,ValueError) as exc:
            raise ValueError('Validation image timestamp is missing/invalid') from exc
        if not start<=timestamp<=end or not math.isclose(timestamp,index/fps,rel_tol=0,abs_tol=1e-6):
            raise ValueError('Validation image timestamp conflicts with its frame index/window')
        if any(image.get(axis)!=dimensions[axis] for axis in dimensions):
            raise ValueError('Validation image dimensions differ from prediction dimensions')
        validation_indices.append(index)
        image_ids.add(image['id'])

    true_events=[]
    for event in events.get('events',[]):
        timestamp=float(event['timestamp'])
        if not math.isfinite(timestamp):
            raise ValueError('Event GT timestamp must be finite')
        if start<=timestamp<=end:
            if event.get('split','validation')!='validation':
                raise ValueError('Event GT split conflicts with the validation window')
            true_events.append(event)
    if len(true_events)!=protocol.get('ground_truth_event_count') or not true_events:
        raise ValueError('Validation event count differs from the frozen protocol')
    configured_anchor=source.get('config',{}).get('anchor','center')
    if configured_anchor!=events.get('line',{}).get('anchor','center'):
        raise ValueError('Prediction and event GT bottle anchors differ')

    return {
        'source_sha256':hashes['predictions'].lower(), 'source_hashes':hashes,
        'source_hashes_match':True, 'fps':fps, **dimensions,
        'gt_fps_and_dimensions_match':True,
        'contiguous_prefix_verified':True, 'first_frame_index':0,
        'last_frame_index':final_index, 'verified_frame_count':required_count,
        'last_replayed_timestamp':final_index/fps,
        'all_required_tracking_detections_present_and_valid':True,
        'timestamp_tolerance_s':1e-6,
        'validation_frame_indices':sorted(validation_indices),
        'validation_image_count':len(images), 'validation_event_count':len(true_events),
        'validation_interval_seconds':[start,end],
        'future_frame_count_not_replayed':len(frames)-required_count,
    }


def code_snapshot():
    return {name:digest(ROOT/name) for name in CODE_FILES}


def runtime_provenance():
    versions={}
    for name in ('numpy','scipy','opencv-python-headless','opencv-python'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:continue
    return {'python':sys.version,'python_implementation':platform.python_implementation(),
            'platform':platform.platform(),'packages':versions,
            'detector_inference_executed':False,
            'scope':'Local replay, tracking, counting and metric computation only; not a detector speed benchmark'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--config-output',required=True)
    args=p.parse_args()
    path=ROOT/args.predictions;destination=ROOT/args.output;config_path=ROOT/args.config_output
    if destination.exists() or config_path.exists():
        raise FileExistsError('Calibration output already exists')
    input_paths={'prediction':path,
        'validation_annotations':ROOT/'data/annotations/capping_manual_validation.json',
        'events_gt':ROOT/'data/annotations/capping_events_gt.json',
        'protocol':ROOT/'configs/v2/count_threshold_protocol.json'}
    input_bytes={name:file.read_bytes() for name,file in input_paths.items()}
    input_hashes={name:hashlib.sha256(value).hexdigest() for name,value in input_bytes.items()}
    documents={name:json.loads(value) for name,value in input_bytes.items()}
    source,coco,events,protocol=(documents[name] for name in ('prediction','validation_annotations','events_gt','protocol'))
    checks=validate_calibration_source(source,coco,events,protocol)
    codes=code_snapshot()
    # Future observations are not passed to replay even if the source log is full-length.
    prefix={**source,'frames':source['frames'][:checks['verified_frame_count']]}
    rows=[]
    for implementation in protocol['tracker_implementations']:
        for threshold in protocol['thresholds']:
            predictions=replay(prefix,implementation,threshold,end_time=protocol['replay_observation_end_seconds'])
            result=evaluate_pipeline(predictions,coco,events,split='validation',include_sampled_tracking=False)
            if result['alignment']['missing_prediction_frames'] or result['alignment']['timestamp_discrepancies']:
                raise RuntimeError('Verified validation prefix failed exact GT frame alignment')
            c=result['counting'];d=result['detection']
            rows.append({'implementation':implementation,'threshold':threshold,
                'ground_truth_count':c['ground_truth_count'],'predicted_count':c['predicted_count'],
                'event_tp':c['tp'],'event_fp':c['fp'],'event_fn':c['fn'],'event_f1':c['f1'],
                'absolute_count_error':c['absolute_error'],'detection_f1':d['f1'],
                'detection_tp':d['tp'],'detection_fp':d['fp'],'detection_fn':d['fn'],
                'max_replayed_timestamp':predictions['frames'][-1]['timestamp']})
    if not rows:
        raise ValueError('Calibration protocol must contain threshold/tracker candidates')
    def key(row):
        return (row['event_f1'] or 0,-row['absolute_count_error'],row['detection_f1'] or 0,
                -row['detection_fp'],row['implementation']=='motion',row['threshold'])
    best=max(rows,key=key)
    if code_snapshot()!=codes:
        raise RuntimeError('Calibration code changed during replay; discard this run')
    if any(digest(file)!=input_hashes[name] for name,file in input_paths.items()):
        raise RuntimeError('Calibration input changed during replay; discard this run')
    cfg=copy.deepcopy(source['config'])
    cfg['detection_threshold']=best['threshold'];cfg['tracking']['high_threshold']=best['threshold']
    cfg['tracking']['implementation']=best['implementation'];cfg['threads']=4
    cfg['model_thresholds']={source['detector_mode']:best['threshold']}
    cfg['v2_count_calibration']=str(destination.relative_to(ROOT))
    config_bytes=json.dumps(cfg,indent=2,allow_nan=False).encode()
    report={'candidate_model':source['model_name'],'mode':source['detector_mode'],
        'scope':'validation-only calibration of frozen checkpoint; same-recording adaptation',
        'protocol':protocol,'validation_annotations_sha256':input_hashes['validation_annotations'],
        'events_gt_sha256':input_hashes['events_gt'],'prediction_sha256':input_hashes['prediction'],
        'protocol_sha256':input_hashes['protocol'],'source_integrity_checks':checks,
        'runtime':runtime_provenance(),'code_sha256':codes,'code_and_inputs_unchanged_during_replay':True,
        'rows':rows,'selected':best,'new_sources_consulted':False,'former_test_metrics_consulted':False,
        'config':str(config_path.relative_to(ROOT)),
        'config_sha256':hashlib.sha256(config_bytes).hexdigest()}
    config_path.parent.mkdir(parents=True,exist_ok=True)
    destination.parent.mkdir(parents=True,exist_ok=True)
    config_path.write_bytes(config_bytes)
    destination.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({'candidate':source['model_name'],'selected':best},ensure_ascii=False))


if __name__=='__main__':main()
