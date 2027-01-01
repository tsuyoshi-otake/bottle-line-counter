#!/usr/bin/env python3
"""Compare trackers using exactly the same stored high/low detections.

This does not run or benchmark a detector. The original observations, settings,
GT and thresholds are fixed, so changes are attributable to tracking/counting.
"""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.inference.pipeline import make_counter,make_tracker


def replay(source,implementation,high_threshold=None,end_time=None):
    cfg=copy.deepcopy(source['config']);cfg.setdefault('tracking',{})['implementation']=implementation
    if high_threshold is not None:
        original_floor=min(float(cfg['detection_threshold']),float(cfg['tracking'].get('low_threshold',.1)))
        if not original_floor<=float(high_threshold)<=1:
            raise ValueError('Threshold is below the stored proposal floor or above one')
        cfg['detection_threshold']=float(high_threshold)
    high=float(cfg['detection_threshold']);low=min(high,cfg['tracking'].get('low_threshold',.1))
    tracker=make_tracker({**cfg['tracking'],'high_threshold':high,'low_threshold':low})
    counter=make_counter(cfg,source['metadata']['width'],source['metadata']['height'])
    frames=[];timings=[]
    for frame in source['frames']:
        if end_time is not None and frame['timestamp']>end_time:break
        if 'tracking_detections' not in frame:
            raise ValueError('Replay requires stored tracking_detections, not only high-confidence boxes')
        timestamp=frame['timestamp'];start=time.perf_counter()
        tracks=tracker.update(frame['tracking_detections'],timestamp)
        events=counter.update(tracks,timestamp);timings.append((time.perf_counter()-start)*1000)
        for tr in tracks:tr['counted']=tr['id'] in counter.counted_ids
        strong=[d for d in frame['tracking_detections'] if d[4]>=high]
        frames.append({'frame_index':frame['frame_index'],'timestamp':timestamp,
            'detections':strong,'tracking_detections':frame['tracking_detections'],
            'tracks':[t for t in tracks if t['confirmed']],
            'events':events,'total':counter.count})
    return {'schema_version':'v2-tracker-replay','model_name':source['model_name'],
        'detector_mode':source['detector_mode'],'config':cfg,
        'metadata':{**source['metadata'],'tracker_implementation':implementation,
                    'processed_frames':len(frames),'end_frame_exclusive':frames[-1]['frame_index']+1 if frames else 0},
        'frames':frames,'events':counter.events,'total_count':counter.count,
        'counter_diagnostics':counter.stats,'detector_inference_executed':False,
        'scope':'Development replay of identical stored detections; not a fresh unseen-video evaluation.',
        'tracking_latency_ms':timings,'detector_and_pipeline_benchmark':None}


def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True)
    p.add_argument('--implementation',choices=['motion','robust_v2'],required=True);p.add_argument('--output',required=True)
    args=p.parse_args();path=ROOT/args.predictions;destination=ROOT/args.output
    if destination.exists():raise FileExistsError(destination)
    result=replay(json.loads(path.read_text()),args.implementation)
    result['input_prediction_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({'implementation':args.implementation,'count':result['total_count']}))


if __name__=='__main__':main()
