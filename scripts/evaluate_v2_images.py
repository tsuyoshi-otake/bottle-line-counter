#!/usr/bin/env python3
"""Evaluate fixed models on every image in a declared COCO annotation set.

No training, threshold search, image selection, or domain-specific postprocessing
is performed here. Previously inspected material must be labelled development
regression; a new dataset does not by itself establish counting accuracy.
"""
import os
os.environ['ORT_DISABLE_TELEMETRY']='1'
import argparse, hashlib, json, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
from src.inference.pipeline import create_detector,infer_frame
from src.evaluation.detection import evaluate_detection


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_images(config_path,annotations_path,mode,full_frame=False,scope='development_regression'):
    if mode == 'opencv':
        raise ValueError('OpenCV MOG2 requires a continuous video/background history; independent still-image evaluation is not valid for this stateful mode')
    config_path=ROOT/config_path;annotations_path=ROOT/annotations_path
    cfg=json.loads(config_path.read_text());data=json.loads(annotations_path.read_text())
    if full_frame:cfg['roi']=[0,0,1,1]
    operating=float(cfg['detection_threshold'])
    if not math.isfinite(operating) or not 0 <= operating <= 1:
        raise ValueError('Operating detection threshold must be finite and in [0,1]')
    # A user-selected operating threshold below .001 must not lose proposals
    # before the operating confusion matrix is formed.
    floor=min(.001,operating)
    det=create_detector(mode,cfg,threshold=floor)
    predictions={};operating_predictions={};image_hashes={};times=[]
    for im in data['images']:
        path=ROOT/im['file_name'];image_hashes[im['file_name']]=digest(path)
        if im.get('sha256') and image_hashes[im['file_name']]!=im['sha256']:
            raise RuntimeError(f'Image checksum mismatch: {path}')
        image=cv2.imread(str(path))
        if image is None:raise FileNotFoundError(path)
        if list(image.shape[:2])!=[im['height'],im['width']]:
            raise ValueError(f'Annotation/image size mismatch: {path}')
        start=time.perf_counter();p=infer_frame(det,image,mode,cfg);times.append((time.perf_counter()-start)*1000)
        predictions[im['id']]=p.tolist()
        operating_predictions[im['id']]=p[p[:,4]>=operating].tolist()
    results={}
    for split in sorted({'all'}|{im.get('split','test') for im in data['images']}):
        images=[im for im in data['images'] if split=='all' or im.get('split','test')==split]
        ids={im['id'] for im in images}
        subset={**data,'images':images,'annotations':[a for a in data['annotations'] if a['image_id'] in ids]}
        selected_operating={k:v for k,v in operating_predictions.items() if k in ids}
        # COCO AP uses a fixed maxDets=100. Operating TP/FP/FN must include
        # every emitted detection at the deployed threshold, including >100.
        operating_cap=max(100,max((len(v) for v in selected_operating.values()),default=0))
        operating_result=evaluate_detection(subset,selected_operating,max_dets=operating_cap)
        operating_result.update(
            confusion_scope='All emitted operating-threshold detections; no evaluator truncation. Explicit crowd matching still applies.',
            operating_detection_cap=None,
            ap_scope='Operating-threshold diagnostic AP with a nontruncating per-image cap; these AP fields are not the low-floor COCO AP100 result. Use low_floor_ap for COCO AP100.')
        ap_result=evaluate_detection(subset,{k:v for k,v in predictions.items() if k in ids},max_dets=100)
        ap_result['ap_scope']='COCO-style 101-point bbox AP, maxDets=100, from proposals retained at the recorded low score floor.'
        results[split]={'operating':operating_result,'low_floor_ap':ap_result}
    model_path=getattr(det,'model_path',None)
    result={'schema_version':'v2-fixed-image-evaluation','mode':mode,'model_name':det.name,
        'scope':scope,'annotations':str(annotations_path.relative_to(ROOT)),
        'annotation_sha256':digest(annotations_path),'dataset_info':data.get('info',{}),
        'config_path':str(config_path.relative_to(ROOT)),'config_sha256':digest(config_path),
        'model_path':str(model_path) if model_path else None,
        'model_sha256':digest(model_path) if model_path else None,
        'operating_threshold':operating,'ap_score_floor':floor,'roi':cfg['roi'],
        'full_frame_override':bool(full_frame),
        'operating_metric_scope':'All emitted detections at the operating threshold; no additional evaluator top-100 truncation.',
        'evaluation_script_sha256':digest(__file__),
        'model_or_threshold_selection':False,'images_excluded':0,
        'counting_status':'not evaluated: still-image metrics do not establish passage accuracy',
        'image_sha256':image_hashes,'latency_ms':times,
        'latency_scope':'Each actual image call, no warmup; diagnostic only, not the controlled CPU benchmark.',
        'predictions':{str(k):v for k,v in predictions.items()},'results':results}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--annotations',required=True)
    p.add_argument('--mode',required=True);p.add_argument('--output',required=True)
    p.add_argument('--full-frame',action='store_true');p.add_argument('--scope',required=True)
    args=p.parse_args();cv2.setNumThreads(1)
    destination=ROOT/args.output
    if destination.exists():raise FileExistsError(destination)
    result=evaluate_images(args.config,args.annotations,args.mode,args.full_frame,args.scope)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    summary={split:{'tp':r['operating']['tp'],'fp':r['operating']['fp'],'fn':r['operating']['fn'],
        'f1':r['operating']['f1'],'map50':r['low_floor_ap']['map50'],'map50_95':r['low_floor_ap']['map50_95']}
        for split,r in result['results'].items()}
    print(json.dumps({'mode':args.mode,'scope':args.scope,'metrics':summary},ensure_ascii=False))


if __name__=='__main__':main()
