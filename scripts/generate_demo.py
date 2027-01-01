#!/usr/bin/env python3
"""Render an H.264 side-by-side technical demo using saved real inference only."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse,json,subprocess,hashlib
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont

def font(size,bold=False):
    path='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf'
    try:return ImageFont.truetype(path,size)
    except OSError:return ImageFont.load_default(size=size)

def text(image,xy,value,size=24,color=(229,238,245),bold=False):
    ImageDraw.Draw(image).text(xy,str(value),font=font(size,bold),fill=color)

def base_canvas(model_name,source_fps,final_count=None,ground_truth_count=None,event_f1=None,model_bytes=None):
    im=Image.new('RGB',(1920,1080),(12,20,29));d=ImageDraw.Draw(im)
    d.rectangle((0,0,1920,6),fill=(50,219,174))
    text(im,(40,32),'BOTTLE LINE COUNTER',40,bold=True)
    subtitle=(f'MODEL {model_bytes:,} BYTES  /  OFFLINE CPU INFERENCE  /  REAL VIDEO'
              if model_bytes is not None else 'TRANSPARENT GLASS  /  OFFLINE CPU INFERENCE  /  REAL VIDEO')
    text(im,(42,87),subtitle,19,(134,160,180))
    text(im,(1335,39),'ENVIRONMENT ADAPTATION STUDY',20,(239,196,87),True)
    text(im,(1335,76),'Same recording across temporal splits',19,(173,188,201))
    if final_count is not None and ground_truth_count is not None:
        f1_label=f' | Event F1: {event_f1:.2f}' if event_f1 is not None else ''
        text(im,(1335,107),f'Final: {final_count} / GT: {ground_truth_count}{f1_label}',17,(173,188,201))
    for x,title in [(40,'01  ORIGINAL FOOTAGE'),(980,'02  DETECTION + TRACKING RESULTS')]:
        text(im,(x,144),title,23,(173,196,213),True);d.rounded_rectangle((x-2,185,x+902,695),radius=8,outline=(43,63,79),width=2)
    for x in [40,510,980,1450]:d.rounded_rectangle((x,726,x+430,875),radius=12,fill=(22,34,46),outline=(44,63,80))
    for x,label in [(64,'COUNTED PRODUCTS'),(534,'OBSERVED RATE'),(1004,'CPU INFERENCE'),(1474,'SOURCE PLAYBACK')]:text(im,(x,744),label,19,(139,164,184),True)
    d.rounded_rectangle((40,900,1880,977),radius=8,fill=(18,29,40))
    text(im,(58,916),'PASSAGE EVENTS',18,(139,164,184),True)
    text(im,(40,993),'Source: Capping machine in action | Work With Sounds / La Fonderie | CC BY 3.0',20,(162,182,199))
    text(im,(40,1024),'commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm   |   creativecommons.org/licenses/by/3.0/',17,(133,154,174))
    text(im,(40,1050),'Changes: audio removed, resized, side-by-side layout, model predictions and count overlays. No production accuracy claim.',16,(133,154,174))
    return im

def render_frame(source,record,result,base):
    im=base.copy();h,w=source.shape[:2];cfg=result['config'];scale=900/w;processed=source.copy()
    for track in record['tracks']:
        if not track.get('observed',True):continue
        color=(92,224,150) if track.get('counted') else (245,191,69)
        x1,y1,x2,y2=[round(v) for v in track['bbox']]
        cv2.rectangle(processed,(x1,y1),(x2,y2),color,4)
        cv2.putText(processed,f'ID {track["id"]} | {track["score"]:.2f}',(max(x1,0),max(y1-10,27)),cv2.FONT_HERSHEY_SIMPLEX,.85,color,2,cv2.LINE_AA)
    line=cfg['line'];a=np.array(line['a'])*[w,h];b=np.array(line['b'])*[w,h];delta=b-a;mid=(a+b)/2
    normal=np.array([-delta[1],delta[0]])/(np.linalg.norm(delta)+1e-9)*line['direction']
    cv2.line(processed,tuple(a.astype(int)),tuple(b.astype(int)),(29,225,249),4)
    cv2.arrowedLine(processed,tuple((mid-normal*70).astype(int)),tuple((mid+normal*70).astype(int)),(29,225,249),4,tipLength=.25)
    for x,frame in [(40,source),(980,processed)]:
        frame=cv2.resize(frame,(900,506),interpolation=cv2.INTER_AREA);im.paste(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),(x,187))
    metrics=record['metrics'];count=record['total'];time=record['timestamp'];elapsed=time+1/result['metadata']['fps']
    text(im,(64,781),f'{count:04d}',56,(76,225,175),True)
    text(im,(534,790),f'{metrics["throughput_per_minute"]:.1f}',44,bold=True);text(im,(728,812),'bottles / min',19,(151,176,195))
    text(im,(534,845),f'{metrics["throughput_per_hour"]:.0f} / hour equivalent  |  {min(60,elapsed):.1f}s observed',15,(139,164,184))
    text(im,(1004,790),f'{metrics["inference_fps"]:.1f}',44,bold=True);text(im,(1208,812),'FPS',20,(151,176,195))
    text(im,(1004,845),f'{metrics["inference_latency_ms"]:.1f} ms / frame  |  CPU, FP32, batch 1',15,(139,164,184))
    text(im,(1474,790),f'{result["metadata"]["fps"]:.0f}',44,bold=True);text(im,(1648,812),'FPS',20,(151,176,195))
    text(im,(1474,845),f'{time:05.2f} / {result["metadata"]["duration"]:.2f} seconds',16,(139,164,184))
    d=ImageDraw.Draw(im);tx1,tx2,ty=310,1845,938;d.line((tx1,ty,tx2,ty),fill=(64,83,98),width=3)
    dur=result['metadata']['duration'];d.line((tx1,ty,tx1+(tx2-tx1)*time/dur,ty),fill=(47,203,161),width=4)
    for event in result['events']:
        if event.get('confirmed_at',event['timestamp'])<=time:
            xx=tx1+(tx2-tx1)*event['timestamp']/dur;d.ellipse((xx-6,ty-6,xx+6,ty+6),fill=(74,233,181))
            text(im,(xx-28,ty+11),f'{event["timestamp"]:.2f}s',13,(155,183,199))
    # Actual model is visible on the panel, not an unrelated brand label.
    model_label=result['model_name']
    if result['metadata'].get('model_file_bytes') is not None:model_label+=f" | {result['metadata']['model_file_bytes']:,} bytes"
    d.rectangle((994,654,1866,684),fill=(15,25,34));text(im,(1006,659),model_label,17,(196,214,227))
    return im

def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser();p.add_argument('--video',default='data/raw/capping.webm');p.add_argument('--results',required=True);p.add_argument('--output',default='demo/bottle-line-counter-demo.mp4');args=p.parse_args()
    source=ROOT/args.video;result=json.loads((ROOT/args.results).read_text());actual=hashlib.sha256(source.read_bytes()).hexdigest()
    if actual!=result['metadata']['source_sha256']:raise ValueError('Demo source does not match prediction input bytes')
    output=ROOT/args.output;output.parent.mkdir(parents=True,exist_ok=True);fps=result['metadata']['fps']
    gt=json.loads((ROOT/'data/annotations/capping_events_gt.json').read_text())
    if actual!=gt.get('source_sha256',gt.get('info',{}).get('source_sha256')):
        raise ValueError('This credited renderer requires the original Capping source; use the generic pipeline MP4 exporter for other inputs')
    from src.evaluation.events import evaluate_events
    line_matches=all(result['config']['line'].get(k)==gt['line'].get(k) for k in ['a','b','direction'])
    start=result['metadata'].get('start_frame',0)/fps;end=result['metadata'].get('end_frame_exclusive',result['metadata']['frame_count'])/fps
    relevant_gt=[e for e in gt['events'] if start<=e['timestamp']<end]
    event_check=evaluate_events(result['events'],relevant_gt,line=gt['line']) if line_matches else None
    base=base_canvas(result['model_name'],fps,result['total_count'],len(relevant_gt) if event_check else None,event_check['f1'] if event_check else None,result['metadata'].get('model_file_bytes'))
    cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,result['metadata'].get('start_frame',0))
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    process=subprocess.Popen(command,stdin=subprocess.PIPE);poster=None;rendered=0
    try:
        for record in result['frames']:
            ok,frame=cap.read()
            if not ok:raise RuntimeError('Source ended before stored predictions')
            im=render_frame(frame,record,result,base);process.stdin.write(im.tobytes());rendered+=1
            if record['timestamp']>=12 and poster is None:poster=im.copy()
    finally:
        cap.release();process.stdin.close();process.wait(timeout=60)
    if process.returncode:raise RuntimeError('Demo encoder failed')
    if poster is not None:poster.save(output.with_suffix('.png'))
    meta={'file':str(output.relative_to(ROOT)),'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'bytes':output.stat().st_size,'frames':rendered,'fps':fps,'width':1920,'height':1080,'codec':'H.264','audio':False,'source_sha256':actual,'result_sha256':hashlib.sha256((ROOT/args.results).read_bytes()).hexdigest(),'source_credit':cfg_credit(result),'license':'CC-BY-3.0','scope':'Same-recording environment adaptation; not independent production validation','event_f1':event_check['f1'] if event_check else None,'gt_count':len(relevant_gt) if event_check else None,'final_count':result['total_count']}
    output.with_suffix('.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))

def cfg_credit(result):return result['config'].get('source_credit','Work With Sounds / La Fonderie, Capping machine in action, CC BY 3.0')

if __name__=='__main__':main()
