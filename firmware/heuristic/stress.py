# SPDX-License-Identifier: MIT
"""Host-only perturbations after freeze. Always run the same C code without refitting."""
import argparse
import json
import shutil
import subprocess
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from evaluate import ROOT, EVENT_GT, INDICES, parse_log, sampled_annotations, summarize, digest
from src.evaluation.events import evaluate_events

HL = Path(__file__).resolve().parent
DENSE = HL.parent/'esp32s3'


def cases(rgb):
    yield 'original',rgb
    yield 'exposure_70pct', (rgb.astype(np.uint16)*7//10).astype(np.uint8)
    yield 'grayscale',np.repeat((rgb.astype(np.uint16).sum(1, keepdims=True)//3).astype(np.uint8),3,axis=1)
    yield 'red_blue_swap',rgb[:,::-1]
    yield 'down_8px',np.pad(rgb[:,:,:-8,:],((0,0),(0,0),(8,0),(0,0)),mode='edge')
    yield 'down_16px',np.pad(rgb[:,:,:-16,:],((0,0),(0,0),(16,0),(0,0)),mode='edge')
    yield 'blur_x_11px',np.stack([cv2.blur(ch,(11,1)) for ch in rgb.reshape(-1,192,512)]).reshape(rgb.shape)


def run(out,tmp):
    out.mkdir(exist_ok=True,parents=True)
    gt=json.loads(EVENT_GT.read_text())
    for key,path,files in (('hl',HL,['host.c','core.c']),
                           ('dense',DENSE,['host.c','main/dense.c','main/track.c'])):
        subprocess.run(['cc','-O3','-ffp-contract=fast',*files,'-lm','-o',str(tmp/key)],cwd=path,check=True)
    (tmp/'main').mkdir()
    shutil.copy(DENSE/'main/dense4.bin',tmp/'main/dense4.bin')
    meta=json.loads((DENSE/'evidence/runs.json').read_text())
    assert digest(tmp/'main/dense4.bin')==meta['model_sha256']
    assert digest(DENSE/'frames.bin')==meta['source_tensor_sha256']
    src=ROOT/'data/raw/capping.webm'
    assert digest(src)==gt['source_sha256']
    inp=tmp/'frames.bin'
    rgb=np.memmap(DENSE/'frames.bin',mode='r',dtype=np.uint8,offset=16,shape=(104,3,192,512))
    def process(label,indices):
        for k in ['hl','dense']:
            log=out/f'{label}-{k}.txt'
            with log.open('wb') as dest:
                subprocess.run([str(tmp/k),str(inp)],cwd=tmp,stdout=dest,check=True)
            yield k,parse_log(log,indices,dense_host=(k=='dense'))
    scores={}
    for label,data in cases(rgb):
        with inp.open('wb') as file:
            file.write(struct.pack('<4I',0x354c5442,len(data),5,25))
            file.write(data.tobytes())
        scores[label]={}
        for method,preds in process(label,INDICES):
            # Camera shifts preserve x and the orthogonal line. Shift the label point along the line.
            dy=0 if not label.startswith('down') else (8 if label.startswith('down_8') else 16)*626/174
            truth=[{**event,'y':event['y']+dy,'point':[event['x'],event['y']+dy]} for event in gt['events']]
            e=evaluate_events(preds['events'],truth,line=gt['line'])
            scores[label][method]={k:e[k] for k in ('tp','fp','fn','predicted_count','f1')}
        print(label,scores[label],flush=True)
    (out/'stress.json').write_text(json.dumps(scores,indent=2)+'\n')
    cap=cv2.VideoCapture(str(src))
    with inp.open('wb') as file:
        file.write(struct.pack('<4I',0x354c5442,517,1,25))
        for i in range(517):
            ok,image=cap.read()
            assert ok
            v=np.full((192,512,3),114,np.uint8)
            v[9:183]=cv2.resize(image[238:864,:1843],(512,174),interpolation=cv2.INTER_AREA)
            chw=v[:,:,::-1].transpose(2,0,1)
            if i%5==0: assert np.array_equal(chw,rgb[i//5])
            file.write(chw.tobytes())
    cap.release()
    results={}
    for method,preds in process('full',range(517)):
        results[method]=summarize(preds,sampled_annotations(gt,range(517)),gt,True)
        print(method,results[method]['all']['assigned_boxes'],results[method]['all']['counting']['f1'])
    (out/'full.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with TemporaryDirectory() as tmp:
        run(args.out.resolve(),Path(tmp))
