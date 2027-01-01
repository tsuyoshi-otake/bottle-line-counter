# SPDX-License-Identifier: MIT
"""Search executable integer rules. Training/validation only, no input from either test or Dense4."""
import argparse
import ctypes as ct
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 1731


def dataset():
    annotations = ROOT / "data/annotations"
    labels, split = {}, {}
    for name, role in (("train_reviewed", "train"), ("manual_validation", "validation")):
        doc = json.loads((annotations / f"capping_{name}.json").read_text())
        for im in doc["images"]:
            f = im["frame_index"]
            assert im["split"] == role and (0 <= f < 225 if role == "train" else 245 <= f <= 317)
            split[f] = role
            labels[f] = [tuple(map(int, a["bbox"])) for a in doc["annotations"] if a["image_id"] == im["id"]]
    src = ROOT / "data/raw/capping.webm"
    digest = sha256(src.read_bytes()).hexdigest()
    assert digest == "eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088"
    video, images = cv2.VideoCapture(str(src)), {}
    # The replay loader uses the identical RGB crop. Decoding/resize is outside the kernel.
    for f in range(max(labels)+1):
        ok, bgr = video.read()
        assert ok
        if f in labels:
            v = np.full((192, 512, 3), 114, np.uint8)
            v[9:183] = cv2.resize(bgr[238:864, :1843], (512, 174), interpolation=cv2.INTER_AREA)
            images[f] = v[:, :, ::-1].transpose(2,0,1).copy()
    video.release()
    return images, labels, split


def fit(images, labels, split, size=24):
    """Mine local contrast tests. Reweight misses and false alarms after each choice."""
    rng = np.random.default_rng(SEED)
    # Two signed offsets around the presumed mouth/shoulder in the green plane.
    rows = rng.integers(-29, 36, (6144, 2))
    cols = rng.integers(-16, 17, (6144, 2))
    offsets = rows * 512 + cols
    samples, positive = [], []
    for f, im in images.items():
        if split[f] != "train":
            continue
        centers = [((x*2+w)*256+921)//1843 for x, y, w, h in labels[f]]
        for cx in range(300, 493, 2):
            delta = min((abs(t-cx) for t in centers), default=999)
            if 2 < delta < 13:
                continue
            samples.append(im[1].ravel()[64*512+cx+offsets])
            positive.append(delta <= 2)
    samples = np.asarray(samples, np.int16)
    margin = samples[:,:,0]-samples[:,:,1]
    truth = np.asarray(positive, bool)
    pos = np.sort(margin[truth],axis=0)
    cuts = np.maximum(pos[len(pos)//8]-1, 8)
    hit = (margin > cuts).T.copy()
    # Use integer class-balanced cost, emphasize hard negatives and near misses.
    votes = np.zeros(len(truth),np.int32)
    avail = np.ones(len(offsets),bool)
    chosen = []
    for k in range(size):
        w = 1 << np.minimum(np.where(truth, k-votes, votes), 11)
        weights = np.where(truth, (w*1000000)//w[truth].sum(), -(w*1000000//w[~truth].sum()))
        gain = hit @ weights.astype(np.int32)
        j = int(np.where(avail,gain,-10000000).argmax())
        chosen.append([*map(int,offsets[j]), int(cuts[j])])
        votes += hit[j]
        avail[j] = False
    return chosen


def header(rules, cut, red, weak, minimum, edge=11):
    return (f"#define N {len(rules)}\n#define RED {red}\n#define WEAK {weak}\n"
            f"#define EDGE {edge}\n#define MINRED {minimum}\n#define CUT {cut}\n"
            "static const short R[N][3]={\n" +
            ",\n".join("{%d,%d,%d}" % tuple(x) for x in rules) + "};\n")


def compile_search(tmp, rules):
    # Compile the same scanner once, binding the search knobs at runtime.
    tmp = Path(tmp)
    code = (HERE / "core.c").read_text()
    dyn = header(rules, 1, 1, 1, 1).split("static const")[1].replace("R[N]", "R[]")
    code = code.replace('#include "rules.h"', 'int N,RED,WEAK,MINRED,CUT,EDGE;\nstatic const'+dyn)
    (tmp / 'search.c').write_text(code)
    subprocess.run(["cc","-std=c11","-O3","-shared","-fPIC", "-I", str(HERE),
                    str(tmp/'search.c'), "-o", str(tmp/'check.so')], check=True)
    api = ct.CDLL(str(tmp/'check.so'))
    api.scan.argtypes = [ct.c_void_p, ct.c_int]
    api.finish.argtypes = [ct.c_int]
    return api


def compare(row, gt):
    # Integer IoU on centre xywh x10 vs top-left xywh. 500 = 0.50.
    pred = []
    for x,y,w,h in row:
        pred.append((x-w//2,y-h//2,w,h))
    edges = []
    for i,(x,y,w,h) in enumerate(pred):
        for j,(a,b,c,d) in enumerate(gt):
            a,b,c,d = 10*a,10*b,10*c,10*d
            area = max(0,min(x+w,a+c)-max(a,x))*max(0,min(y+h,b+d)-max(b,y))
            iou = 1000*area//(w*h+c*d-area)
            if iou>=500:
                edges.append((iou,i,j))
    found,used,quality = set(),set(),0
    for iou,i,j in sorted(edges,reverse=True):
        if i not in used and j not in found:
            found.add(j)
            used.add(i)
            quality+=iou
    return len(found),len(pred)-len(found),len(gt)-len(found),quality


def run(path, round_id):
    images, labels, split = dataset()
    rules = fit(images, labels, split)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        api = compile_search(tmp, rules)
        knobs = [ct.c_int.in_dll(api,k) for k in ('N','CUT','RED','WEAK','MINRED','EDGE')]
        raw = (ct.c_int*108).in_dll(api,'box')
        n = ct.c_int.in_dll(api,"n")
        # Size/threshold search; control branch ignores neck texture.
        for count in (0,8,16,24):
            for cut,red,weak,minimum,edge in itertools.product(
                range(count*5//8,count+1) if count else [1], (48,58,72), (8,12,22,58), (7,16,30) if round_id==1 else (16,30,40,44), (11,) if round_id==1 else (11,3)):
                args=(count,cut,red,weak,minimum,edge)
                for var,val in zip(knobs,args):
                    var.value=val
                sums={name:[0,0,0,0] for name in ("validation","train")}
                for f,im in images.items():
                    api.scan(im.ctypes.data,0)
                    api.scan(im.ctypes.data,1)
                    # Detection selection is stateless. Only detection coordinates enter this score.
                    api.finish(0)
                    boxes=[raw[9*i:9*i+4] for i in range(n.value)]
                    score=compare(boxes,labels[f])
                    t=sums[split[f]]
                    for k,x in enumerate(score):
                        t[k]+=x
                # Prioritize correct validation matches, then training errors and localization.
                val,train=sums["validation"],sums["train"]
                key=[-val[1]-val[2],-train[1]-train[2],val[3],train[3],-count,cut,red,weak,minimum]
                records.append(dict(key=key,params=args,**sums))
    best=max((v for v in records if v['params'][0]),key=lambda v:v['key'])
    variants=[max((v for v in records if v['params'][0]==n),key=lambda v:v["key"]) for n in (0,8,16,24)]
    count,cut,red,weak,minimum,edge=best['params']
    path.mkdir(exist_ok=True,parents=True)
    content=header(rules[:count],cut,red,weak,minimum,edge)
    (path/"rules.h").write_text(content)
    summary=dict(seed=SEED,fit_frames=[f for f in split if split[f]=='train'],
                 validation_frames=[f for f in split if split[f]=='validation'],
                 learned_pairs=rules,programs_evaluated=len(records),best=best,ablation=variants,
                 score_fields=['tp','fp','fn','sum_IoU_per_mille'],knobs=['N','CUT','RED','WEAK','MINRED','EDGE'],
                 sha256=sha256(content.encode()).hexdigest())
    (path/'search.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['programs_evaluated'],best)
    for v in variants:print(v['params'],v['train'],v['validation'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'out'/'learned')
    p.add_argument('--round',type=int,choices=[1,2],default=2)
    args=p.parse_args()
    run(args.out,args.round)
