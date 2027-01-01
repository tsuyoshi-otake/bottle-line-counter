#!/usr/bin/env python3
"""Reproducible v2 training on the frozen 29 train and six validation images.

No former-test or fresh held-out source is read by this script. Transformed
views remain views of the same 29 images, never independent new samples.
"""
from __future__ import annotations
import os
os.environ['ORT_DISABLE_TELEMETRY']='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse,hashlib,json,random,time
import cv2,numpy as np,torch
from torch.nn import functional as F
from src.detection.bottlenet_v2 import BottleNetV2,letterbox_bgr,transform_boxes
from src.detection.common import pairwise_iou
from src.detection.decode import decode_bottlenet
from src.inference.pipeline import roi_pixels


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_items(path,split,roi,size):
    source=json.loads(Path(path).read_text());group={}
    for annotation in source['annotations']:
        group.setdefault(annotation['image_id'],[]).append(annotation)
    items=[]
    for im in source['images']:
        if im.get('split')!=split:continue
        image_path=ROOT/im['file_name'];frame=cv2.imread(str(image_path))
        if frame is None:raise FileNotFoundError(image_path)
        h,w=frame.shape[:2];x0,y0,x2,y2=roi_pixels({'roi':roi},w,h)
        crop=frame[y0:y2,x0:x2];canvas,geometry=letterbox_bgr(crop,size)
        boxes=[]
        for a in group.get(im['id'],[]):
            x,y,bw,bh=a['bbox'];b=np.array([x-x0,y-y0,x+bw-x0,y+bh-y0],np.float32)
            b[[0,2]]=b[[0,2]].clip(0,x2-x0);b[[1,3]]=b[[1,3]].clip(0,y2-y0)
            if min(b[2:]-b[:2])>=1:boxes.append(b)
        boxes=transform_boxes(boxes,geometry)
        items.append({'image':canvas[:,:,::-1].copy(),'boxes':boxes,'id':im['id'],
                      'file_name':im['file_name'],'sha256':digest(image_path)})
    if not items:raise ValueError('Empty split')
    return items


def augment(image,boxes,rng,strength):
    image=image.copy();boxes=boxes.copy();h,w=image.shape[:2]
    # Real train-only foreground-free left strips give difficult machine negatives.
    if rng.random()<.15 and len(boxes):
        left=int(boxes[:,0].min())-5
        if left>w*.20:
            image=cv2.resize(image[:,:left],(w,h),interpolation=cv2.INTER_LINEAR)
            boxes=np.empty((0,4),np.float32)
    lo,hi=(-.65,.25) if strength=='strong' else (-.30,.15)
    dx=float(rng.uniform(lo,hi)*w);dy=float(rng.uniform(-.025,.025)*h)
    scale=float(rng.uniform(.85,1.12))
    matrix=np.array([[scale,0,dx+(1-scale)*w/2],[0,scale,dy+(1-scale)*h/2]],np.float32)
    image=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
    if len(boxes):
        boxes[:,[0,2]]=boxes[:,[0,2]]*scale+matrix[0,2]
        boxes[:,[1,3]]=boxes[:,[1,3]]*scale+matrix[1,2]
        boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h)
        boxes=boxes[np.min(boxes[:,2:]-boxes[:,:2],axis=1)>=3]
    x=image.astype(np.float32)/255.
    contrast=float(rng.uniform(.8,1.2));brightness=float(rng.uniform(-.10,.10));gamma=float(rng.uniform(.8,1.2))
    x=np.power(np.clip((x-.5)*contrast+.5+brightness,0,1),gamma)
    if rng.random()<.25:
        length=int(rng.choice([3,5]));x=cv2.filter2D(x,-1,np.ones((1,length),np.float32)/length)
    if rng.random()<.25:x=np.clip(x+rng.normal(0,.012,x.shape),0,1)
    if rng.random()<.15:
        xx=int(rng.integers(0,w));yy=int(rng.integers(0,h));ww=int(rng.integers(2,9));hh=int(rng.integers(8,40))
        x[yy:yy+hh,xx:xx+ww]=x[yy:yy+hh,xx:xx+ww]*.6+.4
    return np.ascontiguousarray(x.transpose(2,0,1),np.float32),boxes


def targets(boxes,size):
    w,h=size;ow,oh=w//8,h//8
    heat=np.zeros((oh,ow),np.float32);reg=np.zeros((4,oh,ow),np.float32);mask=np.zeros((oh,ow),np.float32)
    gy,gx=np.mgrid[:oh,:ow]
    for b in boxes:
        wh=np.maximum((b[2:]-b[:2])/8,1e-3);centre=(b[:2]+b[2:])/16
        ix,iy=np.floor(centre).astype(int)
        if not(0<=ix<ow and 0<=iy<oh):continue
        sigma=float(np.clip(min(wh)/4,.65,1.2))
        heat=np.maximum(heat,np.exp(-((gx-ix)**2+(gy-iy)**2)/(2*sigma*sigma)).astype(np.float32))
        mask[iy,ix]=1;reg[:2,iy,ix]=centre-[ix,iy];reg[2:,iy,ix]=np.log(wh)
    return heat,reg,mask


def loss_fn(raw,heat,reg,mask):
    p=raw[:,0].sigmoid().clamp(1e-5,1-1e-5);pos=heat.eq(1);neg=heat.lt(1);den=mask.sum().clamp(min=1)
    focal=(-(1-p)**2*p.log()*pos-p**2*(1-p).log()*(1-heat)**4*neg).sum()/den
    offset=(F.smooth_l1_loss(raw[:,1:3].sigmoid(),reg[:,:2],reduction='none')*mask[:,None]).sum()/den
    size=(F.smooth_l1_loss(raw[:,3:5],reg[:,2:],reduction='none')*mask[:,None]).sum()/den
    indices=torch.nonzero(mask,as_tuple=True)
    if len(indices[0]):
        pr=raw.permute(0,2,3,1)[indices];tr=reg.permute(0,2,3,1)[indices]
        centres=torch.stack([indices[2],indices[1]],1).float()
        pc=(centres+pr[:,1:3].sigmoid())*8;pw=pr[:,3:5].clamp(-4,7).exp()*8
        tc=(centres+tr[:,:2])*8;tw=tr[:,2:].exp()*8
        pb=torch.cat([pc-pw/2,pc+pw/2],1);tb=torch.cat([tc-tw/2,tc+tw/2],1)
        inter=(torch.minimum(pb[:,2:],tb[:,2:])-torch.maximum(pb[:,:2],tb[:,:2])).clamp(min=0).prod(1)
        union=pw.prod(1)+tw.prod(1)-inter
        outer=(torch.maximum(pb[:,2:],tb[:,2:])-torch.minimum(pb[:,:2],tb[:,:2])).clamp(min=1e-6).prod(1)
        giou=1-inter/(union+1e-6)+(outer-union)/(outer+1e-6)
        box_loss=giou.sum()/den
    else:box_loss=raw.sum()*0
    return focal+.5*offset+.5*size+2*box_loss


@torch.no_grad()
def validate(model,items,size):
    model.eval();outputs=[]
    for item in items:
        x=torch.from_numpy(np.ascontiguousarray(item['image'].transpose(2,0,1)[None],np.float32)/255.)
        raw=model(x)[0].numpy();outputs.append((raw,item['boxes']))
    results=[]
    for threshold in [.05,.10,.15,.20,.25,.30,.35,.40,.50,.60,.70]:
        tp=fp=fn=0;matched_ious=[]
        for raw,gt in outputs:
            pred=decode_bottlenet(raw,threshold,size);used=set();ious=pairwise_iou(pred[:,:4],gt)
            for j in np.argsort(-pred[:,4]):
                available=[k for k in range(len(gt)) if k not in used and ious[j,k]>=.5]
                if available:
                    k=max(available,key=lambda k:ious[j,k]);used.add(k);tp+=1;matched_ious.append(float(ious[j,k]))
                else:fp+=1
            fn+=len(gt)-len(used)
        results.append({'threshold':threshold,'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),
                        'f1':2*tp/max(2*tp+fp+fn,1),'mean_matched_iou':float(np.mean(matched_ious)) if matched_ious else 0.})
    return max(results,key=lambda r:(r['f1'],-r['fp'],r['mean_matched_iou'],r['threshold']))


def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=['standard','overflow'],required=True)
    p.add_argument('--augmentation',choices=['moderate','strong'],required=True);p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--batch-size',type=int,default=6);p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=20270101)
    p.add_argument('--width',type=int,default=512);p.add_argument('--height',type=int,default=192);p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--train-annotations',default='data/annotations/capping_train_reviewed.json')
    p.add_argument('--validation-annotations',default='data/annotations/capping_manual_validation.json')
    p.add_argument('--config',default='configs/capping.json');p.add_argument('--name');a=p.parse_args()
    if a.threads>2:raise ValueError('Shared CPU experiments are capped at two threads')
    if a.width%32 or a.height%32:raise ValueError('Input dimensions must be multiples of 32')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(a.seed);size=(a.width,a.height);config=json.loads((ROOT/a.config).read_text())
    train=load_items(ROOT/a.train_annotations,'train',config['roi'],size)
    validation=load_items(ROOT/a.validation_annotations,'validation',config['roi'],size)
    if set(x['sha256'] for x in train)&set(x['sha256'] for x in validation):raise ValueError('Identical training/validation bytes')
    name=a.name or f'{a.variant}_{a.augmentation}'
    model_path=ROOT/'models/v2'/f'{name}.pt';report_path=ROOT/'reports/v2/small'/f'training_{name}.json'
    if model_path.exists() or report_path.exists():raise FileExistsError('Use a new experiment name, never overwrite a run')
    model_path.parent.mkdir(parents=True,exist_ok=True);report_path.parent.mkdir(parents=True,exist_ok=True)
    provenance={'train_annotations_sha256':digest(ROOT/a.train_annotations),'validation_annotations_sha256':digest(ROOT/a.validation_annotations),
                'training_script_sha256':digest(__file__),'architecture_script_sha256':digest(ROOT/'src/detection/bottlenet_v2.py'),
                'network_script_sha256':digest(ROOT/'src/detection/bottlenet_v2_network.py'),
                'train_images':[{k:x[k] for k in ('id','file_name','sha256')} for x in train],
                'validation_images':[{k:x[k] for k in ('id','file_name','sha256')} for x in validation]}
    model=BottleNetV2(a.variant=='overflow',a.seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs,eta_min=a.lr*.05)
    history=[];best=(-1,-1,-1);start=time.perf_counter()
    for epoch in range(a.epochs):
        model.train();losses=[];order=rng.permutation(len(train))
        for off in range(0,len(order),a.batch_size):
            xs=[];hs=[];rs=[];ms=[]
            for i in order[off:off+a.batch_size]:
                item=train[int(i)];x,boxes=augment(item['image'],item['boxes'],rng,a.augmentation);h,r,m=targets(boxes,size)
                xs.append(x);hs.append(h);rs.append(r);ms.append(m)
            x=torch.from_numpy(np.stack(xs));h=torch.from_numpy(np.stack(hs));r=torch.from_numpy(np.stack(rs));m=torch.from_numpy(np.stack(ms))
            optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(x),h,r,m)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step();losses.append(float(loss.detach()))
        schedule.step();row={'epoch':epoch+1,'loss':float(np.mean(losses)),'elapsed_s':time.perf_counter()-start,'lr':schedule.get_last_lr()[0]}
        if epoch%2==0 or epoch==a.epochs-1:
            metrics=validate(model,validation,size);row['validation']=metrics
            key=(metrics['f1'],-metrics['fp'],metrics['mean_matched_iou'])
            if key>best:
                best=key
                torch.save({'architecture':model.architecture,'state_dict':model.state_dict(),'overflow':a.variant=='overflow','seed':a.seed,
                            'input_width':a.width,'input_height':a.height,'preprocessing':'centered-letterbox-rgb01','roi':config['roi'],
                            'epoch':epoch+1,'threshold':metrics['threshold'],'validation':metrics,'augmentation':a.augmentation,
                            'provenance':provenance,'selection':'validation only: max F1, min FP, max matched IoU; thresholds fixed in advance'},model_path)
        history.append(row)
        if (epoch+1)%10==0 or epoch==0:print(json.dumps(row),flush=True)
    selected=torch.load(model_path,map_location='cpu',weights_only=True)
    report={'name':name,'hyperparameters':vars(a),'elapsed_s':time.perf_counter()-start,'train_unique_frames':len(train),
            'validation_unique_frames':len(validation),'test_read':False,'independent_source_read':False,
            'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'preprocessing':'centered-letterbox-rgb01','selection':'validation F1, FP, matched IoU; test never used for selection',
            'best_epoch':selected['epoch'],'best':selected['validation'],'model_sha256':digest(model_path),'provenance':provenance,'history':history,
            'scope':'Same recording / same four physical bottles; any later former-test score is development regression, not independent generalisation'}
    report_path.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['history','provenance']}),flush=True)

if __name__=='__main__':main()
