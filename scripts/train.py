#!/usr/bin/env python3
"""Train the small overflow or ordinary CNN on reviewed training frames only.

The validation split chooses an epoch and a threshold. Test files are never read.
Source frames and augmented views are reported separately; augmentations do not
increase the claimed number of independent training images.
"""
import os
os.environ['ORT_DISABLE_TELEMETRY']='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse,json,time,random,hashlib
import cv2,numpy as np,torch
from torch.nn import functional as F
from src.detection.overflow_network import BottleNet
from src.detection.common import pairwise_iou
from src.detection.decode import decode_bottlenet
from src.inference.pipeline import roi_pixels


def read_data(path,split,roi,size):
    obj=json.loads(Path(path).read_text());group={}
    for a in obj['annotations']:group.setdefault(a['image_id'],[]).append(a)
    items=[]
    for im in obj['images']:
        if im.get('split')!=split:continue
        frame=cv2.imread(str(ROOT/im['file_name']))
        if frame is None:raise FileNotFoundError(im['file_name'])
        h,w=frame.shape[:2];x0,y0,x2,y2=roi_pixels({'roi':roi},w,h);cw=x2-x0;ch=y2-y0
        crop=frame[y0:y0+ch,x0:x0+cw]
        image=cv2.resize(crop,size,interpolation=cv2.INTER_AREA)[:,:,::-1]
        boxes=[]
        for a in group.get(im['id'],[]):
            x,y,bw,bh=a['bbox'];xyxy=np.array([x-x0,y-y0,x+bw-x0,y+bh-y0],np.float32)
            xyxy[[0,2]]*=size[0]/cw;xyxy[[1,3]]*=size[1]/ch
            xyxy[[0,2]]=xyxy[[0,2]].clip(0,size[0]);xyxy[[1,3]]=xyxy[[1,3]].clip(0,size[1])
            if (xyxy[2:]-xyxy[:2]).min()>=2:boxes.append(xyxy)
        items.append((image,np.array(boxes,np.float32).reshape(-1,4),im['id']))
    if not items:raise ValueError(f'No {split} samples in {path}')
    return items


def augment(image,boxes,rng):
    image=image.copy();boxes=boxes.copy();h,w=image.shape[:2]
    # Negative belt/background crops come from the train image, not test frames.
    if rng.random()<.18 and len(boxes):
        left=int(boxes[:,0].min())-8
        if left>=w*.25:
            image=cv2.resize(image[:,:left],(w,h));boxes=np.empty((0,4),np.float32)
    dx=float(rng.uniform(-.12,.12)*w);dy=float(rng.uniform(-.025,.025)*h)
    scale=float(rng.uniform(.95,1.05))
    matrix=np.array([[scale,0,dx+(1-scale)*w/2],[0,scale,dy+(1-scale)*h/2]],np.float32)
    image=cv2.warpAffine(image,matrix,(w,h),borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
    if len(boxes):
        boxes[:,[0,2]]=boxes[:,[0,2]]*scale+matrix[0,2];boxes[:,[1,3]]=boxes[:,[1,3]]*scale+matrix[1,2]
        boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h)
        boxes=boxes[(boxes[:,2:]-boxes[:,:2]).min(1)>=3]
    x=image.astype(np.float32)/255.
    contrast=rng.uniform(.85,1.15);bright=rng.uniform(-.08,.08);gamma=rng.uniform(.85,1.15)
    x=np.power(np.clip((x-.5)*contrast+.5+bright,0,1),gamma)
    if rng.random()<.22:
        length=int(rng.choice([3,5]));kernel=np.ones((1,length),np.float32)/length;x=cv2.filter2D(x,-1,kernel)
    if rng.random()<.25:x=np.clip(x+rng.normal(0,.012,x.shape),0,1)
    if rng.random()<.12:
        # Small low-opacity highlight, keeping the object otherwise visible.
        xx=int(rng.integers(0,w));yy=int(rng.integers(0,h));ww=int(rng.integers(3,12));hh=int(rng.integers(8,35))
        x[yy:yy+hh,xx:xx+ww]=x[yy:yy+hh,xx:xx+ww]*.55+.45
    return np.ascontiguousarray(x.transpose(2,0,1),np.float32),boxes


def targets(boxes,size):
    w,h=size;ow,oh=w//8,h//8;heat=np.zeros((oh,ow),np.float32);reg=np.zeros((4,oh,ow),np.float32);mask=np.zeros((oh,ow),np.float32)
    gy,gx=np.mgrid[:oh,:ow]
    for b in boxes:
        wh=np.maximum((b[2:]-b[:2])/8,1e-3);center=(b[:2]+b[2:])/16
        ix,iy=np.floor(center).astype(int)
        if not(0<=ix<ow and 0<=iy<oh):continue
        sigma=float(np.clip(min(wh)/4,.65,1.2))
        gaussian=np.exp(-((gx-ix)**2+(gy-iy)**2)/(2*sigma*sigma)).astype(np.float32)
        heat=np.maximum(heat,gaussian);mask[iy,ix]=1
        reg[:2,iy,ix]=center-[ix,iy];reg[2:,iy,ix]=np.log(wh)
    return heat,reg,mask


def loss_fn(raw,heat,reg,mask):
    p=raw[:,0].sigmoid().clamp(1e-5,1-1e-5);pos=heat.eq(1);neg=heat.lt(1);den=mask.sum().clamp(min=1)
    focal=(-(1-p)**2*p.log()*pos-p**2*(1-p).log()*(1-heat)**4*neg).sum()/den
    offset=(F.smooth_l1_loss(raw[:,1:3].sigmoid(),reg[:,:2],reduction='none')*mask[:,None]).sum()/den
    size=(F.smooth_l1_loss(raw[:,3:5],reg[:,2:],reduction='none')*mask[:,None]).sum()/den
    return focal+offset+size, (float(focal.detach()),float(offset.detach()),float(size.detach()))


def decode(raw,threshold):
    return decode_bottlenet(raw,threshold,(raw.shape[2]*8,raw.shape[1]*8))


def validation(model,items):
    model.eval();raws=[]
    with torch.no_grad():
        for im,boxes,iid in items:
            x=torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1)[None],np.float32)/255.)
            raws.append((model(x)[0].numpy(),boxes))
    results=[]
    for threshold in [.10,.15,.20,.25,.30,.35,.40,.50,.60]:
        tp=fp=fn=0
        for raw,gt in raws:
            ds=decode(raw,threshold);used=set();ious=pairwise_iou(ds[:,:4],gt)
            for j in np.argsort(-ds[:,4]):
                candidates=[k for k in range(len(gt)) if k not in used and ious[j,k]>=.5]
                if candidates:k=max(candidates,key=lambda k:ious[j,k]);used.add(k);tp+=1
                else:fp+=1
            fn+=len(gt)-len(used)
        f1=2*tp/max(2*tp+fp+fn,1)
        results.append({'threshold':threshold,'tp':tp,'fp':fp,'fn':fn,'f1':f1})
    return max(results,key=lambda a:(a['f1'],-a['fp'],a['threshold']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--annotations',default='data/annotations/capping_train_reviewed.json')
    ap.add_argument('--validation',default='data/annotations/capping_manual_validation.json');ap.add_argument('--config',default='configs/capping.json')
    ap.add_argument('--variant',choices=['overflow','standard'],default='overflow');ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--batch-size',type=int,default=6);ap.add_argument('--seed',type=int,default=20270101);ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--lr',type=float,default=.002);ap.add_argument('--width',type=int,default=512);ap.add_argument('--height',type=int,default=192);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed);rng=np.random.default_rng(args.seed)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads((ROOT/args.config).read_text());size=(args.width,args.height)
    train=read_data(ROOT/args.annotations,'train',cfg['roi'],size);val=read_data(ROOT/args.validation,'validation',cfg['roi'],size)
    provenance={'training_annotation_sha256':hashlib.sha256((ROOT/args.annotations).read_bytes()).hexdigest(),'validation_annotation_sha256':hashlib.sha256((ROOT/args.validation).read_bytes()).hexdigest(),'training_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'decoder_sha256':hashlib.sha256((ROOT/'src/detection/decode.py').read_bytes()).hexdigest(),'image_sha256':{}}
    for filename,split in [(args.annotations,'train'),(args.validation,'validation')]:
        for item in json.loads((ROOT/filename).read_text())['images']:
            if item.get('split')==split:provenance['image_sha256'][item['file_name']]=hashlib.sha256((ROOT/item['file_name']).read_bytes()).hexdigest()
    model=BottleNet(args.variant=='overflow',args.seed)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=args.lr*.08)
    history=[];best=(-1,-1);start=time.perf_counter();path=ROOT/'models'/f'{args.variant}_bottle.pt'
    for epoch in range(args.epochs):
        model.train();losses=[]
        order=rng.permutation(len(train))
        for idx in range(0,len(order),args.batch_size):
            xs=[];hs=[];rs=[];ms=[]
            for j in order[idx:idx+args.batch_size]:
                im,boxes,iid=train[int(j)];x,boxes=augment(im,boxes,rng);h,r,m=targets(boxes,size)
                xs.append(x);hs.append(h);rs.append(r);ms.append(m)
            x=torch.from_numpy(np.stack(xs));h=torch.from_numpy(np.stack(hs));r=torch.from_numpy(np.stack(rs));m=torch.from_numpy(np.stack(ms))
            opt.zero_grad(set_to_none=True);raw=model(x);loss,parts=loss_fn(raw,h,r,m)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step();losses.append(float(loss.detach()))
        scheduler.step();row={'epoch':epoch+1,'loss':float(np.mean(losses)),'lr':float(scheduler.get_last_lr()[0]),'elapsed_s':time.perf_counter()-start}
        if epoch%2==0 or epoch==args.epochs-1:
            metrics=validation(model,val);row['validation']=metrics
            key=(metrics['f1'],-metrics['fp'])
            if key>best:
                best=key
                torch.save({'state_dict':model.state_dict(),'overflow':args.variant=='overflow','seed':args.seed,'input_width':size[0],'input_height':size[1],'roi':cfg['roi'],'epoch':epoch+1,'threshold':metrics['threshold'],'validation':metrics,'provenance':provenance},path)
        history.append(row)
        if (epoch+1)%5==0 or epoch==0:print(json.dumps(row),flush=True)
    result={'variant':args.variant,'initialization':'scratch; no pretrained tiny-vision weights','hyperparameters':vars(args),'train_unique_frames':len(train),'validation_unique_frames':len(val),'train_ids':[i[2] for i in train],'validation_ids':[i[2] for i in val],'test_read':False,'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),'elapsed_s':time.perf_counter()-start,'best':torch.load(path,weights_only=True)['validation'],'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'history':history}
    result['provenance']=provenance
    (ROOT/'reports'/f'training_{args.variant}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)


if __name__=='__main__':main()
