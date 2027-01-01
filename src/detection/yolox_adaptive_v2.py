"""Aspect-adaptive inference for the same bottle-only YOLOX v2 weights.

The long image edge is bounded by the exported model's declared maximum. The
short edge rounds up to a multiple of 32; letterboxing retains aspect ratio.
Portrait frames therefore receive portrait model tensors, not a narrow strip
inside a landscape tensor. No video-specific tuning or tracking state is used.
"""
from pathlib import Path
import math
import os
os.environ["ORT_DISABLE_TELEMETRY"]="1"
import numpy as np
import onnxruntime as ort
ort.disable_telemetry_events()
from .common import nms
from .yolox_v2 import letterbox_v2


def adaptive_shape(source_width,source_height,max_side):
    if min(source_width,source_height)<2 or max_side<32 or max_side%32:
        raise ValueError('Invalid source dimensions or maximum model side')
    ratio=max_side/max(source_width,source_height)
    width=min(max_side,max(32,math.ceil(source_width*ratio/32)*32))
    height=min(max_side,max(32,math.ceil(source_height*ratio/32)*32))
    return width,height


class YOLOXAdaptiveV2Detector:
    name='YOLOX-S / spatial head v2 / adaptive rectangle'
    def __init__(self,model_path,threshold=.25,threads=2,nms_iou=.45,**_):
        path=Path(model_path)
        if not path.is_file():raise FileNotFoundError(path)
        options=ort.SessionOptions();options.intra_op_num_threads=int(threads);options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
        info=self.session.get_inputs()[0];self.input_name=info.name
        metadata=self.session.get_modelmeta().custom_metadata_map
        if 'bottle_v2_max_side' not in metadata:raise ValueError('Missing exported maximum-side metadata')
        self.max_side=int(metadata['bottle_v2_max_side'])
        adaptive_shape(100,100,self.max_side)
        self.threshold=float(threshold);self.nms_iou=float(nms_iou);self.model_path=path;self._grids={}

    def _grid(self,width,height):
        key=(width,height)
        if key not in self._grids:
            grid=[];strides=[]
            for s in (8,16,32):
                yy,xx=np.mgrid[:height//s,:width//s]
                grid.append(np.stack([xx,yy],-1).reshape(-1,2));strides.append(np.full((xx.size,1),s))
            self._grids[key]=(np.concatenate(grid).astype(np.float32),np.concatenate(strides).astype(np.float32))
        return self._grids[key]

    def predict(self,bgr):
        h,w=bgr.shape[:2];mw,mh=adaptive_shape(w,h,self.max_side)
        blob,(sx,sy)=letterbox_v2(bgr,mw,mh);grid,stride=self._grid(mw,mh)
        self.last_input_shape=list(blob.shape)
        raw=self.session.run(None,{self.input_name:blob})[0][0]
        if raw.shape!=(len(grid),6):raise RuntimeError(f'Unexpected bottle-only output: {raw.shape}')
        score=raw[:,4]*raw[:,5];ids=np.flatnonzero(score>=self.threshold)
        if not len(ids):return np.empty((0,5),np.float32)
        center=(raw[ids,:2]+grid[ids])*stride[ids]
        size=np.exp(np.clip(raw[ids,2:4],-10,10))*stride[ids]
        boxes=np.column_stack([center-size/2,center+size/2])
        boxes[:,[0,2]]/=sx;boxes[:,[1,3]]/=sy
        boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h)
        valid=(boxes[:,2:]-boxes[:,:2]).min(1)>0
        boxes,scores=boxes[valid],score[ids][valid]
        selected=nms(boxes,scores,self.nms_iou)[:100]
        return np.column_stack([boxes[selected],scores[selected]]).astype(np.float32)
