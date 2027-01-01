"""ONNX Runtime adapter for Apache-2.0 OpenCV Zoo YOLOX-S.

COCO contiguous class 39 is bottle. Coordinates returned in input image pixels.
The official graph expects unnormalised RGB 0..255 and top-left letterboxing.
"""
from pathlib import Path
import os
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
import cv2
import numpy as np
import onnxruntime as ort

# This application is offline. Disable runtime telemetry before creating any session.
ort.disable_telemetry_events()
from .common import nms


class YOLOXDetector:
    name = "YOLOX-S / OpenCV Zoo / COCO"
    def __init__(self, model_path="models/yolox_s.onnx", threshold=0.35, threads=4, nms_iou=0.45, **_):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model missing: {model_path}; run scripts/download_models.py")
        self.model_path=Path(model_path)
        options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.input_name=self.session.get_inputs()[0].name
        self.threshold=float(threshold);self.nms_iou=float(nms_iou)
        self.size=640
        grids=[];strides=[]
        for s in [8,16,32]:
            yy,xx=np.mgrid[:self.size//s,:self.size//s]
            grids.append(np.stack([xx,yy],-1).reshape(-1,2));strides.append(np.full((xx.size,1),s))
        self.grid=np.concatenate(grids).astype(np.float32);self.stride=np.concatenate(strides).astype(np.float32)

    def predict(self, bgr):
        h,w=bgr.shape[:2];r=min(self.size/w,self.size/h)
        resized=cv2.resize(bgr,(int(w*r),int(h*r)),interpolation=cv2.INTER_LINEAR)
        canvas=np.full((self.size,self.size,3),114,dtype=np.uint8)
        canvas[:resized.shape[0],:resized.shape[1]]=resized[:,:,::-1]
        x=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)
        raw=self.session.run(None,{self.input_name:x})[0][0]
        scores=raw[:,4]*raw[:,5+39]
        keep=np.flatnonzero(scores>=self.threshold)
        if not len(keep):return np.empty((0,5),dtype=np.float32)
        center=(raw[keep,:2]+self.grid[keep])*self.stride[keep]
        size=np.exp(np.clip(raw[keep,2:4],-10,10))*self.stride[keep]
        boxes=np.concatenate([center-size/2,center+size/2],axis=1)/r
        boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h)
        chosen=nms(boxes,scores[keep],self.nms_iou)
        return np.column_stack([boxes[chosen],scores[keep][chosen]]).astype(np.float32)
