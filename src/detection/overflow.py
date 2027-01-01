"""Offline ONNX inference and center/size decoding for BottleNet."""
import os
os.environ["ORT_DISABLE_TELEMETRY"]="1"
from pathlib import Path
import json
import cv2
import numpy as np
import onnxruntime as ort
ort.disable_telemetry_events()
from .decode import decode_bottlenet


class OverflowDetector:
    name="OverflowBottleNet / power64 spatial filters"
    def __init__(self,model_path='models/overflow_bottle.onnx',threshold=.35,threads=4,**_):
        p=Path(model_path)
        if not p.is_file():raise FileNotFoundError(f'Model missing: {p}; run scripts/train.py then scripts/export_onnx.py')
        opt=ort.SessionOptions();opt.intra_op_num_threads=threads;opt.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(p),opt,providers=['CPUExecutionProvider'])
        info=self.session.get_inputs()[0];self.input_name=info.name
        self.h,self.w=info.shape[2:4];self.threshold=float(threshold)
        self.model_path=p

    def predict(self,bgr):
        oh,ow=bgr.shape[:2]
        x=cv2.resize(bgr,(self.w,self.h),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(np.float32)/255.
        raw=self.session.run(None,{self.input_name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0]
        return decode_bottlenet(raw,self.threshold,(self.w,self.h),(ow,oh))
