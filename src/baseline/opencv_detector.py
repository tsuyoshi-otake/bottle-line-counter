"""Conventional foreground components baseline. It is not bottle-specific AI.

The foreground area fraction is a heuristic score, not a calibrated probability.
No prerecorded detections or scene lookup tables are used.
"""
import cv2
import numpy as np


class OpenCVDetector:
    name = "OpenCV MOG2 + connected components"
    def __init__(self, threshold=0.35, input_size=640, min_area=90, max_area_fraction=.20, **_):
        self.threshold=threshold;self.input_size=int(input_size)
        self.min_area=min_area;self.max_area_fraction=max_area_fraction
        self.sub=cv2.createBackgroundSubtractorMOG2(history=250,varThreshold=24,detectShadows=False)
        self.frames=0

    def predict(self, bgr):
        h,w=bgr.shape[:2];scale=min(1.,self.input_size/w)
        small=cv2.resize(bgr,(max(1,int(w*scale)),max(1,int(h*scale))))
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        gray=cv2.GaussianBlur(gray,(5,5),0)
        mask=self.sub.apply(gray,learningRate=-1)
        self.frames+=1
        if self.frames<=3:return np.empty((0,5),np.float32)
        _,mask=cv2.threshold(mask,200,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,3),np.uint8))
        count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
        detections=[]
        for x,y,bw,bh,area in stats[1:]:
            if area<self.min_area or area>mask.size*self.max_area_fraction:continue
            if bh<15 or bw<4 or bw/bh>1.25:continue
            score=float(min(1.,area/max(1,bw*bh)))
            if score<self.threshold:continue
            detections.append([x/scale,y/scale,(x+bw)/scale,(y+bh)/scale,score])
        return np.asarray(detections,np.float32).reshape(-1,5)
