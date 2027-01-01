"""Small numerical utilities shared by offline detectors."""
import numpy as np


def nms(boxes, scores, iou_threshold=0.45, limit=200):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    selected = []
    area = np.maximum(0, boxes[:, 2]-boxes[:, 0])*np.maximum(0, boxes[:, 3]-boxes[:, 1])
    while order.size and len(selected) < limit:
        i = int(order[0]); selected.append(i); others = order[1:]
        tl = np.maximum(boxes[i, :2], boxes[others, :2])
        br = np.minimum(boxes[i, 2:], boxes[others, 2:])
        inter = np.maximum(0, br-tl).prod(axis=1)
        overlap = inter/np.maximum(area[i]+area[others]-inter, 1e-9)
        order = others[overlap <= iou_threshold]
    return np.array(selected, dtype=np.int64)


def pairwise_iou(a, b):
    a=np.asarray(a, dtype=float).reshape(-1,4);b=np.asarray(b,dtype=float).reshape(-1,4)
    tl=np.maximum(a[:,None,:2],b[None,:,:2]);br=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(br-tl,0).prod(-1)
    areas=np.maximum(a[:,2:]-a[:,:2],0).prod(-1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(-1)[None,:]
    return inter/np.maximum(areas-inter,1e-12)
