"""One BottleNet decoder for validation and offline inference.

Coordinates are decoded at the model's stride, scaled to the requested image,
clipped to that image, then suppressed. Candidate capping and score order match
the original production decoder. The model output contains logits, not boxes.
"""
from __future__ import annotations

import cv2
import numpy as np

from .common import nms


def decode_bottlenet(raw, threshold, input_size, output_size=None):
    """Return float32 Nx5 ``[x1,y1,x2,y2,score]`` pixel boxes.

    ``input_size`` and optional ``output_size`` are ``(width, height)``.
    With no output size, validation uses the model input's pixel coordinates.
    The same resize and clipping order is used for both callers.
    """
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[0] != 5:
        raise ValueError("BottleNet output must have shape (5, H, W)")
    iw, ih = map(int, input_size)
    ow, oh = map(int, output_size or input_size)
    if min(iw, ih, ow, oh) <= 0:
        raise ValueError("Image sizes must be positive")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Detection threshold must be finite and inside [0, 1]")
    if not np.isfinite(raw).all():
        raise ValueError("BottleNet output must be finite")

    hm = 1 / (1 + np.exp(-np.clip(raw[0], -30, 30)))
    maxima = hm >= cv2.dilate(hm, np.ones((3, 3), np.uint8)) - 1e-7
    yy, xx = np.where(maxima & (hm >= threshold))
    if not len(xx):
        return np.empty((0, 5), np.float32)
    if len(xx) > 200:
        keep = np.argsort(hm[yy, xx])[-200:]
        yy, xx = yy[keep], xx[keep]
    offset = 1 / (1 + np.exp(-np.clip(raw[1:3, yy, xx], -30, 30)))
    cx, cy = (xx + offset[0]) * 8, (yy + offset[1]) * 8
    wh = np.exp(np.clip(raw[3:5, yy, xx], -3, 7)) * 8
    boxes = np.stack([cx - wh[0] / 2, cy - wh[1] / 2,
                      cx + wh[0] / 2, cy + wh[1] / 2], 1)
    boxes[:, [0, 2]] *= ow / iw
    boxes[:, [1, 3]] *= oh / ih
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, ow)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, oh)
    scores = hm[yy, xx]
    selected = nms(boxes, scores, .4)
    return np.column_stack([boxes[selected], scores[selected]]).astype(np.float32)
