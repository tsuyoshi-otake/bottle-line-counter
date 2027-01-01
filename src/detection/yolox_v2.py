"""Bottle-only rectangular YOLOX adapter; offline CPU ONNX inference.

The pretrained backbone and adapted head derive from OpenCV Zoo YOLOX-S
(Apache-2.0). Full frames are letterboxed without changing their aspect ratio.
All coordinates are returned in source-frame pixels. This adapter does not crop
or choose a counting ROI; the caller applies the configured ROI centre filter.
"""
from pathlib import Path
import os
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
import cv2
import numpy as np
import onnxruntime as ort
ort.disable_telemetry_events()
from .common import nms


def letterbox_v2(bgr, width, height):
    """Top-left RGB 0..255 letterbox and its exact x/y coordinate scales."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")
    source_h, source_w = bgr.shape[:2]
    if min(source_h, source_w, width, height) < 2:
        raise ValueError("Image and model dimensions must be at least two")
    ratio = min(width / source_w, height / source_h)
    new_w = min(width, max(1, round(source_w * ratio)))
    new_h = min(height, max(1, round(source_h * ratio)))
    image = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = image[:, :, ::-1]
    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    return blob, (new_w / source_w, new_h / source_h)


class YOLOXV2Detector:
    name = "YOLOX-S / adapted spatial head v2 / bottle-only"

    def __init__(self, model_path, threshold=.25, threads=2, nms_iou=.45, **_):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        info = self.session.get_inputs()[0]
        self.input_name = info.name
        self.height, self.width = [int(v) for v in info.shape[2:4]]
        if self.width % 32 or self.height % 32:
            raise ValueError("YOLOX model spatial dimensions must be multiples of 32")
        self.threshold = float(threshold)
        self.nms_iou = float(nms_iou)
        self.model_path = path
        grids, strides = [], []
        for stride in (8, 16, 32):
            yy, xx = np.mgrid[:self.height // stride, :self.width // stride]
            grids.append(np.stack([xx, yy], -1).reshape(-1, 2))
            strides.append(np.full((xx.size, 1), stride))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.stride = np.concatenate(strides).astype(np.float32)

    def predict(self, bgr):
        source_h, source_w = bgr.shape[:2]
        blob, (sx, sy) = letterbox_v2(bgr, self.width, self.height)
        raw = self.session.run(None, {self.input_name: blob})[0][0]
        if raw.shape != (len(self.grid), 6):
            raise RuntimeError(f"Expected bottle-only YOLOX output, got {raw.shape}")
        score = raw[:, 4] * raw[:, 5]
        ids = np.flatnonzero(score >= self.threshold)
        if not len(ids):
            return np.empty((0, 5), dtype=np.float32)
        center = (raw[ids, :2] + self.grid[ids]) * self.stride[ids]
        size = np.exp(np.clip(raw[ids, 2:4], -10, 10)) * self.stride[ids]
        boxes = np.column_stack([center - size / 2, center + size / 2])
        boxes[:, [0, 2]] /= sx
        boxes[:, [1, 3]] /= sy
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, source_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, source_h)
        valid = (boxes[:, 2:] - boxes[:, :2]).min(axis=1) > 0
        boxes, scores = boxes[valid], score[ids][valid]
        selected = nms(boxes, scores, self.nms_iou)[:100]
        return np.column_stack([boxes[selected], scores[selected]]).astype(np.float32)
