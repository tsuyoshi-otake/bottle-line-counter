"""A self-contained <=5,000-byte learned HOG/color bottle detector.

The binary stores every learned coefficient, anchor shape and operating setting.
Runtime uses only generic OpenCV HOG/integral-image operations and NumPy. No
sidecar, pretrained network, timestamp, image ID, or conveyor location is read.
This is an appearance adaptation model, not a general bottle recognizer.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

from src.detection.common import nms

MAGIC = b"T5KFH001"
HEADER = struct.Struct("<8s14H")
CONFIG_FIELDS = (
    "threshold", "nms_iou", "score_floor", "padding_value",
    "center_delta_clip", "log_size_clip", "logit_clip", "color_divisor",
    "max_detections", "max_candidates", "minimum_box_size", "score_scale",
    "score_bias", "regression_enabled", "maximum_resized_side", "containment_iou",
    "hog_block_clip", "hog_epsilon",
)


def defaults():
    return {
        "threshold": .50, "nms_iou": .40, "score_floor": .001,
        "padding_value": 114., "center_delta_clip": .40,
        "log_size_clip": .50, "logit_clip": 30., "color_divisor": 255.,
        "max_detections": 100., "max_candidates": 500., "minimum_box_size": 2.,
        "score_scale": 1., "score_bias": 0., "regression_enabled": 1.,
        "maximum_resized_side": 2048., "containment_iou": 1.,
        "hog_block_clip": .2, "hog_epsilon": 1e-6,
    }


def save_model(path, *, anchors, classifier, regressor, config=None, color=True,
               win=(32, 64), cell=8, block_cells=2, bins=9, stride=4):
    """Store FP32 coefficients and settings in one bounded, versioned file."""
    cfg = {**defaults(), **(config or {})}
    anchors = np.asarray(anchors, dtype="<f4").reshape(-1, 2)
    classifier = np.asarray(classifier, dtype="<f4").reshape(-1)
    regressor = np.asarray(regressor, dtype="<f4")
    if regressor.ndim != 2 or regressor.shape[0] != 4:
        raise ValueError("Regressor must have four rows including the bias column")
    cols, rows = win[0] // cell, win[1] // cell
    hog_dim = (cols - block_cells + 1) * (rows - block_cells + 1) * block_cells**2 * bins
    feature_dim = hog_dim + (cols * rows * 3 if color else 0)
    if len(classifier) != feature_dim + 1:
        raise ValueError("Classifier dimension does not match stored HOG geometry")
    header = HEADER.pack(MAGIC, 1, HEADER.size, int(color), *win, cell,
                         block_cells, bins, stride, cols, rows, len(anchors),
                         feature_dim, regressor.shape[1] - 1)
    payload = (header + np.asarray([cfg[key] for key in CONFIG_FIELDS], dtype="<f4").tobytes()
               + anchors.tobytes() + classifier.tobytes() + regressor.tobytes())
    payload += struct.pack('<I', zlib.crc32(payload))
    if len(payload) > 5000:
        raise ValueError(f"Model exceeds 5,000-byte budget: {len(payload)}")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    # The same reader validates all stored dimensions and parameter values.
    Tiny5KFeaturesDetector(path)
    return len(payload)


def rewrite_threshold(blob: bytes, threshold: float) -> bytes:
    """Rewrite only the embedded default threshold and CRC32 in a valid blob."""
    if not np.isfinite(threshold) or not 0 <= float(threshold) <= 1:
        raise ValueError('Threshold must be finite and in [0,1]')
    if not HEADER.size + len(CONFIG_FIELDS) * 4 + 4 <= len(blob) <= 5000:
        raise ValueError('Invalid feature model byte length')
    header = HEADER.unpack_from(blob)
    if header[0] != MAGIC or header[1] != 1 or header[2] != HEADER.size:
        raise ValueError('Unsupported feature model header')
    na, nf, nr = header[-3:]
    expected = HEADER.size + 4 * (len(CONFIG_FIELDS) + 2 * na + nf + 1 + 4 * (nr + 1)) + 4
    if len(blob) != expected or struct.unpack_from('<I', blob, len(blob) - 4)[0] != zlib.crc32(blob[:-4]):
        raise ValueError('Feature model length or checksum mismatch')
    data = bytearray(blob)
    struct.pack_into('<f', data, HEADER.size, float(threshold))
    struct.pack_into('<I', data, len(data) - 4, zlib.crc32(data[:-4]))
    return bytes(data)


def update_model_threshold(model_path, threshold, *, output_path=None, nms_iou=None):
    """Persist a selected default and refresh CRC32; no learned weight changes.

    With output_path omitted, explicitly updates the source model atomically.
    A destination supplied by the caller must not already exist.
    """
    detector = Tiny5KFeaturesDetector(model_path)
    if not np.isfinite(threshold) or not 0 <= float(threshold) <= 1:
        raise ValueError('Threshold must be finite and in [0,1]')
    if nms_iou is not None and (not np.isfinite(nms_iou) or not 0 < float(nms_iou) < 1):
        raise ValueError('NMS IoU must be finite and in (0,1)')
    source = detector.model_path
    data = bytearray(rewrite_threshold(source.read_bytes(), threshold))
    if nms_iou is not None:
        struct.pack_into('<f', data, HEADER.size + 4, float(nms_iou))
    struct.pack_into('<I', data, len(data) - 4, zlib.crc32(data[:-4]))
    destination = source if output_path is None else Path(output_path)
    if output_path is not None and destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    temporary.write_bytes(data)
    Tiny5KFeaturesDetector(temporary)
    temporary.replace(destination)
    return destination


class _HOG:
    """Unsigned soft orientation bins and overlapping L2-Hys blocks.

    Uses imgproc primitives, so minimal OpenCV builds need no objdetect module.
    Descriptor ordering is blocks row-major, cells row-major, orientation bins.
    """
    def __init__(self, win, cell, block_cells, bins, clip=.2, epsilon=1e-6):
        self.win, self.cell, self.block_cells, self.bins = win, cell, block_cells, bins
        self.clip, self.epsilon = clip, epsilon

    def getDescriptorSize(self):
        cols, rows = self.win[0] // self.cell, self.win[1] // self.cell
        return (cols - self.block_cells + 1) * (rows - self.block_cells + 1) * self.block_cells**2 * self.bins

    def compute(self, gray, winStride=(4, 4), padding=(0, 0), locations=None):
        if padding != (0, 0):
            raise ValueError('Pad explicitly before HOG extraction')
        if locations is None:
            yy, xx = np.mgrid[0:gray.shape[0] - self.win[1] + 1:winStride[1],
                              0:gray.shape[1] - self.win[0] + 1:winStride[0]]
            locations = np.column_stack([xx.ravel(), yy.ravel()])
        locations = np.asarray(locations, np.int32).reshape(-1, 2)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
        magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        position = np.remainder(angle, 180.) * (self.bins / 180.)
        lower = np.floor(position).astype(np.int32) % self.bins
        fraction = position - np.floor(position)
        histogram = np.empty((*gray.shape, self.bins), np.float32)
        for k in range(self.bins):
            histogram[:, :, k] = magnitude * ((lower == k) * (1 - fraction) + ((lower + 1) % self.bins == k) * fraction)
        integral = cv2.integral(histogram, sdepth=cv2.CV_64F)
        cols, rows = self.win[0] // self.cell, self.win[1] // self.cell
        sx, sy = winStride
        if self.cell % sx or self.cell % sy or np.any(locations % [sx, sy]):
            raise ValueError('HOG locations must align to a stride dividing the cell size')
        # Every overlapping cell/block is calculated once per frame/scale.
        # The gathered descriptors contain exactly the same blocks as the
        # original per-window implementation; no frame/output caching occurs.
        yy = np.arange(0, gray.shape[0] - self.cell + 1, sy)[:, None]
        xx = np.arange(0, gray.shape[1] - self.cell + 1, sx)[None, :]
        cells = (integral[yy + self.cell, xx + self.cell] - integral[yy, xx + self.cell]
                 - integral[yy + self.cell, xx] + integral[yy, xx]).astype(np.float32)
        dx, dy = self.cell // sx, self.cell // sy
        ny = cells.shape[0] - (self.block_cells - 1) * dy
        nx = cells.shape[1] - (self.block_cells - 1) * dx
        blocks = np.concatenate([cells[r * dy:r * dy + ny, c * dx:c * dx + nx]
                                 for r in range(self.block_cells) for c in range(self.block_cells)], axis=-1)
        blocks /= np.sqrt((blocks * blocks).sum(-1, keepdims=True) + self.epsilon**2)
        np.minimum(blocks, self.clip, out=blocks)
        blocks /= np.sqrt((blocks * blocks).sum(-1, keepdims=True) + self.epsilon**2)
        extent_y = 1 + (rows - self.block_cells) * dy
        extent_x = 1 + (cols - self.block_cells) * dx
        windows = np.lib.stride_tricks.sliding_window_view(blocks, (extent_y, extent_x), axis=(0, 1))
        windows = windows[:, :, :, ::dy, ::dx].transpose(0, 1, 3, 4, 2)
        selected = windows[locations[:, 1] // sy, locations[:, 0] // sx]
        return selected.reshape(-1, 1)


def make_hog(win=(32, 64), cell=8, block_cells=2, bins=9, clip=.2, epsilon=1e-6):
    return _HOG(win, cell, block_cells, bins, clip, epsilon)


def color_cells(image, locations, win=(32, 64), cols=4, rows=8, divisor=255.):
    """Integral-image BGR means; no hand-selected color or spatial threshold."""
    locations = np.asarray(locations, np.int32).reshape(-1, 2)
    integral = cv2.integral(image, sdepth=cv2.CV_64F)
    cw, ch = win[0] // cols, win[1] // rows
    step = int(np.gcd.reduce(np.r_[cw, ch, locations.ravel()]))
    yy = np.arange(0, image.shape[0] - ch + 1, step)[:, None]
    xx = np.arange(0, image.shape[1] - cw + 1, step)[None, :]
    cells = ((integral[yy + ch, xx + cw] - integral[yy, xx + cw]
              - integral[yy + ch, xx] + integral[yy, xx]) / (cw * ch * divisor)).astype(np.float32)
    dx, dy = cw // step, ch // step
    view = np.lib.stride_tricks.sliding_window_view(cells, (1 + (rows - 1) * dy, 1 + (cols - 1) * dx), axis=(0, 1))
    view = view[:, :, :, ::dy, ::dx].transpose(0, 1, 3, 4, 2)
    return view[locations[:, 1] // step, locations[:, 0] // step].reshape(len(locations), -1)


def patch_features(patches, *, color=True, win=(32, 64), cell=8, block_cells=2, bins=9):
    hog = make_hog(win, cell, block_cells, bins)
    values = []
    for patch in patches:
        patch = cv2.resize(patch, win, interpolation=cv2.INTER_LINEAR)
        h = hog.compute(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)).reshape(-1)
        c = color_cells(patch, [[0, 0]], win, win[0] // cell, win[1] // cell)[0]
        values.append(np.concatenate([h, c]) if color else h)
    dim = hog.getDescriptorSize() + (win[0] // cell * (win[1] // cell) * 3 if color else 0)
    return np.asarray(values, np.float32).reshape(-1, dim)


def regression_features(hog_and_color, logits, hog_dim=756, cols=4, rows=8, bins=9):
    """Coarse learned spatial appearance, not source pixel coordinates."""
    full = np.asarray(hog_and_color, np.float32)
    colors = full[:, hog_dim:].reshape(-1, rows, cols, 3)
    coarse = colors.reshape(-1, rows // 2, 2, cols // 2, 2, 3).mean((2, 4)).reshape(len(full), -1)
    orientations = full[:, :hog_dim].reshape(len(full), -1, bins).mean(1)
    return np.concatenate([coarse, orientations, np.asarray(logits, np.float32).reshape(-1, 1)], 1)


def scan_features(image, anchors, *, win=(32, 64), cell=8, block_cells=2, bins=9,
                  stride=4, padding_value=114., max_side=2048., color_divisor=255., trace_shapes=None,
                  hog_clip=.2, hog_epsilon=1e-6):
    """Yield original-pixel windows and appearance features at learned scales."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR image")
    ih, iw = image.shape[:2]
    if min(ih, iw) < 2:
        return
    hog = make_hog(win, cell, block_cells, bins, hog_clip, hog_epsilon)
    hd = hog.getDescriptorSize()
    px, py = win[0] // 2, win[1] // 2
    for anchor_id, (wf, hf) in enumerate(np.asarray(anchors)):
        bw, bh = wf * iw, hf * iw
        rw, rh = max(2, round(iw * win[0] / bw)), max(2, round(ih * win[1] / bh))
        reduction = min(1., max_side / max(rw, rh))
        rw, rh = max(2, round(rw * reduction)), max(2, round(rh * reduction))
        resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(resized, py, py, px, px, cv2.BORDER_CONSTANT,
                                    value=(padding_value,) * 3)
        if trace_shapes is not None:
            trace_shapes.append([1, 3, padded.shape[0], padded.shape[1]])
        yy, xx = np.mgrid[0:padded.shape[0] - win[1] + 1:stride,
                          0:padded.shape[1] - win[0] + 1:stride]
        locations = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.int32)
        if not len(locations):
            continue
        # Passing locations makes descriptor-to-window ordering explicit.
        raw = hog.compute(cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY),
                          winStride=(stride, stride), padding=(0, 0),
                          locations=[tuple(map(int, pair)) for pair in locations])
        h = raw.reshape(len(locations), hd)
        c = color_cells(padded, locations, win, win[0] // cell, win[1] // cell, color_divisor)
        features = np.concatenate([h, c], 1)
        scale = np.asarray([rw / iw, rh / ih], np.float32)
        top = (locations - [px, py]) / scale
        bottom = (locations + np.asarray(win) - [px, py]) / scale
        boxes = np.concatenate([top, bottom], 1).astype(np.float32)
        yield boxes, features, anchor_id


def decode_regression(boxes, deltas, center_clip=.40, size_clip=.50):
    wh = boxes[:, 2:] - boxes[:, :2]
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    center = center + np.clip(deltas[:, :2], -center_clip, center_clip) * wh
    size = wh * np.exp(np.clip(deltas[:, 2:], -size_clip, size_clip))
    return np.concatenate([center - size / 2, center + size / 2], 1)


class Tiny5KFeaturesDetector:
    name = "Tiny5K / learned HOG-color detector"
    precision = 'FP32 learned linear coefficients; OpenCV HOG FP32; integral-image accumulation FP64'

    def __init__(self, model_path, threshold=None, threads=2, **kwargs):
        self.model_path = Path(model_path).resolve()
        raw = self.model_path.read_bytes()
        if len(raw) > 5000 or len(raw) < HEADER.size + len(CONFIG_FIELDS) * 4:
            raise ValueError("Invalid model length or 5,000-byte budget violation")
        magic, version, header_size, color, ww, wh, cell, blocks, bins, stride, cols, rows, na, nf, nr = HEADER.unpack_from(raw)
        if magic != MAGIC or version != 1 or header_size != HEADER.size:
            raise ValueError("Unsupported Tiny5K feature model header")
        if struct.unpack_from('<I', raw, len(raw) - 4)[0] != zlib.crc32(raw[:-4]):
            raise ValueError('Feature model CRC32 checksum mismatch')
        if (ww, wh, cell, blocks, bins, cols, rows) != (32, 64, 8, 2, 9, 4, 8):
            raise ValueError("Unsupported feature geometry")
        if color not in (0, 1) or nf != 756 + 96 * color or nr != 34 or not 1 <= na <= 16 or stride not in (2, 4, 8):
            raise ValueError("Invalid feature model dimensions")
        expected = HEADER.size + 4 * (len(CONFIG_FIELDS) + 2 * na + nf + 1 + 4 * (nr + 1)) + 4
        if len(raw) != expected:
            raise ValueError("Truncated or trailing model payload")
        values = np.frombuffer(raw, dtype="<f4", count=(len(raw) - HEADER.size - 4) // 4, offset=HEADER.size).copy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model parameters")
        nc = len(CONFIG_FIELDS)
        self.config = dict(zip(CONFIG_FIELDS, map(float, values[:nc])))
        self.anchors = values[nc:nc + 2 * na].reshape(na, 2)
        if np.any(self.anchors <= 0) or np.any(self.anchors > 2):
            raise ValueError("Invalid learned anchor shapes")
        offset = nc + 2 * na
        self.classifier = values[offset:offset + nf + 1]
        self.regressor = values[offset + nf + 1:].reshape(4, nr + 1)
        self.color = bool(color)
        self.feature_dim, self.hog_dim, self.regressor_dim = nf, 756, nr
        self.win, self.cell, self.blocks, self.bins, self.stride = (ww, wh), cell, blocks, bins, stride
        self.input_hw = (wh, ww)
        self.input_shape_scope = 'Descriptor window, not a CNN tensor; actual HOG pyramids are in last_preprocess_shapes.'
        self.threshold = self.config['threshold'] if threshold is None else float(threshold)
        if not 0 <= self.threshold <= 1 or not 0 < self.config['nms_iou'] < 1:
            raise ValueError("Invalid operating threshold or NMS")
        self.name = "Tiny5K / learned HOG" + (" + color" if self.color else "")
        self.model_size_bytes = len(raw)
        self.last_input_shape = None
        self.last_preprocess_shapes = []

    def proposals(self, image, floor=None):
        cfg = self.config
        floor = cfg['score_floor'] if floor is None else float(floor)
        output = []
        self.last_preprocess_shapes = []
        for boxes, full, _ in scan_features(image, self.anchors, win=self.win, cell=self.cell,
                                            block_cells=self.blocks, bins=self.bins, stride=self.stride,
                                            padding_value=cfg['padding_value'], max_side=cfg['maximum_resized_side'],
                                            color_divisor=cfg['color_divisor'], trace_shapes=self.last_preprocess_shapes,
                                            hog_clip=cfg['hog_block_clip'], hog_epsilon=cfg['hog_epsilon']):
            features = full if self.color else full[:, :self.hog_dim]
            logits = features @ self.classifier[:-1] + self.classifier[-1]
            scaled = np.clip(logits * cfg['score_scale'] + cfg['score_bias'], -cfg['logit_clip'], cfg['logit_clip'])
            scores = 1 / (1 + np.exp(-scaled))
            chosen = np.flatnonzero(scores >= floor)
            if len(chosen) > int(cfg['max_candidates']):
                chosen = chosen[np.argsort(-scores[chosen], kind='stable')[:int(cfg['max_candidates'])]]
            if not len(chosen):
                continue
            b = boxes[chosen]
            if cfg['regression_enabled']:
                f = regression_features(full[chosen], logits[chosen], self.hog_dim)
                delta = f @ self.regressor[:, :-1].T + self.regressor[:, -1]
                b = decode_regression(b, delta, cfg['center_delta_clip'], cfg['log_size_clip'])
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, image.shape[1])
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, image.shape[0])
            valid = (b[:, 2:] - b[:, :2]).min(1) >= cfg['minimum_box_size']
            output.append(np.column_stack([b[valid], scores[chosen][valid]]))
        self.last_input_shape = [1, 3, self.win[1], self.win[0]]
        self.last_frame_shape = [1, 3, image.shape[0], image.shape[1]]
        return np.concatenate(output).astype(np.float32) if output else np.empty((0, 5), np.float32)

    def predict(self, image):
        candidates = self.proposals(image, floor=self.threshold)
        if not len(candidates):
            return candidates
        keep = nms(candidates[:, :4], candidates[:, 4], self.config['nms_iou'], int(self.config['max_detections']))
        return candidates[keep]
