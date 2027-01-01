"""Torch-free CPU inference directly from one <=5,000-byte model file.

Weights are unpacked once. Integer overflow regenerates the power64 variant's
fixed kernels once; per-frame operations use their expanded float32 values.
No claim of int8/int4 arithmetic acceleration is implied by compact storage.
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from .tiny5k_codec import block_specs, power_filters, read_model
from .common import nms


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def _silu(x):
    return x * _sigmoid(x)


def _conv(x, weight, bias=None, stride=1, dilation=1):
    cout, cin, kh, kw = weight.shape
    if kh == kw == 1:
        out = cv2.gemm(np.ascontiguousarray(weight[:, :, 0, 0]), np.ascontiguousarray(x.reshape(cin, -1)), 1., None, 0.)
        out = out.reshape(cout, x.shape[1], x.shape[2])
    else:
        padding = dilation * (kh // 2)
        padded = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
        oh = (x.shape[1] + stride - 1) // stride
        ow = (x.shape[2] + stride - 1) // stride
        patches = np.stack([padded[:, y*dilation:y*dilation+oh*stride:stride,
                                  z*dilation:z*dilation+ow*stride:stride]
                            for y in range(kh) for z in range(kw)], axis=1)
        out = cv2.gemm(np.ascontiguousarray(weight.reshape(cout, -1)),
                       np.ascontiguousarray(patches.reshape(cin * kh * kw, -1)), 1., None, 0.).reshape(cout, oh, ow)
    if bias is not None:
        out = out + bias[:, None, None]
    return out


def _depthwise(x, kernels, stride=1, dilation=1):
    multiplier = len(kernels) // len(x)
    out = []
    for channel in range(len(x)):
        for j in range(multiplier):
            k = kernels[channel * multiplier + j, 0]
            if dilation != 1:
                expanded = np.zeros((1 + (k.shape[0]-1)*dilation, 1 + (k.shape[1]-1)*dilation), np.float32)
                expanded[::dilation, ::dilation] = k
                k = expanded
            y = cv2.filter2D(x[channel], -1, k, borderType=cv2.BORDER_CONSTANT)
            out.append(y[::stride, ::stride])
    return np.asarray(out, np.float32)


def _group_norm(x, weight, bias, groups, epsilon):
    shaped = x.reshape(groups, -1)
    mean = shaped.mean(axis=1, keepdims=True)
    variance = ((shaped - mean) ** 2).mean(axis=1, keepdims=True)
    y = ((shaped - mean) / np.sqrt(variance + epsilon)).reshape(x.shape)
    return y * weight[:, None, None] + bias[:, None, None]


def preprocess(bgr, meta):
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) <= 0:
        raise ValueError('Expected a nonempty HxWx3 BGR image')
    h, w = bgr.shape[:2]
    iw, ih = meta['input_width'], meta['input_height']
    ratio = min(iw / w, ih / h)
    rw, rh = max(1, min(iw, round(w * ratio))), max(1, min(ih, round(h * ratio)))
    left, top = (iw-rw)//2, (ih-rh)//2
    canvas = np.full((ih, iw, 3), meta['padding_value'], np.uint8)
    canvas[top:top+rh, left:left+rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA if rw < w else cv2.INTER_LINEAR)
    x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), np.float32) * meta['input_scale']
    return x, {'source_size': (w, h), 'scale_x': rw/w, 'scale_y': rh/h, 'left': left, 'top': top}


def decode(raw, meta, geometry=None, threshold=None):
    raw = np.asarray(raw, np.float32)
    if raw.ndim != 3 or raw.shape[0] != 5 or not np.isfinite(raw).all():
        raise ValueError('Nonfinite or invalid detector output')
    threshold = meta['threshold'] if threshold is None else float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be finite in [0,1]')
    clip = meta['logit_clip']
    hm = _sigmoid(np.clip(raw[0], -clip, clip))
    window = meta['local_maximum_window']
    maxima = hm >= cv2.dilate(hm, np.ones((window, window), np.uint8)) - 1e-7
    yy, xx = np.where(maxima & (hm >= threshold))
    if not len(xx):
        return np.empty((0, 5), np.float32)
    cap = meta['max_candidates']
    if len(xx) > cap:
        keep = np.argsort(hm[yy, xx])[-cap:]
        yy, xx = yy[keep], xx[keep]
    offsets = _sigmoid(np.clip(raw[1:3, yy, xx], -clip, clip))
    stride = meta['stride']
    cx, cy = (xx + offsets[0])*stride, (yy+offsets[1])*stride
    wh = np.exp(np.clip(raw[3:5, yy, xx], meta['log_size_min'], meta['log_size_max']))*stride
    boxes = np.stack((cx-wh[0]/2, cy-wh[1]/2, cx+wh[0]/2, cy+wh[1]/2), axis=1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, meta['input_width'])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, meta['input_height'])
    scores = hm[yy, xx]
    selected = nms(boxes, scores, meta['nms_iou'], cap)
    result = np.column_stack((boxes[selected], scores[selected])).astype(np.float32)
    if geometry is not None:
        result[:, [0, 2]] = (result[:, [0, 2]]-geometry['left'])/geometry['scale_x']
        result[:, [1, 3]] = (result[:, [1, 3]]-geometry['top'])/geometry['scale_y']
        w, h = geometry['source_size']
        result[:, [0, 2]] = result[:, [0, 2]].clip(0, w)
        result[:, [1, 3]] = result[:, [1, 3]].clip(0, h)
        result = result[np.min(result[:, 2:4]-result[:, :2], axis=1) >= meta['minimum_box_side']]
    return result


class Tiny5kDetector:
    def __init__(self, model_path, threshold=None, threads=2, **kwargs):
        self.model_path = Path(model_path)
        self.metadata, self.tensors = read_model(self.model_path)
        self.threshold = float(self.metadata['threshold'] if threshold is None else threshold)
        if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError('Threshold must be finite in [0,1]')
        self.name = self.metadata['display_name']
        self.w, self.h = self.metadata['input_width'], self.metadata['input_height']
        self.input_hw = (self.h, self.w)
        self.last_input_shape = [1, 3, self.h, self.w]
        self.precision = f"stored int{self.metadata['bits']} weights / FP16 normalization and bias; dequantized FP32 CPU"
        self._blocks = block_specs(self.metadata)
        self._power_kernels = {}
        if self.metadata['variant'] == 'power8':
            for i, _ in enumerate(self._blocks):
                self._power_kernels[i] = power_filters(self.tensors[f'blocks.{i}.seeds'], self.metadata['power_first_exponent'], self.metadata['kernel_norm_epsilon'])
        cv2.setNumThreads(max(1, int(threads)))

    def _block(self, i, x):
        key = f'blocks.{i}'
        _, _, stride, dilation = self._blocks[i]
        if i in self._power_kernels:
            x = _depthwise(x, self._power_kernels[i], stride, dilation)
            x = _conv(x, self.tensors[key+'.project.weight'])
        elif key+'.depthwise.weight' in self.tensors:
            x = _depthwise(x, self.tensors[key+'.depthwise.weight'], stride, dilation)
            x = _conv(x, self.tensors[key+'.project.weight'])
        else:
            x = _conv(x, self.tensors[key+'.conv.weight'], stride=stride, dilation=dilation)
        return _silu(_group_norm(x, self.tensors[key+'.norm.weight'], self.tensors[key+'.norm.bias'], self.metadata['groups'], self.metadata['norm_epsilon']))

    def _linear(self, name, x):
        return _conv(x, self.tensors[name+'.weight'], self.tensors[name+'.bias'])

    def forward(self, chw):
        x = self._block(1, self._block(0, np.asarray(chw, np.float32)))
        x8 = self._block(2, x)
        x16 = self._block(3, x8)
        x32 = self._block(5, self._block(4, x16))
        p16 = self._linear('lateral16', x16) + self._linear('lateral32', x32).repeat(2, 1).repeat(2, 2)
        p16 = self._block(6, p16)
        p8 = self._linear('lateral8', x8) + p16.repeat(2, 1).repeat(2, 2)
        return self._linear('head2', _silu(self._linear('head1', self._block(7, p8))))

    def predict(self, bgr):
        x, geometry = preprocess(bgr, self.metadata)
        return decode(self.forward(x), self.metadata, geometry, self.threshold)
