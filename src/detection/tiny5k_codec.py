"""Self-contained, bounded binary format for original <=5,000-byte detectors.

The file contains all model-specific tensors and inference settings. Generic
convolution, normalization, power64 and box-decoding algorithms are code, not
hidden learned parameters. No external sidecar or pretrained network is read.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"BTL5K001"
MAX_BYTES = 5000
# magic, version/variant/bits/groups, eight channels, width/height,
# stride/bank/exponent/pad/localmax/color/resize/reserved, max candidates,
# nine scalar settings + recommended ROI, payload bytes/training seed/checksum.
HEADER = struct.Struct("<8s4B8B2H8BH13f3I")
VARIANTS = {"dw8": 0, "power8": 1, "dense4": 2}
CHANNELS = {
    "dw8": [8, 8, 12, 16, 16, 16, 12, 12],
    "power8": [6, 8, 12, 12, 12, 12, 12, 12],
    "dense4": [6, 8, 10, 10, 12, 12, 10, 10],
}


def default_metadata(variant, seed=20270101):
    if variant not in VARIANTS:
        raise ValueError("Unknown architecture")
    return {
        "format_version": 1, "variant": variant,
        "bits": 4 if variant == "dense4" else 8,
        "groups": 2, "channels": CHANNELS[variant][:],
        "input_width": 512, "input_height": 192, "stride": 8,
        "power_generated_filters": 2 if variant == "power8" else 0,
        "power_first_exponent": 11, "padding_value": 114,
        "local_maximum_window": 3, "color_order": 1,
        "resize_policy": 1, "max_candidates": 200,
        "threshold": .25, "nms_iou": .4, "norm_epsilon": 1e-5,
        "kernel_norm_epsilon": 1e-6, "input_scale": 1 / 255,
        "logit_clip": 30., "log_size_min": -3., "log_size_max": 7.,
        "minimum_box_side": 1., "recommended_roi": [0., .22, .96, .58],
        "training_seed": int(seed),
    }


def block_specs(meta):
    a, b, c, d, e, f, p, _ = meta["channels"]
    return [(3, a, 2, 1), (a, b, 2, 1), (b, c, 2, 1),
            (c, d, 2, 1), (d, e, 2, 1), (e, f, 1, 2),
            (p, p, 1, 1), (p, p, 1, 1)]


def tensor_specs(meta):
    specs = []
    variant = meta["variant"]
    for i, (cin, cout, _, _) in enumerate(block_specs(meta)):
        key = f"blocks.{i}"
        if variant == "power8":
            bank = meta["power_generated_filters"]
            specs += [(key + ".seeds", (cin, bank), "u8"),
                      (key + ".project.weight", (cout, cin * (bank + 1), 1, 1), "q")]
        elif variant == "dw8" and i:
            specs += [(key + ".depthwise.weight", (cin, 1, 3, 3), "q"),
                      (key + ".project.weight", (cout, cin, 1, 1), "q")]
        else:
            specs += [(key + ".conv.weight", (cout, cin, 3, 3), "q")]
        specs += [(key + ".norm.weight", (cout,), "f16"),
                  (key + ".norm.bias", (cout,), "f16")]
    _, _, c, d, _, f, p, h = meta["channels"]
    for key, cin, cout in [("lateral8", c, p), ("lateral16", d, p),
                           ("lateral32", f, p), ("head1", p, h), ("head2", h, 5)]:
        specs += [(key + ".weight", (cout, cin, 1, 1), "q"),
                  (key + ".bias", (cout,), "f16")]
    return specs


def power_values(code, exponent=11):
    code = int(code)
    if not 33 <= code <= 126:
        raise ValueError("power64 seed must be printable ASCII 33..126")
    vals = []
    for n in range(int(exponent), int(exponent) + 9):
        low = pow(code, n, 1 << 64)
        signed = low - (1 << 64) if low >= (1 << 63) else low
        vals.append(signed / (1 << 63))
    return np.asarray(vals, np.float32)


def power_filters(seeds, exponent=11, epsilon=1e-6):
    rows = np.asarray(seeds, np.uint8)
    if rows.ndim != 2:
        raise ValueError("Seeds must be a channel by bank array")
    kernels = []
    for row in rows:
        identity = np.zeros((3, 3), np.float32)
        identity[1, 1] = 1
        kernels.append(identity)
        for seed in row:
            k = power_values(seed, exponent).reshape(3, 3)
            k = k - k.mean()
            k /= max(float(np.sqrt((k * k).sum())), float(epsilon))
            kernels.append(k)
    return np.asarray(kernels, np.float32)[:, None]


def quantize_array(value, bits):
    value = np.asarray(value, np.float32)
    if value.ndim < 2 or not np.isfinite(value).all():
        raise ValueError("Quantized weights must be finite with output axis zero")
    qmax = (1 << (int(bits) - 1)) - 1
    axes = tuple(range(1, value.ndim))
    scale = np.maximum(np.max(np.abs(value), axis=axes) / qmax, 1e-8).astype(np.float32)
    shaped = scale.reshape((-1,) + (1,) * (value.ndim - 1))
    quantized = np.clip(np.rint(value / shaped), -qmax, qmax).astype(np.int8)
    return quantized, scale


def quantized_roundtrip(value, bits):
    q, s = quantize_array(value, bits)
    return q.astype(np.float32) * s.reshape((-1,) + (1,) * (q.ndim - 1))


def _validate_meta(meta):
    if meta.get("format_version") != 1 or meta.get("variant") not in VARIANTS:
        raise ValueError("Unsupported binary version or architecture")
    if meta["bits"] not in (4, 8):
        raise ValueError("Only symmetric int4/int8 weights are supported")
    channels = meta["channels"]
    if len(channels) != 8 or any(int(c) < 2 or int(c) > 32 for c in channels):
        raise ValueError("Invalid channels")
    if meta["groups"] != 2 or any(c % meta["groups"] for c in channels):
        raise ValueError("Invalid normalization groups")
    if any(meta[k] < 32 or meta[k] > 1024 or meta[k] % 32 for k in ("input_width", "input_height")):
        raise ValueError("Input dimensions must be bounded multiples of 32")
    if meta["stride"] != 8 or meta["local_maximum_window"] not in (1, 3, 5):
        raise ValueError("Unsupported decoder geometry")
    expected = 2 if meta["variant"] == "power8" else 0
    if meta["power_generated_filters"] != expected or meta["power_first_exponent"] != 11:
        raise ValueError("Unsupported power64 bank")
    if meta["color_order"] != 1 or meta["resize_policy"] != 1:
        raise ValueError("Only centered letterbox RGB is supported")
    if not (1 <= meta["max_candidates"] <= 200):
        raise ValueError("Candidate bound out of range")
    scalar_names = ["threshold", "nms_iou", "norm_epsilon", "kernel_norm_epsilon",
                    "input_scale", "logit_clip", "log_size_min", "log_size_max", "minimum_box_side"]
    if not np.isfinite([meta[k] for k in scalar_names] + list(meta["recommended_roi"])).all():
        raise ValueError("Nonfinite inference setting")
    if not all(0 <= meta[k] <= 1 for k in ("threshold", "nms_iou")):
        raise ValueError("Thresholds must be probabilities")
    if not all(meta[k] > 0 for k in ("norm_epsilon", "kernel_norm_epsilon", "input_scale", "logit_clip", "minimum_box_side")):
        raise ValueError("Positive numerical constants required")
    if meta["log_size_min"] >= meta["log_size_max"]:
        raise ValueError("Invalid size range")


def byte_budget(meta):
    _validate_meta(meta)
    rows = []
    for name, shape, kind in tensor_specs(meta):
        count = int(np.prod(shape))
        size = count if kind == "u8" else count * 2 if kind == "f16" else shape[0] * 4 + (count * meta["bits"] + 7) // 8
        rows.append({"name": name, "shape": list(shape), "encoding": kind, "bytes": size})
    return {"header_bytes": HEADER.size, "payload_bytes": sum(r["bytes"] for r in rows),
            "total_bytes": HEADER.size + sum(r["bytes"] for r in rows), "tensors": rows}


def _header(meta, payload_size, checksum):
    scalars = [meta[k] for k in ("threshold", "nms_iou", "norm_epsilon", "kernel_norm_epsilon",
               "input_scale", "logit_clip", "log_size_min", "log_size_max", "minimum_box_side")]
    return HEADER.pack(MAGIC, 1, VARIANTS[meta["variant"]], meta["bits"], meta["groups"],
        *meta["channels"], meta["input_width"], meta["input_height"],
        meta["stride"], meta["power_generated_filters"], meta["power_first_exponent"], meta["padding_value"],
        meta["local_maximum_window"], meta["color_order"], meta["resize_policy"], 0, meta["max_candidates"],
        *scalars, *meta["recommended_roi"], payload_size, meta["training_seed"], checksum)


def encode_model(meta, tensors):
    _validate_meta(meta)
    payload = bytearray()
    for name, shape, kind in tensor_specs(meta):
        a = np.asarray(tensors[name])
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid tensor {name}: {a.shape}, expected {shape}")
        if kind == "u8":
            if np.any((a < 33) | (a > 126)) or np.any(a != np.floor(a)):
                raise ValueError("Invalid power64 seeds")
            payload.extend(a.astype(np.uint8).tobytes())
        elif kind == "f16":
            encoded = a.astype("<f2")
            if not np.isfinite(encoded).all():
                raise ValueError("Half precision parameter overflow")
            payload.extend(encoded.tobytes())
        else:
            q, scales = quantize_array(a, meta["bits"])
            payload.extend(scales.astype("<f4").tobytes())
            if meta["bits"] == 8:
                payload.extend(q.tobytes())
            else:
                flat = (q.reshape(-1).astype(np.int16) & 15).astype(np.uint8)
                if flat.size % 2:
                    flat = np.append(flat, np.uint8(0))
                payload.extend((flat[::2] | (flat[1::2] << 4)).tobytes())
    if HEADER.size + len(payload) > MAX_BYTES:
        raise ValueError(f"Model exceeds {MAX_BYTES} bytes")
    h0 = _header(meta, len(payload), 0)
    crc = zlib.crc32(h0 + payload) & 0xffffffff
    return _header(meta, len(payload), crc) + payload


def decode_model(blob):
    blob = bytes(blob)
    if not HEADER.size <= len(blob) <= MAX_BYTES:
        raise ValueError("Invalid bounded model size")
    v = HEADER.unpack_from(blob)
    if v[0] != MAGIC or v[1] != 1 or v[2] not in VARIANTS.values():
        raise ValueError("Invalid tiny5k signature or version")
    variant = next(k for k, value in VARIANTS.items() if value == v[2])
    meta = default_metadata(variant)
    meta.update(bits=v[3], groups=v[4], channels=list(v[5:13]), input_width=v[13], input_height=v[14])
    names = ["stride", "power_generated_filters", "power_first_exponent", "padding_value",
             "local_maximum_window", "color_order", "resize_policy"]
    meta.update(zip(names, v[15:22]))
    if v[22] != 0:
        raise ValueError("Reserved format byte must be zero")
    meta["max_candidates"] = v[23]
    names = ["threshold", "nms_iou", "norm_epsilon", "kernel_norm_epsilon", "input_scale", "logit_clip",
             "log_size_min", "log_size_max", "minimum_box_side"]
    meta.update(zip(names, v[24:33]))
    meta["recommended_roi"] = list(v[33:37])
    payload_size, meta["training_seed"], crc = v[37:40]
    _validate_meta(meta)
    if payload_size != len(blob) - HEADER.size or byte_budget(meta)["total_bytes"] != len(blob):
        raise ValueError("Tensor byte count does not match header")
    if zlib.crc32(blob[:HEADER.size - 4] + b"\0\0\0\0" + blob[HEADER.size:]) & 0xffffffff != crc:
        raise ValueError("Model checksum mismatch")
    tensors = {}
    offset = HEADER.size
    for name, shape, kind in tensor_specs(meta):
        count = int(np.prod(shape))
        if kind == "u8":
            a = np.frombuffer(blob, np.uint8, count, offset).reshape(shape).copy()
            offset += count
            if np.any((a < 33) | (a > 126)):
                raise ValueError("Invalid stored power64 seed")
        elif kind == "f16":
            a = np.frombuffer(blob, "<f2", count, offset).astype(np.float32).reshape(shape)
            offset += 2 * count
        else:
            scales = np.frombuffer(blob, "<f4", shape[0], offset).copy()
            offset += 4 * shape[0]
            if not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError("Invalid quantization scale")
            if meta["bits"] == 8:
                q = np.frombuffer(blob, np.int8, count, offset).copy()
                offset += count
            else:
                packed = np.frombuffer(blob, np.uint8, (count + 1) // 2, offset)
                offset += (count + 1) // 2
                q = np.empty(packed.size * 2, np.int8)
                q[::2] = packed & 15
                q[1::2] = packed >> 4
                if count % 2 and q[-1] != 0:
                    raise ValueError("Nonzero nibble padding")
                q = q[:count]
                q[q >= 8] -= 16
            if np.any(q == -(1 << (meta["bits"] - 1))):
                raise ValueError("Out of symmetric quantizer range")
            a = q.astype(np.float32).reshape(shape) * scales.reshape((-1,) + (1,) * (len(shape) - 1))
        if not np.isfinite(a).all():
            raise ValueError("Stored parameter is not finite")
        tensors[name] = a
    if offset != len(blob):
        raise ValueError("Trailing model bytes")
    meta["model_bytes"] = len(blob)
    meta["display_name"] = {"dw8": "Tiny5K depthwise int8", "power8": "Tiny5K power64 int8", "dense4": "Tiny5K dense int4"}[variant]
    return meta, tensors


def read_model(path):
    return decode_model(Path(path).read_bytes())


def rewrite_threshold(blob, threshold):
    """Return a new valid binary changing only threshold and header checksum.

    This never requantizes weights. Callers should preserve the frozen original
    and write a new calibrated deployment file with its own selection record.
    """
    meta, _ = decode_model(blob)
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be finite in [0,1]')
    meta['threshold'] = threshold
    payload = bytes(blob)[HEADER.size:]
    checksum = zlib.crc32(_header(meta, len(payload), 0) + payload) & 0xffffffff
    return _header(meta, len(payload), checksum) + payload
