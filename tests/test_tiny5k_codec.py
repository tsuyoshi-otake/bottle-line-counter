"""Binary budget, quantizer, geometry, and actual Torch-free runtime contracts."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from src.detection.tiny5k_codec import (HEADER, byte_budget, decode_model, default_metadata, encode_model,
                                      power_values, quantize_array, rewrite_threshold, tensor_specs)


def fixture_tensors(meta, seed=41):
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shape, kind in tensor_specs(meta):
        if kind == 'u8':
            arrays[name] = rng.integers(33, 127, shape, dtype=np.uint8)
        elif name.endswith('norm.weight'):
            arrays[name] = np.ones(shape, np.float32)
        else:
            arrays[name] = rng.normal(0, .1, shape).astype(np.float32)
    return arrays


@pytest.mark.parametrize('variant,expected_bytes', [('dw8', 4408), ('power8', 4540), ('dense4', 4422)])
def test_exact_file_budget_and_all_settings_embedded(variant, expected_bytes):
    meta = default_metadata(variant)
    blob = encode_model(meta, fixture_tensors(meta))
    decoded, tensors = decode_model(blob)
    assert len(blob) == byte_budget(meta)['total_bytes'] == expected_bytes
    assert len(blob) <= 5000
    assert set(tensors) == {s[0] for s in tensor_specs(meta)}
    assert decoded['training_seed'] == meta['training_seed']
    assert decoded['input_width'] == meta['input_width']
    assert decoded['threshold'] == pytest.approx(meta['threshold'])
    assert decoded['nms_iou'] == pytest.approx(meta['nms_iou'])
    assert decoded['recommended_roi'] == pytest.approx(meta['recommended_roi'])


@settings(max_examples=40)
@given(st.sampled_from([4, 8]), st.integers(1, 15), st.integers(1, 31), st.integers(0, 65535))
def test_quantization_half_step_error_bound(bits, outputs, inputs, seed):
    x = np.random.default_rng(seed).normal(size=(outputs, inputs, 1, 1)).astype(np.float32)
    q, scale = quantize_array(x, bits)
    reconstructed = q.astype(np.float32)*scale[:, None, None, None]
    assert np.all(np.abs(reconstructed-x) <= scale[:, None, None, None]*.5001+1e-7)
    assert q.min() >= -((1 << (bits-1))-1)
    assert q.max() <= (1 << (bits-1))-1


@pytest.mark.parametrize('variant', ['dw8', 'power8', 'dense4'])
def test_corrupt_truncated_or_extended_model_rejected(variant):
    meta = default_metadata(variant)
    blob = encode_model(meta, fixture_tensors(meta))
    corrupted = bytearray(blob)
    corrupted[-11] ^= 1
    for bad in (blob[:-1], blob+b'\0', bytes(corrupted), b'not a model', b'0'*5001):
        with pytest.raises(ValueError):
            decode_model(bad)


def test_power64_matches_explicit_signed_integer_wraparound():
    for seed in (33, 65, 117, 126):
        expected = []
        for exponent in range(11, 20):
            low = seed**exponent % (1 << 64)
            expected.append((low-(1 << 64) if low >= (1 << 63) else low)/(1 << 63))
        np.testing.assert_array_equal(power_values(seed), np.asarray(expected, np.float32))


def test_threshold_update_keeps_all_weights_and_other_configuration_bytes():
    import struct
    meta = default_metadata('power8')
    blob = encode_model(meta, fixture_tensors(meta))
    updated = rewrite_threshold(blob, .7)
    offset = struct.calcsize('<8s4B8B2H8BH')
    assert updated[:offset] == blob[:offset]
    assert updated[offset+4:HEADER.size-4] == blob[offset+4:HEADER.size-4]
    assert updated[HEADER.size:] == blob[HEADER.size:]
    assert len(updated) == len(blob)
    assert decode_model(updated)[0]['threshold'] == pytest.approx(.7)
    for bad in (-.1, 1.1, float('nan')):
        with pytest.raises(ValueError):
            rewrite_threshold(blob, bad)


@pytest.mark.parametrize('variant', ['dw8', 'power8', 'dense4'])
def test_native_quantized_and_binary_runtime_agree(tmp_path, variant):
    torch = pytest.importorskip('torch')
    from src.detection.tiny5k_network import Tiny5kNetwork
    from src.detection.tiny5k import Tiny5kDetector
    torch.set_num_threads(2)
    torch.manual_seed(33)
    meta = default_metadata(variant)
    meta.update(input_width=64, input_height=64)
    model = Tiny5kNetwork(metadata=meta).eval()
    model.set_quantized(True)
    path = tmp_path/'standalone.bin'
    path.write_bytes(encode_model(meta, {k: v.detach().numpy() for k, v in model.state_dict().items()}))
    detector = Tiny5kDetector(path)
    x = np.random.default_rng(13).random((1, 3, 64, 64), dtype=np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x))[0].numpy()
    np.testing.assert_allclose(detector.forward(x[0]), expected, atol=2e-5, rtol=2e-5)


def test_runtime_import_and_prediction_without_torch_or_external_models(tmp_path):
    meta = default_metadata('dw8')
    meta.update(input_width=64, input_height=64)
    path = tmp_path/'standalone.bin'
    path.write_bytes(encode_model(meta, fixture_tensors(meta)))
    code = """
import sys
sys.modules['torch'] = None
sys.modules['onnxruntime'] = None
import numpy as np
from src.detection.tiny5k import Tiny5kDetector
d = Tiny5kDetector(sys.argv[1])
y = d.predict(np.zeros((56, 120, 3), np.uint8))
assert y.ndim == 2 and y.shape[1] == 5
assert sys.modules['torch'] is None
print('standalone numpy/opencv inference passed')
"""
    result = subprocess.run([sys.executable, '-c', code, str(path)], capture_output=True, text=True, check=True)
    assert 'passed' in result.stdout
