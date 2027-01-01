"""Synthetic numerical fixtures; no model files or evaluation GT are loaded."""
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip('torch', reason='Reference training implementation needs PyTorch')

from scripts.train import decode as training_decode
from src.detection.decode import decode_bottlenet
from src.detection.overflow import OverflowDetector


def boundary_logits():
    raw = np.full((5, 8, 8), -30, np.float32)
    raw[0, 0, 0] = 5
    raw[1:3, 0, 0] = 0
    raw[3:5, 0, 0] = np.log([4, 4])
    return raw


def test_corner_clipping_is_identical_for_training_and_runtime():
    raw = boundary_logits()
    reference = decode_bottlenet(raw, .5, (64, 64))
    np.testing.assert_allclose(reference[0, :4], [0, 0, 20, 20])
    np.testing.assert_array_equal(training_decode(raw, .5), reference)
    session = SimpleNamespace(run=lambda *_: [raw[None]])
    detector = SimpleNamespace(h=64, w=64, threshold=.5, session=session, input_name="images")
    actual = OverflowDetector.predict(detector, np.zeros((64, 64, 3), np.uint8))
    np.testing.assert_array_equal(actual, reference)
    assert actual.dtype == np.float32


def test_anisotropic_resize_uses_original_image_coordinates():
    result = decode_bottlenet(boundary_logits(), .5, (64, 64), (128, 32))
    np.testing.assert_allclose(result[0, :4], [0, 0, 40, 10])


def test_candidate_cap_keeps_top_200_then_returns_descending_scores():
    raw = np.full((5, 64, 64), -30, np.float32)
    peaks = [(y, x) for y in range(1, 64, 3) for x in range(1, 64, 3)]
    for i, (y, x) in enumerate(peaks):
        raw[0, y, x] = .1 + i / len(peaks) * 4
        raw[1:3, y, x] = 0
        raw[3:5, y, x] = np.log(.5)
    result = decode_bottlenet(raw, .5, (512, 512))
    assert len(result) == 200
    assert np.all(result[:-1, 4] >= result[1:, 4])
    expected = np.sort([1 / (1 + np.exp(-raw[0, y, x])) for y, x in peaks])[-200:][::-1]
    np.testing.assert_allclose(result[:, 4], expected, rtol=1e-6)
    np.testing.assert_array_equal(training_decode(raw, .5), result)


def test_empty_result_has_stable_shape_and_type():
    raw = np.full((5, 8, 8), -30, np.float32)
    result = decode_bottlenet(raw, .5, (64, 64))
    assert result.shape == (0, 5) and result.dtype == np.float32


@pytest.mark.parametrize("threshold", [-.1, 1.1, float("nan")])
def test_invalid_threshold_fails_explicitly(threshold):
    with pytest.raises(ValueError, match="threshold"):
        decode_bottlenet(boundary_logits(), threshold, (64, 64))


def test_invalid_numeric_model_output_fails_explicitly():
    raw = boundary_logits()
    raw[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        decode_bottlenet(raw, .5, (64, 64))
