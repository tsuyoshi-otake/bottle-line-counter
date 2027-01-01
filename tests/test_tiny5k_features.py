"""Numerical and artifact-boundary checks; no production accuracy claims."""
import numpy as np
import pytest

from src.detection.tiny5k_features import (
    HEADER, Tiny5KFeaturesDetector, color_cells, decode_regression, make_hog,
    rewrite_threshold, save_model, update_model_threshold,
)


def model_file(tmp_path, color=True):
    path = tmp_path / 'features.bin'
    n = 852 if color else 756
    save_model(path, anchors=np.array([[.08, .28]] * 9), classifier=np.zeros(n + 1),
               regressor=np.zeros((4, 35)), color=color)
    return path


@pytest.mark.parametrize('color,expected', [(True, 4156), (False, 3772)])
def test_entire_artifact_budget_and_standalone_loading(tmp_path, color, expected):
    path = model_file(tmp_path, color)
    assert path.stat().st_size == expected <= 5000
    detector = Tiny5KFeaturesDetector(path)
    assert list(tmp_path.iterdir()) == [path]
    assert detector.input_hw == (64, 32)
    assert detector.regressor.shape == (4, 35)


def test_threshold_update_preserves_every_learned_byte(tmp_path):
    path = model_file(tmp_path)
    raw = path.read_bytes()
    updated = rewrite_threshold(raw, .35)
    assert updated[:HEADER.size] == raw[:HEADER.size]
    assert updated[HEADER.size + 4:-4] == raw[HEADER.size + 4:-4]
    copy = tmp_path / 'calibrated.bin'
    update_model_threshold(path, .35, output_path=copy)
    assert path.read_bytes() == raw
    assert np.isclose(Tiny5KFeaturesDetector(copy).threshold, .35)


def test_corruption_and_trailing_bytes_are_rejected(tmp_path):
    path = model_file(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[200] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match='checksum'):
        Tiny5KFeaturesDetector(path)
    with pytest.raises(ValueError, match='checksum'):
        rewrite_threshold(bytes(raw), .3)
    path.write_bytes(bytes(raw) + b'\x00')
    with pytest.raises(ValueError):
        Tiny5KFeaturesDetector(path)


def test_hog_blank_and_horizontal_gradient():
    hog = make_hog()
    empty = hog.compute(np.zeros((64, 32), np.uint8))
    assert empty.shape == (756, 1)
    assert np.isfinite(empty).all() and np.count_nonzero(empty) == 0
    horizontal = np.tile(np.arange(32, dtype=np.uint8) * 6, (64, 1))
    gradient = hog.compute(horizontal).reshape(-1, 9)
    assert np.argmax(gradient.sum(0)) == 0
    assert gradient[:, 0].sum() > 0
    assert np.isfinite(gradient).all()


def test_integral_color_pooling_matches_direct_pixels():
    image = np.random.default_rng(1).integers(0, 256, (80, 56, 3), dtype=np.uint8)
    locations = [[0, 0], [8, 4], [16, 12]]
    pooled = color_cells(image, locations).reshape(-1, 8, 4, 3)
    for k, (x, y) in enumerate(locations):
        for row in range(8):
            for col in range(4):
                direct = image[y + 8 * row:y + 8 * row + 8, x + 8 * col:x + 8 * col + 8].mean((0, 1)) / 255
                np.testing.assert_allclose(pooled[k, row, col], direct, atol=1e-6)


def test_zero_regression_keeps_geometry():
    boxes = np.array([[0., 1., 10., 60.], [-5., -3., 15., 100.]], np.float32)
    np.testing.assert_allclose(decode_regression(boxes, np.zeros((2, 4))), boxes)


def test_runtime_works_with_only_one_bin_and_no_detections(tmp_path):
    path = model_file(tmp_path)
    detector = Tiny5KFeaturesDetector(path, threshold=.9)
    result = detector.predict(np.zeros((64, 128, 3), np.uint8))
    assert result.shape == (0, 5)
    assert len(detector.last_preprocess_shapes) == 9
    assert detector.last_input_shape == [1, 3, 64, 32]
    assert detector.last_frame_shape == [1, 3, 64, 128]
    assert list(tmp_path.iterdir()) == [path]


def test_nonfinite_threshold_and_overbudget_payload_rejected(tmp_path):
    path = model_file(tmp_path)
    for value in [np.nan, np.inf, -1., 1.1]:
        with pytest.raises(ValueError):
            rewrite_threshold(path.read_bytes(), value)
    with pytest.raises(ValueError, match='budget'):
        save_model(tmp_path / 'too_large.bin', anchors=np.array([[.08, .28]] * 9),
                   classifier=np.zeros(853), regressor=np.zeros((4, 500)))
