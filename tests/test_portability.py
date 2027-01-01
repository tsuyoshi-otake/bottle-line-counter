"""Offline checks for the integer reference and the ESP32-P4 budget."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.check_int8 import integer_conv
from scripts.setup_demo import install
from src.detection.tiny5k import _conv

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("size,stride,dilation", [(1, 1, 1), (3, 2, 1), (3, 1, 2)])
def test_integer_sum_with_exact_scales(size, stride, dilation):
    rng = np.random.default_rng(42)
    x = rng.integers(-127, 128, (3, 12, 16)).astype(np.float32) / 128
    weight = rng.integers(-7, 8, (6, 3, size, size)).astype(np.float32) / 16
    weight[:, 0, 0, 0] = 7 / 16
    bias = np.ones(6, np.float32) / 8
    actual = integer_conv(x, weight, 1 / 128, bias, stride, dilation)
    expected = _conv(x, weight, bias, stride, dilation)
    np.testing.assert_array_equal(actual, expected)


def test_budget_is_derived_from_each_output():
    record = json.loads((ROOT / "reports/v3/esp32-p4-budget.json").read_text())
    total = 0
    for layer in record["layers"]:
        out, channels, height, width = layer["weights_oihw"]
        assert out == layer["output_chw"][0]
        assert layer["mac"] == int(np.prod(layer["output_chw"])) * channels * height * width
        total += layer["mac"]
    assert total == record["conv_mac_per_frame"] == 10_477_056
    for rate in record["budgets"]:
        assert rate["hp_cores"] == 2
        assert rate["mac_per_second"] == total * rate["target_fps"]
        cycles = rate["hp_cores"] * rate["mhz_per_core"] * 1e6 / rate["mac_per_second"]
        assert rate["core_cycles_per_mac_if_half_for_conv"] == round(cycles * 0.5, 4)


def test_offline_copy_is_checked_before_install(tmp_path):
    content = b"model parameters"
    row = dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    src = tmp_path / "input.bin"
    dest = tmp_path / "output.bin"
    src.write_bytes(b"X" * len(content))
    with pytest.raises(ValueError):
        install(row, dest, src, False)
    assert not dest.exists()
    src.write_bytes(content)
    install(row, dest, src, False)
    install(row, dest, None, True)
    dest.write_bytes(b"do not overwrite")
    with pytest.raises(ValueError):
        install(row, dest, src, False)
    assert dest.read_bytes() == b"do not overwrite"


def test_illustration_matches_counter_state():
    records = json.loads((ROOT / "docs/images/crossing.json").read_text())
    config = json.loads((ROOT / "configs/v3/capping_primary.json").read_text())
    line = config["line"]
    x = 1920 * line["a"][0]
    band = 1080 * line["hysteresis"]
    offsets = [record["center"][0] - x for record in records]
    assert offsets[0] >= band and -band < offsets[1] < 0 and offsets[2] <= -band
    assert [record["total"] for record in records] == [1, 1, 2]
    assert [record["counted"] for record in records] == [False, False, True]
    assert {record["id"] for record in records} == {12}
