import numpy as np
import pytest
pytest.importorskip('torch', reason='Reference training implementation needs PyTorch')
from src.detection.overflow_network import power_values,make_filters


def test_all_printable_ascii_powers_match_numpy_wraparound():
    ascii_codes=np.arange(32,127,dtype=np.uint64)
    expected=np.power(ascii_codes[:,None],np.arange(11,21,dtype=np.uint64)).view(np.int64).astype(np.float64)/(2.**63)
    actual=np.stack([power_values(i) for i in range(32,127)])
    np.testing.assert_array_equal(actual,expected.astype(np.float32))


@pytest.mark.parametrize('code',[0,31,127,255,-1])
def test_nonprintable_seeds_rejected(code):
    with pytest.raises(ValueError):power_values(code)


def test_filter_reconstruction_is_exact_and_deterministic():
    seeds=np.array([[65,97,121],[40,60,90]],np.uint8)
    a=make_filters(seeds);b=make_filters(seeds.copy())
    np.testing.assert_array_equal(a,b)
    assert a.shape==(8,1,3,3)
    assert np.isfinite(a).all()
