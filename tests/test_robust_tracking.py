"""Motion robustness tests; these fixtures do not establish real-video accuracy."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.tracking.robust import RobustMotionTracker


def box(x, y=580, score=.9, width=150, height=540):
    return [x-width/2, y-height/2, x+width/2, y+height/2, score]


def tracker(**kwargs):
    return RobustMotionTracker({"high_threshold": .5, "low_threshold": .1,
        "max_center_distance": 80, "min_hits": 2, **kwargs})


def test_low_confidence_jitter_does_not_reverse_velocity_or_steal_next_bottle():
    tr = tracker()
    for i in range(6):
        result = tr.update([box(740 - 4*i)], i*.04)
    assert result[0]["velocity"] == pytest.approx([-100, 0])
    result = tr.update([box(760, score=.2)], .24)
    assert result[0]["observed"]
    assert result[0]["velocity"] == pytest.approx([-100, 0])
    result = tr.update([box(1108)], .76)
    assert not next(t for t in result if t["id"] == 1)["observed"]
    assert next(t for t in result if t["id"] == 2)["observed"]


def test_one_high_confidence_outlier_cannot_set_motion_extrapolation():
    tr = tracker()
    for i in range(9):
        result = tr.update([box(900 - 4*i)], i*.04)
    result = tr.update([box(900 - 4*9 + 40)], .36)
    assert result[0]["velocity"] == pytest.approx([-100, 0])


def test_partial_box_size_change_does_not_redefine_motion():
    tr = tracker()
    for i in range(6):
        tr.update([box(740 - 4*i)], i*.04)
    result = tr.update([box(760, height=280)], .24)
    assert result[0]["observed"]
    assert result[0]["velocity"] == pytest.approx([-100, 0])


@given(speed=st.floats(min_value=-450, max_value=450, allow_nan=False,
                      allow_infinity=False),
       step=st.floats(min_value=.02, max_value=.08, allow_nan=False,
                     allow_infinity=False))
@settings(max_examples=80, deadline=None)
def test_property_both_directions_and_stationary_track_keep_identity(speed, step):
    tr = tracker()
    for i in range(15):
        result = tr.update([box(1000 + speed * i * step)], i*step)
        assert [t["id"] for t in result if t["observed"]] == [1]
    assert result[0]["velocity"] == pytest.approx([speed, 0], abs=1e-7)


def test_stop_restart_and_sustained_reverse_are_supported():
    tr = tracker()
    x = 1000.
    for i in range(60):
        velocity = -120 if i < 15 else 0 if i < 30 else 120
        x += velocity * .04
        result = tr.update([box(x)], i*.04)
        assert [t["id"] for t in result if t["observed"]] == [1]
        if i == 29:
            assert result[0]["velocity"] == pytest.approx([0, 0])
    assert result[0]["velocity"] == pytest.approx([120, 0])


def test_observed_false_predictions_and_reset_remain_explicit():
    tr = tracker()
    for i in range(8):
        tr.update([box(1000 - 4*i)], i*.04)
    result = tr.update([], .32)
    assert len(result) == 1 and result[0]["observed"] is False
    tr.reset()
    assert not tr._histories and not tr._reliable_sizes
    assert tr.update([box(1000)], 0)[0]["id"] == 1


def test_histories_remain_bounded_and_expired_tracks_are_removed():
    tr = tracker(max_lost_s=.1)
    for i in range(100):
        tr.update([box(1000)], float(i))
        assert len(tr._histories) == 1
    tr.update([], 100.)
    assert not tr._histories and not tr._reliable_sizes


def test_velocity_expires_when_only_low_confidence_stop_observations_remain():
    tr = tracker()
    for i in range(5):
        result = tr.update([box(1000 + 10*i)], i*.05)
    assert result[0]['velocity'] == pytest.approx([200,0])
    for i in range(5,21):
        result = tr.update([box(1040,score=.2)], i*.05)
    assert result[0]['velocity'] == pytest.approx([0,0])
    assert not tr._tracks[0].velocity_ready
    # The expired 200px/s estimate must not project ID1 120px forward.
    result = tr.update([box(1160)],1.6)
    assert not next(t for t in result if t['id']==1)['observed']
    assert next(t for t in result if t['id']==2)['observed']


@pytest.mark.parametrize("config", [{"velocity_window_s": 0},
    {"velocity_min_span_s": .8}, {"velocity_size_ratio": .9},
    {"velocity_history_size": 2}, {"max_speed_px_s": 0},
    {"max_speed_px_s": float("inf")}])
def test_invalid_configuration_rejected(config):
    with pytest.raises(ValueError):
        tracker(**config)
