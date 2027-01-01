"""Association tests use explicit boxes, not fabricated image-accuracy metrics."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.tracking import MotionTracker


def detection(x, y=40, score=0.9, width=12, height=36):
    return [x-width/2, y-height/2, x+width/2, y+height/2, score]


def observed(tracks):
    return [track for track in tracks if track["observed"]]


def test_single_track_confirmation_and_velocity():
    tracker = MotionTracker({"min_hits": 2})
    assert not tracker.update([detection(10)], 0)[0]["confirmed"]
    result = tracker.update([detection(14)], 0.1)[0]
    assert result["id"] == 1 and result["confirmed"] and result["observed"]
    assert result["velocity"] == pytest.approx([40, 0])


def test_multiple_dense_tracks_ignore_input_order():
    tracker = MotionTracker({"min_hits": 1, "max_center_distance": 25})
    tracker.update([detection(10), detection(26), detection(42)], 0)
    tracker.update([detection(14), detection(30), detection(46)], 0.1)
    result = observed(tracker.update([detection(50), detection(18), detection(34)], 0.2))
    by_id = {t["id"]: (t["bbox"][0]+t["bbox"][2])/2 for t in result}
    assert by_id == pytest.approx({1: 18, 2: 34, 3: 50})


def test_temporary_miss_prediction_and_recovery():
    tracker = MotionTracker({"min_hits": 2, "max_lost_s": 0.8})
    tracker.update([detection(10)], 0)
    tracker.update([detection(20)], 0.1)
    missed = tracker.update([], 0.2)
    assert len(missed) == 1 and missed[0]["observed"] is False
    assert missed[0]["bbox"][0] == pytest.approx(24)
    recovered = observed(tracker.update([detection(40)], 0.3))
    assert len(recovered) == 1 and recovered[0]["id"] == 1


def test_low_confidence_recovers_but_cannot_start_track():
    tracker = MotionTracker({"min_hits": 2})
    assert tracker.update([detection(10, score=0.2)], 0) == []
    tracker.update([detection(10)], 0.1)
    tracker.update([detection(14)], 0.2)
    result = observed(tracker.update([detection(18, score=0.2), detection(90, score=0.2)], 0.3))
    assert len(result) == 1 and result[0]["id"] == 1
    assert result[0]["score"] == 0.2


def test_tentative_track_is_not_recovered_with_low_confidence():
    tracker = MotionTracker({"min_hits": 2})
    tracker.update([detection(10)], 0)
    result = tracker.update([detection(11, score=0.2)], 0.1)
    assert len(result) == 1 and not result[0]["observed"]


def test_expired_track_gets_new_identity():
    tracker = MotionTracker({"min_hits": 1, "max_lost_s": 0.2})
    tracker.update([detection(10)], 0)
    assert tracker.update([], 0.3) == []
    result = tracker.update([detection(10)], 0.4)
    assert result[0]["id"] == 2


def test_size_gate_does_not_merge_different_objects():
    tracker = MotionTracker({"min_hits": 1, "max_size_ratio": 2})
    tracker.update([detection(10)], 0)
    result = observed(tracker.update([detection(10, width=100)], 0.1))
    assert result[0]["id"] == 2


def test_stop_restart_and_acceleration():
    tracker = MotionTracker({"min_hits": 1})
    for i, x in enumerate([10, 13, 16, 16, 16, 16, 19, 25, 34, 46]):
        result = observed(tracker.update([detection(x)], i/25))
        assert len(result) == 1 and result[0]["id"] == 1


def test_backward_timestamp_requires_explicit_reset():
    tracker = MotionTracker()
    tracker.update([], 1)
    with pytest.raises(ValueError, match="backwards"):
        tracker.update([], 0.5)
    tracker.reset()
    assert tracker.update([], 0) == []


def test_invalid_inputs():
    tracker = MotionTracker()
    with pytest.raises(ValueError):
        tracker.update([[1, 2, 3]], 0)
    with pytest.raises(ValueError):
        tracker.update([[1, 2, 3, 4, float("nan")]], 0)
    with pytest.raises(ValueError):
        tracker.update([], float("inf"))
    assert tracker.update([[2, 2, 1, 3, 0.9]], 0) == []
    assert tracker.update([[1, 1, 2, 2, 1.2]], 0) == []


@given(st.integers(min_value=1, max_value=8), st.integers(min_value=1, max_value=5))
@settings(max_examples=40, deadline=None)
def test_property_parallel_tracks_keep_ids(count, speed):
    tracker = MotionTracker({"min_hits": 1, "max_center_distance": 20})
    original_ids = None
    for frame in range(15):
        boxes = [detection(10 + i*25 + frame*speed) for i in range(count)]
        if frame % 2:
            boxes.reverse()
        tracks = observed(tracker.update(boxes, frame / 25))
        ordered_ids = [t["id"] for t in sorted(tracks, key=lambda t: t["bbox"][0])]
        if original_ids is None:
            original_ids = ordered_ids
        assert ordered_ids == original_ids
        assert len(set(t["id"] for t in tracks)) == len(tracks)


def test_return_values_are_json_serializable():
    import json
    tracker = MotionTracker()
    json.dumps(tracker.update(np.array([detection(10)]), 0))
