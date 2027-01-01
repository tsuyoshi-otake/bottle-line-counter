"""Counter tests verify geometry/identity logic from observed tracks.

Transparent bottles, real occlusion and detector quality require independent
video/image evaluation. These tests intentionally do not claim visual accuracy.
"""
import math

import pytest
from hypothesis import given, settings, strategies as st

from src.counting import LineCounter
from src.tracking import MotionTracker


def track(x, y=50, tid=1, observed=True, confirmed=True, width=10, height=20):
    return {"id": tid, "bbox": [x-width/2, y-height/2, x+width/2, y+height/2],
            "score": 0.9, "observed": observed, "confirmed": confirmed, "age": 5}


def counter(**overrides):
    config = {"line": [[50, 0], [50, 100]], "direction": -1,
              "hysteresis_px": 3, "max_gap_s": 0.8}
    config.update(overrides)
    return LineCounter(config)


def test_single_crossing_with_interpolated_event_time():
    c = counter()
    assert c.update([track(40)], 0) == []
    assert c.update([track(48)], 0.1) == []
    assert c.update([track(51)], 0.2) == []
    events = c.update([track(55)], 0.3)
    assert len(events) == 1 and c.count == 1
    assert events[0]["timestamp"] == pytest.approx(1/6)
    assert events[0]["confirmed_at"] == 0.3
    assert events[0]["point"] == pytest.approx([50, 50])
    assert c.counted_ids == {1}


def test_multiple_dense_objects_count_individually():
    c = counter()
    for frame in range(30):
        c.update([track(20+i*12+frame*3, tid=i+1) for i in range(3)], frame/25)
    assert c.count == 3
    assert {e["track_id"] for e in c.events} == {1, 2, 3}


def test_hysteresis_boundaries_are_inclusive():
    c = counter()
    c.update([track(47)], 0)
    assert c.update([track(52.999)], 0.1) == []
    assert len(c.update([track(53)], 0.2)) == 1


def test_jitter_stopping_and_restart():
    c = counter()
    points = [40, 47, 49, 51, 49, 50, 51, 50, 50, 50, 52, 54]
    for frame, x in enumerate(points):
        c.update([track(x)], frame/25)
        assert c.count == (1 if frame == len(points)-1 else 0)
    for frame, x in enumerate([48, 45, 50, 56, 45, 58], start=len(points)):
        c.update([track(x)], frame/25)
    assert c.count == 1


def test_starting_on_line_or_downstream_does_not_count():
    for initial in [48, 50, 52, 60]:
        c = counter()
        c.update([track(initial)], 0)
        c.update([track(70)], 0.1)
        assert c.count == 0


def test_reverse_movement_does_not_count_but_later_forward_does():
    c = counter()
    for i, x in enumerate([60, 52, 48, 40]):
        c.update([track(x)], i/25)
    assert c.count == 0
    c.update([track(60)], 0.2)
    assert c.count == 1


def test_negative_direction_configuration():
    c = counter(direction=1)
    c.update([track(60)], 0)
    c.update([track(40)], 0.1)
    assert c.count == 1


@pytest.mark.parametrize("y,expected", [(0, 1), (100, 1), (-0.01, 0), (100.01, 0)])
def test_finite_segment_endpoints(y, expected):
    c = counter()
    c.update([track(40, y)], 0)
    c.update([track(60, y)], 0.1)
    assert c.count == expected


def test_outside_crossing_followed_by_downstream_entry_is_not_counted():
    c = counter()
    c.update([track(40, y=110)], 0)
    c.update([track(60, y=110)], 0.1)
    c.update([track(60, y=90)], 0.2)
    assert c.count == 0


def test_predicted_crossing_cannot_count():
    c = counter()
    c.update([track(40)], 0)
    c.update([track(60, observed=False)], 0.1)
    assert c.count == 0
    c.update([track(62)], 0.2)
    assert c.count == 1


def test_short_disappearance_bridged_long_disappearance_not_inferred():
    c = counter(max_gap_s=0.5)
    c.update([track(40)], 0)
    c.update([], 0.1)
    c.update([track(60)], 0.4)
    assert c.count == 1
    c.reset()
    c.update([track(40)], 0)
    c.update([], 0.1)
    c.update([track(60)], 0.6)
    assert c.count == 0
    assert c.stats["gap_resets"] == 1


def test_id_switch_before_crossing_inherits_approach():
    c = counter()
    c.update([track(40)], 0)
    c.update([track(45)], 0.1)
    events = c.update([track(55, tid=2)], 0.2)
    assert c.count == 1 and events[0]["canonical_id"] == 1
    assert events[0]["track_id"] == 2
    assert events[0]["aliases"] == [1, 2]
    assert c.stats["identity_reconciliations"] == 1


def test_id_switch_after_crossing_suppresses_repeat():
    c = counter(id_switch_radius_px=25)
    c.update([track(40)], 0)
    c.update([track(45)], 0.1)
    c.update([track(55)], 0.2)
    c.update([track(58, tid=2)], 0.3)
    # Reverse and cross again under the replacement ID.
    c.update([track(45, tid=2)], 0.4)
    c.update([track(58, tid=2)], 0.5)
    assert c.count == 1 and c.counted_ids == {1, 2}


def test_simultaneously_observed_ids_cannot_be_merged():
    c = counter(id_switch_radius_px=50)
    c.update([track(40)], 0)
    c.update([track(45)], 0.1)
    c.update([track(55), track(40, tid=2)], 0.2)
    c.update([track(60), track(55, tid=2)], 0.3)
    assert c.count == 2 and c.stats["identity_reconciliations"] == 0


def test_ambiguous_reidentification_is_rejected():
    c = counter(id_switch_uniqueness_px=6)
    c.update([track(35, y=48, tid=1), track(35, y=52, tid=2)], 0)
    c.update([track(40, y=48, tid=1), track(40, y=52, tid=2)], 0.1)
    c.update([track(55, y=50, tid=3)], 0.3)
    assert c.count == 0
    assert c.stats["ambiguous_reconciliations"] == 1


def test_different_sizes_do_not_reconcile():
    c = counter()
    c.update([track(40)], 0)
    c.update([track(45)], 0.1)
    c.update([track(55, tid=2, width=50, height=50)], 0.2)
    assert c.count == 0 and c.stats["identity_reconciliations"] == 0


def test_two_new_tracks_cannot_steal_one_ambiguous_old_identity():
    c = counter(id_switch_uniqueness_px=5)
    c.update([track(35)], 0)
    c.update([track(40)], 0.1)
    c.update([track(55, y=48, tid=2), track(55, y=52, tid=3)], 0.3)
    assert c.count == 0 and c.stats["identity_reconciliations"] == 0
    assert c.stats["ambiguous_reconciliations"] >= 1


def test_reset_and_end_of_video_do_not_flush_unconfirmed_crossing():
    c = counter()
    c.update([track(40)], 0)
    c.update([track(51)], 0.1)
    c.update([], 0.2)
    assert c.count == 0
    c.reset()
    assert c.events == [] and c.count == 0 and c.counted_ids == set()
    c.update([track(40)], 0)
    c.update([track(60)], 0.1)
    assert c.count == 1


def test_no_objects_and_tentative_tracks():
    c = counter()
    assert c.update([], 0) == []
    c.update([track(40, confirmed=False)], 0.1)
    c.update([track(60)], 0.2)
    assert c.count == 0


def test_bottom_center_anchor():
    config = {"line": [[0, 50], [100, 50]], "direction": 1, "hysteresis_px": 2,
              "anchor": "bottom_center"}
    c = LineCounter(config)
    c.update([track(50, y=35)], 0)
    c.update([track(50, y=45)], 0.1)
    assert c.count == 1


def test_oblique_line():
    c = LineCounter({"line": [[0, 0], [100, 100]], "direction": 1, "hysteresis_px": 2})
    c.update([track(50, y=40)], 0)
    c.update([track(50, y=60)], 0.1)
    assert c.count == 1


def test_invalid_configuration_and_time():
    with pytest.raises(ValueError):
        counter(line=[[1, 1], [1, 1]])
    with pytest.raises(ValueError):
        counter(direction=0)
    with pytest.raises(ValueError):
        counter(hysteresis_px=0)
    c = counter()
    c.update([], 1)
    with pytest.raises(ValueError, match="backwards"):
        c.update([], 0)
    with pytest.raises(ValueError):
        c.update([track(30), track(40)], 2)


def test_integration_tracker_gap_does_not_create_prediction_event():
    tracker = MotionTracker({"min_hits": 2})
    c = counter()
    for timestamp, x in [(0, 30), (0.1, 40), (0.2, None), (0.3, 60)]:
        boxes = [] if x is None else [[x-5, 40, x+5, 60, 0.9]]
        tracks = tracker.update(boxes, timestamp)
        c.update(tracks, timestamp)
        if x is None:
            assert c.count == 0
    assert c.count == 1


@given(st.lists(st.floats(min_value=-2.9, max_value=2.9, allow_nan=False, allow_infinity=False), min_size=1, max_size=100))
@settings(max_examples=100, deadline=None)
def test_property_line_band_jitter_never_counts(jitter):
    c = counter()
    c.update([track(40)], 0)
    for i, offset in enumerate(jitter, start=1):
        c.update([track(50+offset)], i/25)
    assert c.count == 0


@given(st.lists(st.floats(min_value=0, max_value=100, allow_nan=False, allow_infinity=False), min_size=1, max_size=80))
@settings(max_examples=100, deadline=None)
def test_property_one_id_never_counts_twice(xs):
    c = counter()
    for i, x in enumerate(xs):
        c.update([track(x)], i/25)
        assert 0 <= c.count <= 1


@given(st.integers(min_value=1, max_value=20), st.integers(min_value=1, max_value=10))
@settings(max_examples=50, deadline=None)
def test_property_monotonic_complete_passages_count_exactly(n, step):
    c = counter(id_switch_radius_px=0)
    for frame, x in enumerate(range(20, 82, step)):
        c.update([track(x, y=3+i*4, tid=i+1) for i in range(n)], frame/25)
    assert c.count == n
    assert [e["count"] for e in c.events] == list(range(1, n+1))


@given(st.floats(min_value=0.25, max_value=10, allow_nan=False, allow_infinity=False))
@settings(max_examples=50, deadline=None)
def test_property_geometry_uniform_scale_invariance(scale):
    c = LineCounter({"line": [[50*scale, 0], [50*scale, 100*scale]],
                     "direction": -1, "hysteresis_px": 3*scale})
    for frame, x in enumerate([40, 48, 51, 56]):
        t = track(x*scale, y=50*scale, width=10*scale, height=20*scale)
        c.update([t], frame/25)
    assert c.count == 1
    assert math.isfinite(c.events[0]["timestamp"])


def test_return_values_are_json_serializable():
    import json
    c = counter()
    c.update([track(40)], 0)
    json.dumps(c.update([track(60)], 0.1))
