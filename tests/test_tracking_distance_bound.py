"""Regression for the hard distance bound discovered during first test review.

These are logic fixtures, not a replacement for a fresh video holdout.
"""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.counting import LineCounter
from src.tracking import MotionTracker


def box(x, y=580, width=150, height=540, score=.9):
    return [x-width/2,y-height/2,x+width/2,y+height/2,score]


@pytest.mark.parametrize('score,offset,accepted',[
    (.9,79.999,True),(.9,80.0,True),(.9,80.001,False),
    (.2,59.999,True),(.2,60.0,True),(.2,60.001,False),
])
def test_tall_box_hard_gate_and_low_confidence_boundaries(score,offset,accepted):
    tracker=MotionTracker({'max_center_distance':80,'min_hits':2})
    tracker.update([box(1000,height=10000)],0)
    tracker.update([box(1000,height=10000)],.04)
    result=tracker.update([box(1000+offset,height=10000,score=score)],.08)
    matched=any(t['id']==1 and t['observed'] for t in result)
    assert matched is accepted


@given(width=st.floats(min_value=1,max_value=200,allow_nan=False,allow_infinity=False),
       height=st.floats(min_value=201,max_value=1_000_000,allow_nan=False,allow_infinity=False),
       bound=st.floats(min_value=1,max_value=200,allow_nan=False,allow_infinity=False),
       extra=st.floats(min_value=.001,max_value=10000,allow_nan=False,allow_infinity=False),
       score=st.sampled_from([.2,.9]),
       axis=st.sampled_from([0,1]))
@settings(max_examples=120,deadline=None)
def test_property_arbitrary_tall_boxes_cannot_exceed_hard_residual_bound(width,height,bound,extra,score,axis):
    tracker=MotionTracker({'max_center_distance':bound,'min_hits':2})
    original=box(1000,y=1000,width=width,height=height)
    tracker.update([original],0)
    tracker.update([original],.04)
    moved=np.array(original,float)
    moved[[axis,axis+2]]+=bound+extra
    moved[4]=score
    result=tracker.update([moved],.08)
    assert not any(t['id']==1 and t['observed'] for t in result)


def test_distance_bound_is_relative_to_motion_prediction_not_last_observation():
    tracker=MotionTracker({'max_center_distance':80,'min_hits':1})
    tracker.update([box(1000)],0)
    tracker.update([box(1070)],.1)
    # At .4s the constant-velocity prediction is x=1280. The displacement
    # from the previous observation is 210px, but the prediction residual is 0.
    result=tracker.update([box(1280)],.4)
    assert any(t['id']==1 and t['observed'] for t in result)


def test_400px_assignment_jump_cannot_invent_a_passage():
    tracker=MotionTracker({'max_center_distance':80,'min_hits':2,'high_threshold':.2,'low_threshold':.1})
    counter=LineCounter({'line':[[652.8,270],[652.8,972]],'direction':1,
                         'hysteresis_px':8.64,'id_switch_radius_px':45})
    for timestamp,positions in [(0,[720]),(.04,[716]),(.08,[316]),(.12,[312])]:
        counter.update(tracker.update([box(x) for x in positions],timestamp),timestamp)
    assert counter.count==0
    # A real upstream identity can subsequently return and cross normally.
    for timestamp,positions in [(.16,[704,308]),(.20,[680,304]),(.24,[660,300]),(.28,[640,296])]:
        counter.update(tracker.update([box(x) for x in positions],timestamp),timestamp)
    assert counter.count==1 and counter.events[0]['track_id']==1
