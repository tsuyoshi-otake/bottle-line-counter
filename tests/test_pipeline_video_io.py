"""Small video-IO and attribution fixtures, without models or real encoding."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import src.inference.pipeline as pipeline


def test_credit_footer_uses_supplied_values_and_fits_frame():
    config = {'source_credit': 'Work With Sounds / La Fonderie — CC BY 3.0',
              'source_url': 'https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm',
              'license_url': 'https://creativecommons.org/licenses/by/3.0/'}
    lines,scale,margin,_=pipeline._credit_footer_layout(1920,config['source_credit'],config['source_url'],config['license_url'])
    joined=' '.join(lines)
    assert 'Work With Sounds / La Fonderie' in joined
    assert config['source_url'] in joined and config['license_url'] in joined
    assert all(cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0][0]<=1920-2*margin for text in lines)
    frame=np.zeros((1080,1920,3),np.uint8)
    pipeline._draw_source_footer(frame,config)
    assert np.any(frame[-150:]) and not np.any(frame[:500])


def test_no_footer_or_invented_attribution_when_metadata_absent():
    frame=np.zeros((240,320,3),np.uint8)
    pipeline._draw_source_footer(frame,{})
    assert not np.any(frame)


class Capture:
    def __init__(self,actual=3,expected=3,seek_ok=True,wrong_seek=False):
        self.actual=actual;self.expected=expected;self.seek_ok=seek_ok;self.wrong_seek=wrong_seek
        self.index=0;self.reads=0;self.released=False

    def isOpened(self):return True
    def get(self,key):
        return {cv2.CAP_PROP_FPS:10,cv2.CAP_PROP_FRAME_WIDTH:16,cv2.CAP_PROP_FRAME_HEIGHT:16,
                cv2.CAP_PROP_FRAME_COUNT:self.expected,cv2.CAP_PROP_POS_FRAMES:self.index}.get(key,0)
    def set(self,key,value):
        if self.seek_ok and not self.wrong_seek:self.index=int(value)
        return self.seek_ok
    def read(self):
        self.reads+=1
        if self.index>=self.actual:return False,None
        self.index+=1
        return True,np.zeros((16,16,3),np.uint8)
    def release(self):self.released=True


def run_fixture(tmp_path,monkeypatch,cap,**config):
    source=tmp_path/'source.fixture';source.write_bytes(b'fixture')
    monkeypatch.setattr(pipeline.cv2,'VideoCapture',lambda _:cap)
    monkeypatch.setattr(pipeline,'create_detector',lambda *_:SimpleNamespace(name='fixture',predict=lambda _:np.empty((0,5),np.float32)))
    return pipeline.VideoProcessor(dict(config,write_video=False)).process_video(source,tmp_path/'result')


@pytest.mark.parametrize('seek_ok,wrong_seek,message',[(False,False,'seek failed'),(True,True,'seek landed')])
def test_failed_or_inexact_seek_is_rejected(tmp_path,monkeypatch,seek_ok,wrong_seek,message):
    cap=Capture(seek_ok=seek_ok,wrong_seek=wrong_seek)
    with pytest.raises(RuntimeError,match=message):
        run_fixture(tmp_path,monkeypatch,cap,start_s=.1)
    assert cap.released and cap.reads==0


def test_premature_decode_failure_does_not_publish_partial_result(tmp_path,monkeypatch):
    cap=Capture(actual=1,expected=3)
    with pytest.raises(RuntimeError,match='Decoding stopped at frame 1'):
        run_fixture(tmp_path,monkeypatch,cap)
    assert cap.released and not (tmp_path/'result/results.json').exists()


def test_normal_517_frame_interval_is_successful(tmp_path,monkeypatch):
    cap=Capture(actual=517,expected=517)
    result=run_fixture(tmp_path,monkeypatch,cap)
    assert result['metadata']['processed_frames']==517 and cap.reads==517
    assert result['metadata']['completion']=='interval_end_reached' and cap.released


def test_requested_interval_with_valid_seek_is_successful(tmp_path,monkeypatch):
    cap=Capture(actual=517,expected=517)
    result=run_fixture(tmp_path,monkeypatch,cap,start_s=.1,end_s=.3)
    assert [f['frame_index'] for f in result['frames']]==[1,2]
    assert [f['timestamp'] for f in result['frames']]==[.1,.2]
    assert cap.reads==2 and cap.released


def test_eof_with_unknown_total_is_explicitly_marked(tmp_path,monkeypatch):
    cap=Capture(actual=3,expected=0)
    result=run_fixture(tmp_path,monkeypatch,cap)
    assert result['metadata']['completion']=='eof_with_unknown_total_frame_count'
    assert result['metadata']['duration'] is None
    assert result['metadata']['processed_frames']==3 and cap.released
