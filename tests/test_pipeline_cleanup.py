"""Controlled failure fixtures; no video, model, FFmpeg, or sleeps required."""
import io
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import src.inference.pipeline as pipeline


class Pipe:
    def __init__(self, write_error=False, close_error=False):
        self.write_error = write_error
        self.close_error = close_error
        self.closed = False

    def write(self, _):
        if self.write_error:
            raise BrokenPipeError("original write failure fixture")

    def close(self):
        self.closed = True
        if self.close_error:
            raise BrokenPipeError("secondary close failure fixture")


class Encoder:
    def __init__(self, outcomes=(0,), pipe=None):
        self.stdin = pipe or Pipe()
        self.outcomes = list(outcomes)
        self.returncode = None
        self.terminated = self.killed = self.waited = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1

    def kill(self):
        self.killed += 1

    def wait(self, timeout):
        self.waited += 1
        action = self.outcomes.pop(0) if self.outcomes else -15
        if action == "timeout":
            raise subprocess.TimeoutExpired("fixture-encoder", timeout)
        self.returncode = action
        return action


def test_success_closes_pipe_and_log_and_reaps_process():
    encoder, log = Encoder(), io.BytesIO()
    assert pipeline._finalize_encoder(encoder, log) is None
    assert encoder.stdin.closed and log.closed and encoder.waited == 1
    assert encoder.terminated == encoder.killed == 0


def test_broken_close_still_terminates_waits_and_closes_log():
    encoder, log = Encoder((1,), Pipe(close_error=True)), io.BytesIO()
    error = pipeline._finalize_encoder(encoder, log)
    assert isinstance(error, RuntimeError)
    assert encoder.terminated == 1 and encoder.waited == 1 and log.closed


def test_timeout_escalates_to_kill_then_reaps_and_closes_log():
    encoder, log = Encoder(("timeout", "timeout", -9)), io.BytesIO()
    error = pipeline._finalize_encoder(encoder, log, timeout_s=.01)
    assert isinstance(error, RuntimeError)
    assert encoder.terminated == encoder.killed == 1
    assert encoder.waited == 3 and encoder.returncode == -9 and log.closed


def test_missing_encoder_still_closes_open_log():
    log = io.BytesIO()
    assert pipeline._finalize_encoder(None, log) is None
    assert log.closed


class Capture:
    def __init__(self):
        self.released = False
        self.read_count = 0

    def isOpened(self):
        return True

    def get(self, key):
        return {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_WIDTH: 32,
                cv2.CAP_PROP_FRAME_HEIGHT: 32, cv2.CAP_PROP_FRAME_COUNT: 1}.get(key, 0)

    def read(self):
        self.read_count += 1
        return (True, np.zeros((32, 32, 3), np.uint8)) if self.read_count == 1 else (False, None)

    def release(self):
        self.released = True


def test_original_write_error_is_not_masked_and_partial_video_is_removed(tmp_path, monkeypatch):
    source = tmp_path / "source.fixture"
    source.write_bytes(b"synthetic fixture")
    cap = Capture()
    detector = SimpleNamespace(name="fixture", predict=lambda _: np.empty((0, 5), np.float32))
    encoder = Encoder((-15,), Pipe(write_error=True, close_error=True))
    opened = {}

    def popen(command, **kwargs):
        (tmp_path / "result" / "annotated.mp4").write_bytes(b"incomplete")
        opened["log"] = kwargs["stderr"]
        return encoder

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(pipeline, "create_detector", lambda *_: detector)
    monkeypatch.setattr(pipeline.subprocess, "Popen", popen)
    with pytest.raises(BrokenPipeError, match="original write failure"):
        pipeline.VideoProcessor({}).process_video(source, tmp_path / "result")
    assert cap.released and opened["log"].closed and encoder.waited == 1
    assert encoder.terminated >= 1
    assert not (tmp_path / "result" / "annotated.mp4").exists()
    assert not (tmp_path / "result" / "results.json").exists()


def test_missing_model_releases_capture_before_encoder_start(tmp_path, monkeypatch):
    source = tmp_path / "source.fixture"
    source.write_bytes(b"synthetic fixture")
    cap = Capture()
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda _: cap)

    def missing_model(*_):
        raise FileNotFoundError("model fixture")

    monkeypatch.setattr(pipeline, "create_detector", missing_model)
    with pytest.raises(FileNotFoundError, match="model fixture"):
        pipeline.VideoProcessor({}).process_video(source, tmp_path / "result")
    assert cap.released


def test_encoder_launch_failure_releases_capture_and_log(tmp_path, monkeypatch):
    source = tmp_path / "source.fixture"
    source.write_bytes(b"synthetic fixture")
    cap = Capture()
    opened = {}
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(pipeline, "create_detector", lambda *_: SimpleNamespace(name="fixture"))

    def missing_ffmpeg(command, **kwargs):
        opened["log"] = kwargs["stderr"]
        raise FileNotFoundError("ffmpeg fixture")

    monkeypatch.setattr(pipeline.subprocess, "Popen", missing_ffmpeg)
    with pytest.raises(FileNotFoundError, match="ffmpeg fixture"):
        pipeline.VideoProcessor({}).process_video(source, tmp_path / "result")
    assert cap.released and opened["log"].closed
