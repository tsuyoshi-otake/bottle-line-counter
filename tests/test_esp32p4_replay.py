"""Check the published replay offline. No binaries, camera or emulator required."""
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from firmware.esp32p4 import verify

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "firmware/esp32p4/evidence"


def test_regenerate_p4_report_from_all_runs():
    report, rows = verify.compute(EVIDENCE, EVIDENCE / "host.txt")
    assert report == json.loads((EVIDENCE / "summary.json").read_text())
    assert rows == (EVIDENCE / "samples.csv").read_text()
    samples = list(csv.DictReader(io.StringIO(rows)))
    assert len(samples) == 416
    assert [r["workers"] for r in report["individual"]] == [1, 2, 2, 1]
    assert report["candidates_per_run"] == 441
    score = report["evaluation_per_run"]
    assert (score["tp"], score["fp"], score["fn"]) == (4, 0, 0)
    assert score["duplicate_count"] == score["missed_count"] == score["false_count"] == 0
    assert [r["track_id"] for r in score["matches"]] == [8, 10, 11, 13]
    for w, stats in report["by_workers"].items():
        times = [int(s["total_us"]) for s in samples if s["workers"] == w]
        assert stats["samples"] == len(times) == 208
        assert stats["guest_total_fps"] == pytest.approx(len(times) * 1e6 / sum(times))
        assert stats["guest"]["total_us"]["p95"] == sorted(times)[197]
        assert stats["guest_total_over_15fps_budget"] == sum(t > 1e6 / 15 for t in times)


def test_p4_release_matches_measured_image_and_model():
    assets = json.loads((ROOT / "data/manifest.json").read_text())["files"]
    replay = next(a for a in assets if a["kind"] == "firmware_replay_archive")
    meta = json.loads((EVIDENCE / "runs.json").read_text())
    assert replay["model_sha256"] == meta["model_sha256"]
    assert replay["rgb_sha256"] == meta["source_tensor_sha256"]
    assert {r["image_sha256"] for r in meta["runs"] if r["workers"] == 2} == {replay["flash_image_sha256"]}
    assert any(a["sha256"] == replay["model_sha256"] and a["bytes"] == 4422 for a in assets)


@pytest.mark.parametrize(("prefix", "error"), [
    ("TIME ", "TIME rows"), ("CROSS ", "CROSS events"),
    ("FRAME ", "Frame indices"), ("P4_RUN_FINISHED", "exit marker"),
    ("WORKER ", "worker placement"),
])
def test_partial_or_corrupted_run_fails_even_if_digest_is_updated(tmp_path, prefix, error):
    trial = json.loads((EVIDENCE / "runs.json").read_text())["runs"][1]
    log = tmp_path / trial["log"]
    lines = (EVIDENCE / trial["log"]).read_text().splitlines(keepends=True)
    lines.pop(next(i for i, line in enumerate(lines) if line.startswith(prefix)))
    log.write_text("".join(lines))
    native = (EVIDENCE / "host.txt").read_text()
    args = (trial, tmp_path, verify.frames(native), verify.events(native))
    with pytest.raises(ValueError, match="SHA-256"):
        verify.check_run(*args)
    trial["log_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=error):
        verify.check_run(*args)
