"""Check both S3 measurement series and their P4 reference without network access."""
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from firmware.esp32s3 import verify, unpack

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "firmware/esp32s3"


@pytest.mark.parametrize("name", ["direct", "evidence"])
def test_recompute_every_s3_measurement(name):
    directory = S3 / name
    report, csv_text = verify.compute(directory, directory / "host.txt")
    assert report == json.loads((directory / "summary.json").read_text())
    assert csv_text == (directory / "samples.csv").read_text()
    p4 = json.loads((S3.parent / "esp32p4/evidence/summary.json").read_text())
    assert report["predictions_per_run"] == p4["predictions_per_run"]
    assert report["evaluation_per_run"] == p4["evaluation_per_run"]
    assert report["same_reported_detections_and_events"]
    assert report["candidates_per_run"] == 441
    assert [t["workers"] for t in report["individual"]] == [1, 2, 2, 1]
    score = report["evaluation_per_run"]
    assert (score["tp"], score["fp"], score["fn"]) == (4, 0, 0)
    assert score["duplicate_count"] == score["missed_count"] == score["false_count"] == 0
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 416
    for workers, stats in report["by_workers"].items():
        times = sorted(int(r["total_us"]) for r in rows if r["workers"] == workers)
        assert len(times) == stats["samples"] == 208
        assert stats["guest_total_fps"] == pytest.approx(1e6 * len(times) / sum(times))
        assert stats["guest"]["total_us"]["p95"] == times[197]
        assert stats["guest_total_over_15fps_budget"] == sum(t * 15 > 1_000_000 for t in times)
        if name == "evidence" and workers == "2":
            assert max(times) * 15 <= 1_000_000


def test_published_files_reference_measured_s3_firmware():
    files = json.loads((ROOT / "data/manifest.json").read_text())["files"]
    assets = {a["kind"]: a for a in files if a.get("release_tag") == "esp32s3-v0.1.0"}
    replay, movie, preview = (assets[k] for k in ("firmware_replay_archive", "video_demo", "demo_preview"))
    runs = json.loads((S3 / "evidence/runs.json").read_text())
    assert replay["model_sha256"] == runs["model_sha256"]
    assert replay["rgb_sha256"] == runs["source_tensor_sha256"]
    assert {r["image_sha256"] for r in runs["runs"] if r["workers"] == 2} == {replay["flash_image_sha256"]}
    assert movie["uart_sha256"] == runs["runs"][1]["log_sha256"]
    assert movie["baseline_sha256"] == hashlib.sha256((S3 / "evidence/summary.json").read_bytes()).hexdigest()
    assert preview["parent_source_sha256"] == movie["sha256"]
    assert hashlib.sha256((ROOT / preview["path"]).read_bytes()).hexdigest() == preview["sha256"]
    for path in (S3 / "README.md", ROOT / "README.md"):
        text = path.read_text()
        assert replay["sha256"] in text and movie["download_url"] in text


@pytest.mark.parametrize("suffix", ["zip", "bin"])
def test_modified_s3_image_rejected(tmp_path, suffix):
    path = tmp_path / f"replay.{suffix}"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected"):
        unpack.verify_image(path)
