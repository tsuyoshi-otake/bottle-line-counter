"""Recompute the ESP32-P4 results from UART, the native C trace and the visual labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
INDICES = list(range(0, 517, 5))
CROSS = re.compile(r"CROSS id=(\d+) frame=(\d+) at_ms=(\d+) confirm_ms=(\d+) y_px=(\d+) count=(\d+)")
TIMING = re.compile(r"TIME frame=(\d+) read_us=(\d+) infer_us=(\d+) track_us=(\d+) cpu0_infer_cycles=(\d+)")
MEMORY = re.compile(r"MEMORY rgb_bytes=(\d+) workspace_bytes=(\d+) psram_low_water_bytes=(\d+) internal_low_water_bytes=(\d+)")
FIELDS = ("run", "workers", "frame", "read_us", "infer_us", "track_us", "total_us", "cpu0_infer_cycles")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parsed(text, pattern):
    for line in text.splitlines():
        if line.startswith(pattern.pattern.split()[0] + " "):
            match = pattern.fullmatch(line)
            require(match, f"Malformed line: {line[:120]}")
            yield tuple(map(int, match.groups()))


def events(text):
    return list(parsed(text, CROSS))


def frames(text):
    records = {}
    for line in text.splitlines():
        if not line.startswith("FRAME "):
            continue
        _, frame, count, *items = line.split()
        require(len(items) == int(count) and int(frame) not in records, f"Invalid frame {frame}")
        boxes = [list(map(float, b.split(","))) for b in items]
        require(all(len(b) == 5 and all(map(math.isfinite, b)) for b in boxes), "Invalid box")
        records[int(frame)] = boxes
    return records


def statistics_for(rows, trials):
    """All samples, including frame zero. P95 uses nearest rank."""
    n = len(rows)
    wall = sum(r["host_wall_ns"] for r in trials) / 1e9
    require(n == len(INDICES) * len(trials) and wall > 0, "Incomplete session")
    stats = {}
    for key in FIELDS[3:]:
        values = sorted(r[key] for r in rows)
        stats[key] = dict(mean=statistics.mean(values), p50=statistics.median(values),
                          p95=values[math.ceil(n * .95) - 1], maximum=values[-1])
    return dict(runs=len(trials), samples=n, guest=stats,
                guest_infer_fps=1e6 / stats["infer_us"]["mean"],
                guest_total_fps=1e6 / stats["total_us"]["mean"],
                guest_total_over_5fps_budget=sum(r["total_us"] * 5 > 1_000_000 for r in rows),
                guest_total_over_15fps_budget=sum(r["total_us"] * 15 > 1_000_000 for r in rows),
                host_mean_process_s=wall / len(trials), host_fps=n / wall,
                host_peak_rss_kib=max(r["host_peak_rss_kib"] for r in trials))


def check_run(trial, directory, native, crossings):
    workers, seq = trial["workers"], trial["sequence"]
    name = f"run-{seq:02}-{workers}core.txt"
    require(workers in (1, 2) and name == trial["log"], "Invalid run name")
    path = directory / name
    require(sha(path) == trial["log_sha256"], f"SHA-256 mismatch: {name}")
    text = path.read_text()
    lines = text.splitlines()
    start = f"DENSE4 chip=esp32p4 cores=2 primary=0 model_bytes=4422 input=512x192 frames=104 stride=5 source_fps=25 workers={workers}"
    end = f"RESULT frames=104 core0_groups={1352*(3-workers)} core1_groups={1352*(workers-1)} count={len(crossings)}"
    require(lines.count(start) == lines.count(end) == lines.count("P4_RUN_FINISHED") == 1,
            f"Missing boot, result or exit marker: {name}")
    require(lines.count("WORKER core=1") == workers - 1, "Wrong worker placement")
    require(events(text) == crossings, "CROSS events differ from the native run")
    actual = frames(text)
    require(list(actual) == INDICES, "Frame indices differ")
    max_px = max_score = 0.
    for frame, boxes in actual.items():
        require(len(boxes) == len(native[frame]), f"Box count differs at {frame}")
        for box, ref in zip(boxes, native[frame]):
            max_px = max(max_px, *(abs(box[j] / 10 - ref[j]) for j in range(4)))
            max_score = max(max_score, abs(box[4] / 10000 - ref[4]))
    require(max_px < .25 and max_score < .001, f"Numeric drift: {name}")
    rows = []
    for frame, read, infer, track, cycles in parsed(text, TIMING):
        require(min(read, infer, cycles) > 0, "Nonpositive measurement")
        rows.append(dict(zip(FIELDS, (seq, workers, frame, read, infer, track, read+infer+track, cycles))))
    require([r["frame"] for r in rows] == INDICES, "Missing, repeated or unordered TIME rows")
    memory, = parsed(text, MEMORY)
    mem = dict(zip(("rgb_bytes", "workspace_bytes", "psram_low_water_bytes", "internal_low_water_bytes"), memory))
    metrics = dict(sequence=seq, workers=workers, max_xywh_error_px=round(max_px, 7),
                   max_score_error=round(max_score, 8), memory=mem, **statistics_for(rows, [trial]))
    return rows, metrics


def compute(directory, host):
    sys.path.insert(0, str(REPO))
    from src.evaluation.events import evaluate_events
    gt = REPO / "data/annotations/capping_events_gt.json"
    labels = json.loads(gt.read_text())
    native, crossings = frames(host.read_text()), events(host.read_text())
    require(list(native) == INDICES, "Incomplete native reference")
    meta = json.loads((directory / "runs.json").read_text())
    trials = meta["runs"]
    require(trials and "".join(str(t["workers"]) for t in trials) == meta["order"], "Incomplete run order")
    rows, individual = [], []
    for seq, trial in enumerate(trials, 1):
        require(trial["sequence"] == seq, "Wrong trial sequence")
        samples, results = check_run(trial, directory, native, crossings)
        rows.extend(samples)
        individual.append(results)
    predictions = [dict(track_id=tid, frame_index=f, timestamp=t/1000, confirmed_at=c/1000,
                        point=[652.8, y], count=count, direction=1)
                   for tid, f, t, c, y, count in crossings]
    score = evaluate_events(predictions, labels["events"], line=labels["line"])
    by_workers = {}
    for w in sorted(set(t["workers"] for t in trials)):
        runs = [t for t in trials if t["workers"] == w]
        require(len({t["image_sha256"] for t in runs}) == 1, "Image changed between trials")
        by_workers[str(w)] = statistics_for([r for r in rows if r["workers"] == w], runs)
    speedup = {}
    if len(by_workers) == 2:
        a, b = by_workers["1"], by_workers["2"]
        speedup = {k: b[k]/a[k] for k in ("guest_infer_fps", "guest_total_fps", "host_fps")}
    report = dict(scope="Single previously seen video. The same four crossings are replayed per run. "
                        "Guest times are simulated. Host time includes startup, serial output and exit. "
                        "No camera input or physical ESP32-P4 performance measurement.",
                  runs_sha256=sha(directory/"runs.json"), host_trace_sha256=sha(host), gt_sha256=sha(gt),
                  frames_per_run=len(native), candidates_per_run=sum(map(len, native.values())),
                  predictions_per_run=predictions, evaluation_per_run=score, individual=individual,
                  by_workers=by_workers, dual_over_single=speedup)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return report, output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT/"evidence")
    parser.add_argument("--host", type=Path, help="Native C trace, default <directory>/host.txt")
    parser.add_argument("--write", action="store_true", help="Write summary.json and samples.csv after validation")
    args = parser.parse_args()
    directory = args.directory
    summary, samples = compute(directory, args.host or directory/"host.txt")
    output = {"summary.json": json.dumps(summary, indent=2)+"\n", "samples.csv": samples}
    for name, content in output.items():
        if args.write:
            (directory/name).write_text(content)
        else:
            require((directory/name).read_text() == content, f"Report differs: {name}")
    print(json.dumps({key: summary[key] for key in ("by_workers", "dual_over_single")}, indent=2))
    score = summary["evaluation_per_run"]
    print(f'Matched {score["tp"]}/{score["ground_truth_count"]} events per run, FP={score["fp"]}, FN={score["fn"]}')


if __name__ == "__main__":
    main()
