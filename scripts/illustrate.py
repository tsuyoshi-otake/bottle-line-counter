#!/usr/bin/env python3
"""Extract the three ID 12 measurements in the README from real demo frames."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FRAMES = (250, 251, 255)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def still(video, frame, filters, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video),
                    "-vf", f"select=eq(n\\,{frame}),{filters}", "-frames:v", "1",
                    "-q:v", "2", str(path)], check=True)
    if not path.exists():
        raise ValueError(f"Missing frame {frame}")


def label(message, x, y, size, color="white"):
    return (f"drawtext=fontfile={FONT}:text='{message}':fontsize={size}:"
            f"fontcolor={color}:x={x}:y={y}:text_shaping=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "demo/run")
    parser.add_argument("--compare", type=Path,
                        default=ROOT / "demo/v3/bottle-line-counter-5kb.mp4")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()
    data = json.loads((args.run / "results.json").read_text())
    if data["metadata"]["source_sha256"] != "eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088":
        raise ValueError("Only the original Capping video is supported")
    line = data["config"]["line"]
    if line["a"] != [0.34, 0.25] or line["b"] != [0.34, 0.9] or line["direction"] != 1:
        raise ValueError("Use the demo line")
    args.out.mkdir(parents=True, exist_ok=True)
    still(args.compare, FRAMES[-1], "scale=1280:-2", args.out / "demo.jpg")
    measurements = []
    with tempfile.TemporaryDirectory() as work:
        inputs = []
        for i, (n, phase) in enumerate(zip(FRAMES, ("通過前", "判定保留", "計数確定"))):
            row = data["frames"][n]
            track = next(t for t in row["tracks"] if t["id"] == 12)
            assert row["frame_index"] == n and track["observed"] and track["confirmed"]
            assert track["counted"] == (i == 2) and row["total"] == (1, 1, 2)[i]
            box = track["bbox"]
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            measurements.append(dict(frame=n, timestamp=row["timestamp"], id=track["id"],
                                     bbox=box, center=[cx, cy], counted=track["counted"], total=row["total"]))
            # Keep the native coordinates within the crop. The white square is
            # the measured center. The two fine rules show the hysteresis edges.
            x, y = round(cx) - 472, round(cy) - 252
            h = line["hysteresis"] * 1080
            band = [round(1920 * line["a"][0] + s*h) - 472 for s in (-1, 1)]
            ink = "0x68EBB4" if track["counted"] else ("0xFFD46F" if i else "0x68CFF9")
            filters = [
                "crop=360:640:472:252", "format=rgb24",
                *[f"drawbox=x={u}:y=18:w=1:h=602:color=white@0.75:t=fill" for u in band],
                f"drawbox=x={x-9}:y={y-9}:w=19:h=19:color=0x041320:t=fill",
                f"drawbox=x={x-5}:y={y-5}:w=11:h=11:color=white:t=fill",
                "pad=376:804:8:84:color=0x101C29",
                label(f"{row['timestamp']:.2f} s", 20, 26, 31),
                label(phase, "w-tw-20", 25, 30, ink),
                label(f"x = {cx:.2f}", 20, 750, 25, "0xC3D1DF"),
                label(f"累計 {row['total']} 本", "w-tw-20", 746, 29, ink),
            ]
            target = Path(work) / f"{n}.png"
            still(args.run / "annotated.mp4", n, ",".join(filters), target)
            inputs.extend(["-i", str(target)])
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex",
                        "hstack=inputs=3", "-frames:v", "1", "-q:v", "2",
                        str(args.out / "crossing.jpg")], check=True)
    (args.out / "crossing.json").write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    main()
