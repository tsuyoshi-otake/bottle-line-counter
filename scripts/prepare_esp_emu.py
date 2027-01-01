#!/usr/bin/env python3
"""Write one ordered DVP JPEG sequence for ESP Emulator from credited raw video."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=640, choices=(640, 1280, 1920))
    parser.add_argument("--fps", type=int, default=25, choices=(15, 25))
    args = parser.parse_args()
    height = args.width * 9 // 16
    src = ROOT / "data/raw/capping.webm"
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    row = next(r for r in manifest["files"] if r["path"] == "data/raw/capping.webm")
    if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Use the original Capping video from setup_demo.py")
    parent = ROOT / "data/processed/esp-emu"
    parent.mkdir(parents=True, exist_ok=True)
    name = f"capping-{args.width}x{height}-{args.fps}fps"
    dest = parent / name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        frames = Path(tmp) / "frames"
        frames.mkdir()
        filters = f"scale={args.width}:{height}:flags=area"
        if args.fps != 25:
            filters = f"fps={args.fps}," + filters
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-an", "-vf", filters,
                        "-fps_mode", "passthrough", "-q:v", "2", "-start_number", "0",
                        str(frames / "%06d.jpg")], check=True)
        paths = sorted(frames.glob("*.jpg"))
        if len(paths) != round(517 * args.fps / 25):
            raise ValueError(f"Unexpected number of frames: {len(paths)}")
        hashes = {}
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (height, args.width) or path.stem != f"{i:06d}":
                raise ValueError(f"Bad frame: {path.name}")
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        frames.rename(dest)
    report = dict(title="Capping machine in action", author=row["author"],
                  source_url=row["source_url"], license_url=row["license_url"],
                  source_sha256=row["sha256"], width=args.width, height=height, fps=args.fps,
                  changes="Silent JPEG frames scaled and sampled for virtual DVP input",
                  frame_count=len(paths), sha256=hashes)
    (parent / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(f"Verified {len(paths)} JPEG files. ESP Emulator DVP options:")
    print(f"--camera-frames {dest.relative_to(ROOT)} --camera-format jpeg "
          f"--camera-size {args.width}x{height} --camera-fps {args.fps}")


if __name__ == "__main__":
    main()
