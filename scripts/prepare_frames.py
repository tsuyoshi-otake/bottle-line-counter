#!/usr/bin/env python3
"""Rebuild the reviewed Capping JPEGs and verify every hash in the COCO files."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/raw/capping.webm"
SOURCE_SHA256 = "eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088"
SPLITS = {
    "train": ("capping_train_reviewed.json", 29, 94),
    "validation": ("capping_manual_validation.json", 6, 95),
    "test": ("capping_manual_test.json", 15, 95),
}


def collect_frames():
    frames = {}
    seen = set()
    for split, (name, count, quality) in SPLITS.items():
        path = ROOT / "data/annotations" / name
        images = json.loads(path.read_text(encoding="utf-8"))["images"]
        if len(images) != count:
            raise ValueError(f"Unexpected number of images in {name}")
        for image in images:
            index = image["frame_index"]
            if image["split"] != split or index in seen or not 0 <= index < 517:
                raise ValueError(f"Invalid split or repeated frame {index} in {name}")
            seen.add(index)
            relative = (f"data/processed/capping/capping_{index:06d}.jpg" if split == "train"
                        else f"data/annotations/gt_review/full_frame_{index:04d}.jpg")
            dest = ROOT / relative
            if image["file_name"] != relative or ROOT not in dest.resolve().parents:
                raise ValueError(f"Unexpected output path in {name}")
            if (image["width"], image["height"]) != (1920, 1080):
                raise ValueError(f"Unexpected dimensions in {name}")
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != image["sha256"]:
                    raise ValueError(f"Existing file differs from the reviewed JPEG: {relative}")
                continue
            frames[index] = (dest, quality, image["sha256"])
    return frames


def main():
    if not VIDEO.is_file() or hashlib.sha256(VIDEO.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise SystemExit("Place the verified original Capping video in data/raw/capping.webm")
    frames = collect_frames()
    if not frames:
        print("Verified 50 existing JPEGs.")
        return
    select = "+".join(f"eq(n\\,{i})" for i in sorted(frames))
    # Decode only the requested frames to BGR. Avoid an intermediate lossy encoding.
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2",
               "-i", str(VIDEO), "-vf", f"select={select}", "-fps_mode", "passthrough",
               "-an", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    with tempfile.TemporaryDirectory(dir=ROOT / "data") as folder:
        with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
            try:
                for i, (_, quality, expected) in sorted(frames.items()):
                    data = proc.stdout.read(1920 * 1080 * 3)
                    if len(data) != 1920 * 1080 * 3:
                        raise RuntimeError(f"Short FFmpeg read at frame {i}")
                    image = Image.frombytes("RGB", (1920, 1080), data, "raw", "BGR")
                    jpeg = io.BytesIO()
                    image.save(jpeg, format="JPEG", quality=quality, subsampling=2)
                    payload = jpeg.getvalue()
                    if hashlib.sha256(payload).hexdigest() != expected:
                        raise RuntimeError(f"JPEG mismatch at frame {i}. Check FFmpeg and Pillow versions.")
                    (Path(folder) / f"{i}.jpg").write_bytes(payload)
                if proc.stdout.read(1) or proc.wait():
                    raise RuntimeError("Unexpected FFmpeg output or exit status")
            finally:
                if proc.poll() is None:
                    proc.kill()
        for i, (dest, _, _) in frames.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            (Path(folder) / f"{i}.jpg").replace(dest)
    print(f"Prepared {len(frames)} JPEGs. Verified all 50 (29 train, 6 validation, 15 prior test).")


if __name__ == "__main__":
    main()
