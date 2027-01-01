"""Differential test of the two native C executables, using no annotations or recorded frames."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
PREVIOUS = "esp32p4-v0.1.0"


def patterns():
    x, y = np.arange(512), np.arange(192)[:, None]
    for level in (0, 1, 114, 128, 254, 255):
        yield np.full((3, 192, 512), level, np.uint8)
    for plane in (x % 256 + 0*y, (x+y) % 256, 255*((x+y) % 2), 255*((x//13+y//3) % 2)):
        yield np.stack([plane]*3).astype(np.uint8)
    for i in range(10):
        f = np.zeros((3, 192, 512), np.uint8)
        f[:, 0] = f[:, -1] = i*23
        f[:, :, 0] = f[:, :, -1] = 255-i*23
        yield f
    rng = np.random.default_rng(20270101)
    for _ in range(64):
        yield rng.integers(0, 256, (3, 192, 512), dtype=np.uint8)


def run_test():
    model = (ROOT/"main/dense4.bin").read_bytes()
    if hashlib.sha256(model).hexdigest() != "39c3cba5384c40cdc51902c86a3ba7b52a10369512a088c437ce8d073f6c6150":
        raise ValueError("Unexpected Dense4 model")
    with tempfile.TemporaryDirectory() as temporary:
        cwd = Path(temporary)
        old = cwd/"old"
        (old/"main").mkdir(parents=True)
        (cwd/"main").mkdir()
        (cwd/"main/dense4.bin").write_bytes(model)
        for filename in ("host.c", "main/dense.c", "main/track.c", "main/counter.h"):
            raw = subprocess.check_output(
                ["git", "show", f"{PREVIOUS}:firmware/esp32p4/{filename}"], cwd=ROOT)
            (old/filename).write_bytes(raw)
        with (cwd/"frames.bin").open("wb") as out:
            out.write(struct.pack("<4I", 0x354c5442, 84, 5, 25))
            for image in patterns():
                out.write(image.tobytes())
        outputs = []
        for src in (old, ROOT):
            binary = cwd/"check"
            subprocess.run(["gcc", "-O3", "-Wall", "-Wextra", "-ffp-contract=fast", "host.c",
                            "main/dense.c", "main/track.c", "-lm", "-o", binary], cwd=src, check=True)
            log = subprocess.check_output([binary], cwd=cwd)
            # The earlier firmware did not export per-frame TRACK assignments.
            outputs.append([line for line in log.splitlines() if not line.startswith(b"TRACK ")])
        if outputs[0] != outputs[1]:
            raise ValueError("Reported boxes, scores, crossings or final count changed")
        frames = [line for line in outputs[0] if line.startswith(b"FRAME ")]
        if len(frames) != 84:
            raise ValueError("Incomplete input coverage")
        total = sum(int(line.split()[2]) for line in frames)
        digest = hashlib.sha256(b"\n".join(outputs[0])).hexdigest()
        print(f"Matched {len(frames)} synthetic frames and {total} reported candidates. SHA-256 {digest}")


if __name__ == "__main__":
    run_test()
