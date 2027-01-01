"""Make image-only firmware input. No labels, predictions, tracks or GT."""
from pathlib import Path
import argparse
import struct
import hashlib
import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path, help="Bottle Line Counter v0.3.0 with the original video and model")
args = parser.parse_args()
base = Path(__file__).resolve().parent
model = (args.repo / "models/v3/calibrated/cnn_dense4.bin").read_bytes()
src = args.repo / "data/raw/capping.webm"
if hashlib.sha256(model).hexdigest() != "39c3cba5384c40cdc51902c86a3ba7b52a10369512a088c437ce8d073f6c6150":
    raise ValueError("Expected the 4,422-byte Dense4 release file")
if hashlib.sha256(src.read_bytes()).hexdigest() != "eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088":
    raise ValueError("Expected the original Capping clip")
(base / "main/dense4.bin").write_bytes(model)
cap = cv2.VideoCapture(str(src))
if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 25:
    raise ValueError("Expected a 25 FPS recording")
step = 5
n = 0
with (base / "frames.bin").open("wb") as out:
    out.write(struct.pack("<4I", 0x354C5442, 0, step, 25))
    frame = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame % step == 0:
            roi = bgr[238:864, :1843]
            canvas = np.full((192,512,3),114,np.uint8)
            canvas[9:183] = cv2.resize(roi, (512,174), interpolation=cv2.INTER_AREA)
            out.write(canvas[:,:,::-1].transpose(2,0,1).tobytes())
            n += 1
        frame += 1
    if frame != 517 or n != 104:
        raise RuntimeError(f"Unexpected number of frames: {frame} / {n}")
    out.seek(4)
    out.write(struct.pack("<I",n))
cap.release()
print(n, "frames,", frame, "source frames,", step, "frame step")
print("SHA-256", hashlib.sha256((base/"frames.bin").read_bytes()).hexdigest())
