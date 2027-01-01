"""Check the supplied image and restore benchmark inputs without ESP-IDF or a video decoder."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def verify_image(path):
    record = json.loads((ROOT/"evidence/runs.json").read_text())
    if path.suffix == ".zip":
        entries = json.loads((ROOT.parents[1] / "data/manifest.json").read_text())["files"]
        release = next(r for r in entries if r.get("release_tag") == "esp32s3-v0.1.0"
                       and r["kind"] == "firmware_replay_archive")
        if path.stat().st_size != release["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != release["sha256"]:
            raise ValueError("Unexpected ZIP size or SHA-256")
        with ZipFile(path) as archive:
            image = archive.read("replay-2.bin")
    else:
        image = path.read_bytes()
    if len(image) != 32 * 1024**2 or image[-4:] != b"\x02\0\0\0":
        raise ValueError("Unexpected replay format")
    # The firmware, frame data and bootloader stay unchanged. Only the worker count differs.
    serial = image[:-4] + b"\x01\0\0\0"
    app = image[0x10000:0x10000 + record["app_bytes"]]
    start = app.index(b"BTL5K001\x01\x02\x04\x02")
    data = {"build/replay-1.bin": serial, "build/replay-2.bin": image,
            "build/bottle_s3.bin": app, "main/dense4.bin": app[start:start+4422],
            "frames.bin": image[0x100000:0x100000 + 16 + 104 * 512 * 192 * 3]}
    checks = {"build/bottle_s3.bin": record["app_sha256"], "main/dense4.bin": record["model_sha256"],
              "frames.bin": record["source_tensor_sha256"]}
    for trial in record["runs"]:
        filename = f"build/replay-{trial['workers']}.bin"
        if checks.setdefault(filename, trial["image_sha256"]) != trial["image_sha256"]:
            raise ValueError("Inconsistent measured image")
    for name, blob in data.items():
        if hashlib.sha256(blob).hexdigest() != checks[name]:
            raise ValueError(f"Embedded content mismatch: {name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=ROOT/"build/replay-2.bin")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    files = verify_image(args.image)
    if not args.verify_only:
        for name, data in files.items():
            if (ROOT/name).exists() and (ROOT/name).read_bytes() != data:
                raise SystemExit(f"Existing file differs: {name}. Use a fresh checkout.")
        for name, data in files.items():
            path = ROOT/name
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                with path.open("xb") as out:
                    out.write(data)
    print("Verified image variants, app, model and 104 RGB inputs.")


if __name__ == "__main__":
    main()
