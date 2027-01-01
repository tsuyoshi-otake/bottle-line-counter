#!/usr/bin/env python3
"""Install SHA-256 pinned public models and demo media. Standard library only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {"cnn_dense4.bin": "models/v3/selected.bin",
           "features_hogcolor.bin": "models/v3/features_selected.bin"}


def check(path: Path, row: dict):
    with path.open("rb") as src:
        if path.stat().st_size != row["bytes"] or hashlib.file_digest(src, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"SHA-256 or size mismatch: {path}. Existing files are never replaced.")


def install(row: dict, target: Path, local: Path | None, verify: bool):
    if not target.exists() and not verify:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            path = Path(tmp) / "download"
            if local:
                shutil.copyfile(local, path)
            else:
                url = row["download_url"]
                parts = urlsplit(url)
                if parts.scheme != "https" or parts.hostname not in {"github.com", "upload.wikimedia.org"}:
                    raise ValueError(f"Unexpected download URL {url}")
                req = Request(url, headers={"User-Agent": "BottleLineCounter/0.3 (+https://github.com/tsuyoshi-otake/bottle-line-counter)"})
                with urlopen(req, timeout=120) as src, path.open("wb") as out:
                    while block := src.read(262144):
                        if out.tell() + len(block) > row["bytes"]:
                            raise ValueError(f"Unexpected length from {url}")
                        out.write(block)
            check(path, row)
            if not target.exists():
                path.rename(target)
    check(target, row)
    print(f"OK  {target.name}  {row['bytes']:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-dir", type=Path, help="Offline folder containing original files by basename or relative path")
    source.add_argument("--verify-only", action="store_true", help="Check the local installation without any network access")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--models-only", action="store_true", help="Skip the source recording")
    scope.add_argument("--video-only", action="store_true", help="Only fetch the original recording for training")
    parser.add_argument("--with-demos", action="store_true", help="Also get both rendered MP4 files")
    args = parser.parse_args()
    rows = json.loads((ROOT / "data/manifest.json").read_text())["files"]
    for row in rows:
        rel = Path(row["path"])
        if rel == Path("data/raw/capping.webm"):
            if args.models_only:
                continue
        elif "release_blob" in row:
            if rel.suffix == ".mp4":
                if not args.with_demos:
                    continue
            elif args.video_only:
                continue
        else:
            continue
        target = (ROOT / rel).resolve()
        if not target.is_relative_to(ROOT):
            raise ValueError("Destination outside project")
        local = None
        if args.from_dir:
            local = args.from_dir / rel
            if not local.is_file():
                local = args.from_dir / rel.name
            if not local.is_file() and rel.name == "capping.webm":
                local = args.from_dir / "Capping_machine_in_action.webm"
        install(row, target, local, args.verify_only)
        if rel.name in ALIASES:
            install(row, ROOT / ALIASES[rel.name], target, args.verify_only)


if __name__ == "__main__":
    main()
