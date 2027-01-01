"""Keep source attribution independent of a file's local name and detector."""
from __future__ import annotations

import hashlib
from pathlib import Path

CAPPING_URL = "https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm"
CAPPING_SHA256 = "eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088"
CREDIT_FIELDS = ("source_credit", "source_url", "license_url")
SAMPLE_FIELDS = (*CREDIT_FIELDS, "name", "evaluation_scope", "status", "timing_scope")


def capping_original(path: Path) -> bool:
    """Check the original bytes, even when a different clip is named capping.webm."""
    if path.stat().st_size != 7_081_982:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == CAPPING_SHA256


def without_sample_metadata(config: dict, *, reset_geometry: bool = False) -> dict:
    clean = {k: v for k, v in config.items() if k not in SAMPLE_FIELDS}
    if reset_geometry:
        clean["roi"] = [0, 0, 1, 1]
        clean["line"] = {"a": [0.5, 0.12], "b": [0.5, 0.90], "direction": -1, "hysteresis": 0.012}
    return clean
