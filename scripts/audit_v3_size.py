#!/usr/bin/env python3
"""Measure the strict v3 payload boundary without certifying hidden dependencies.

This generic precheck does not import or execute a model. Codec-specific checksum,
parameter and runtime-dependency audits remain separate required checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 5000


def describe(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Not a regular readable file: {p}")
    digest = hashlib.sha256()
    size = 0
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    if p.stat().st_size != size:
        raise ValueError(f"File length changed during inspection: {p}")
    try:
        name = str(p.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        name = str(p.resolve())
    return {"path": name, "bytes": size, "sha256": digest.hexdigest()}


def inspect_layout(layout: dict, model: dict) -> dict:
    """Check a declared byte layout, not the truth of its semantic descriptions."""
    errors = []
    if layout.get("model_sha256") != model["sha256"]:
        errors.append("Layout model_sha256 does not match the measured file.")
    sections = layout.get("sections")
    if not isinstance(sections, list) or not sections:
        return {"status": "fail", "errors": errors + ["Nonempty sections are required."]}
    valid = []
    names = set()
    for section in sections:
        if not isinstance(section, dict):
            errors.append("Every section must be an object.")
            continue
        name, offset, length = (section.get(k) for k in ("name", "offset", "bytes"))
        if not isinstance(name, str) or not name or name in names:
            errors.append("Section names must be nonempty and unique.")
        else:
            names.add(name)
        if type(offset) is not int or type(length) is not int or offset < 0 or length <= 0:
            errors.append(f"Invalid byte range for section {name!r}.")
            continue
        valid.append(section)
    cursor = 0
    for section in sorted(valid, key=lambda row: row["offset"]):
        if section["offset"] != cursor:
            errors.append(f"Gap or overlap before section {section['name']!r}.")
        cursor = section["offset"] + section["bytes"]
        if cursor > model["bytes"]:
            errors.append(f"Section {section['name']!r} extends beyond the file.")
    if cursor != model["bytes"]:
        errors.append("Sections do not end at the actual file length.")
    return {"status": "fail" if errors else "pass", "errors": errors,
            "sections": sections, "declared_section_bytes": sum(s["bytes"] for s in valid),
            "scope": "Byte coverage only; codec semantics and embedded checksum still require inspection."}


def inspect(model_path: str | Path | None, *, layout: dict | None = None,
            runtime_files: list[str | Path] = (), environment_files: list[str | Path] = ()) -> dict:
    outside = {}
    for kind, paths in (("runtime_files", runtime_files), ("environment_files", environment_files)):
        unique = list(dict.fromkeys(str(Path(p).resolve()) for p in paths))
        measured = [describe(p) for p in unique]
        outside[kind] = {"files": measured, "measured_bytes": sum(r["bytes"] for r in measured),
                         "coverage": "Only explicitly supplied files; transitive dependency completeness is not certified."}
    result = {"schema_version": "1.0", "limit_bytes": LIMIT, "model": None,
              "byte_gate_pass": None, "layout_check": {"status": "not_supplied"},
              "outside_model_budget": outside,
              "embedded_checksum_check": "not_performed_by_generic_precheck",
              "runtime_dependency_audit": "not_performed_by_generic_precheck",
              "full_compliance_pass": None, "inference_performed": False,
              "accuracy_measured": False}
    if model_path is None:
        if layout is not None:
            raise ValueError("A layout cannot be checked without a model file.")
        result["status"] = "not_measured"
        return result
    p = Path(model_path)
    if p.is_symlink():
        raise ValueError("Supply the actual standalone model file, not a symbolic link.")
    if p.suffix != ".bin":
        raise ValueError("The v3 detector-loaded artifact must be a single .bin file.")
    result["model"] = describe(p)
    result["byte_gate_pass"] = 0 < result["model"]["bytes"] <= LIMIT
    if layout is not None:
        result["layout_check"] = inspect_layout(layout, result["model"])
    if not result["byte_gate_pass"]:
        result["status"] = "size_limit_failed"
        result["full_compliance_pass"] = False
    elif result["layout_check"]["status"] == "fail":
        result["status"] = "declared_layout_failed"
        result["full_compliance_pass"] = False
    else:
        result["status"] = "byte_gate_passed_complete_audit_pending"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--layout", type=Path, help="Audit-only JSON with model_sha256 and sections [{name,offset,bytes}].")
    parser.add_argument("--runtime-file", action="append", type=Path, default=[])
    parser.add_argument("--environment-file", action="append", type=Path, default=[])
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/v3/protocol.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol["size_budget"]["max_model_bytes"] != LIMIT:
        parser.error("The v3 strict boundary is 5000 bytes; other limits are not accepted.")
    if args.output and args.output.exists():
        parser.error("Refusing to overwrite an existing audit; choose a new output path.")
    try:
        report = inspect(args.model, layout=json.loads(args.layout.read_text()) if args.layout else None,
                         runtime_files=args.runtime_file, environment_files=args.environment_file)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    report["protocol"] = {**describe(args.protocol), "revision": protocol["revision"]}
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")
    return 2 if report["full_compliance_pass"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
