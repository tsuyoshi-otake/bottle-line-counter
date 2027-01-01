#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Size and integer-instruction checks for ESP32-S3/P4 inference objects.

Count all allocated initialized sections *before* linker relaxation, including
literal pools, rules and initialized data. Charge each section separately up
to at least a 4-byte boundary. Uninitialized working state, the OS, and the
measurement harness are separate. Optionally cross-check an ESP-IDF link map.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

LIMIT = 5000
# An explicit allowlist keeps arithmetic support routines (including soft
# float) and any external model tables from escaping the budget unnoticed.
EXTERNAL = {
    "memcpy", "memmove", "memset", "memcmp",
    "xTaskCreatePinnedToCore", "xTaskGetCurrentTaskHandle", "xTaskGenericNotify",
    "ulTaskGenericNotifyTake", "xTaskGenericNotifyWait", "vTaskDelete",
}
SECTION = re.compile(
    r"^\s*\d+\s+(\S+)\s+([\da-f]+)\s+[\da-f]+\s+[\da-f]+\s+[\da-f]+\s+2\*\*(\d+)\s*\n[ \t]+([^\n]+)",
    re.MULTILINE,
)
INSN = re.compile(r"^\s*[\da-f]+:\s*(\S+)")
XTENSA_FP = re.compile(r"^(?:[ls][sd][ix]u?|[rw]fr|[rw]ur\.f(?:cr|sr))$|\.[sd]$")


def tool(prefix, command, *args):
    return subprocess.check_output(
        [prefix + command, *args], text=True, env={**os.environ, "LC_ALL": "C"}
    )


def align(size, boundary):
    return (size + boundary - 1) // boundary * boundary


def sections(prefix, obj):
    table = tool(prefix, "objdump", "-h", obj)
    if "elf32-xtensa-le" in table:
        arch = "xtensa"
    elif "elf32-littleriscv" in table:
        arch = "riscv32"
    else:
        raise ValueError(f"Unsupported object format in {obj}")
    rows = []
    for name, length, exponent, flags in SECTION.findall(table):
        size = int(length, 16)
        if not size or "ALLOC" not in flags:
            continue
        boundary = max(4, 1 << int(exponent))
        if "CONTENTS" not in flags:
            kind = "bss"
        elif ".literal" in name:
            kind = "literal"
        elif "CODE" in flags:
            kind = "code"
        else:
            kind = "rodata" if "READONLY" in flags else "data"
        rows.append(dict(section=name, kind=kind, bytes=size,
                         padded=align(size, boundary), alignment=boundary))

    # Independent totals from the toolchain, including all constant sections.
    text, data, bss = map(int, tool(prefix, "size", "-B", "-d", obj).splitlines()[-1].split()[:3])
    if (sum(s["bytes"] for s in rows if s["kind"] != "bss") != text + data
            or sum(s["bytes"] for s in rows if s["kind"] == "bss") != bss):
        raise ValueError(f"objdump and size disagree for {obj}")
    return rows, arch


def instructions(prefix, obj, arch, code_sections):
    current = None
    floating = Counter()
    seen = set()
    for line in tool(prefix, "objdump", "-d", "--no-show-raw-insn", obj).splitlines():
        if line.startswith("Disassembly of section "):
            current = line.split()[-1].rstrip(":")
        m = INSN.match(line)
        if current not in code_sections or not m:
            continue
        op = m[1].lower()
        if op.startswith("."):
            continue  # Xtensa emits .byte for alignment padding.
        seen.add(current)
        if arch == "xtensa":
            is_fp = XTENSA_FP.search(op)
        else:
            is_fp = (op.removeprefix("c.").startswith("f") and not op.startswith("fence")) or op.startswith("vf")
        if is_fp:
            floating[op] += 1
    if seen != code_sections:
        raise ValueError(f"Missing disassembly of {sorted(code_sections - seen)} in {obj}")
    return dict(sorted(floating.items()))


def linked_size(path, objects):
    """Record the ESP-IDF GNU ld contributions for the same initialized sections."""
    body = path.read_text().split("Linker script and memory map", 1)[-1]
    entry = re.compile(
        r"^ (\.\S+)\s+(0x[0-9a-f]+)\s+(0x[0-9a-f]+)\s+\S+\.a\(([^)]+)\)\s*$",
        re.MULTILINE,
    )
    sections = {(o["file"], s["section"]): s for o in objects
                for s in o["sections"] if s["kind"] != "bss"}
    matched = set()
    total = 0
    for section, address, length, obj in entry.findall(body):
        key = obj, section
        if key in sections and int(address, 16):
            total += align(int(length, 16), sections[key]["alignment"])
            matched.add(obj)
    missing = {name for name, _ in sections} - matched
    if missing:
        raise ValueError(f"Object names absent from link map: {sorted(missing)}")
    return total


def measure(args):
    objects = []
    imports, exports = set(), set()
    sizes = Counter()
    padding = 0
    for obj in args.objects:
        rows, arch = sections(args.prefix, obj)
        code = {s["section"] for s in rows if s["kind"] == "code"}
        fp = instructions(args.prefix, obj, arch, code)
        for line in tool(args.prefix, "nm", "-g", "-P", obj).splitlines():
            name, kind = line.split()[:2]
            (imports if kind in {"U", "w", "v"} else exports).add(name)
        for row in rows:
            sizes[row["kind"]] += row["bytes"]
            if row["kind"] != "bss":
                padding += row["padded"] - row["bytes"]
        objects.append(dict(file=obj.name, arch=arch, sections=rows, floating_instructions=fp))

    if not sizes["code"] or len({obj["arch"] for obj in objects}) != 1:
        raise ValueError("Expected machine code for one target architecture")
    raw = sum(sizes.values()) - sizes["bss"]
    external = imports - exports
    forbidden = sorted(external - EXTERNAL)
    linked = linked_size(args.map, objects) if args.map else None
    charge = max(raw + padding, linked or 0)
    integer_only = not forbidden and not any(obj["floating_instructions"] for obj in objects)
    result = dict(
        target=objects[0]["arch"], limit_bytes=LIMIT, flash_bytes=charge,
        remaining_bytes=LIMIT - charge, raw_flash_bytes=raw, alignment_bytes=padding,
        linked_padded_bytes=linked, bss_bytes=sizes["bss"], section_bytes=dict(sizes),
        undefined_symbols=sorted(external), forbidden_symbols=forbidden,
        integer_only=integer_only, passed=integer_only and charge <= LIMIT,
        scope="Pre-link ALLOC+CONTENTS. Round each up to max(4, ELF alignment). "
              "Use the larger of this and the optional padded map contributions. "
              "BSS, stacks, external runtime and instrumentation are separate.",
        objects=objects,
    )
    if args.source:
        result["source_files"] = [
            dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in args.source
        ]
        result["source_bytes"] = sum(s["bytes"] for s in result["source_files"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", type=Path, nargs="+")
    parser.add_argument("--prefix", required=True, help="xtensa-esp-elf- or riscv32-esp-elf-")
    parser.add_argument("--source", type=Path, action="append", help="Raw source file, repeat per file")
    parser.add_argument("--map", type=Path, help="Optional GNU ld map from the same build")
    parser.add_argument("--out", type=Path, help="Detailed JSON report (default stdout)")
    data = parser.parse_args()
    report = measure(data)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if data.out:
        data.out.write_text(payload)
        print(json.dumps({k: v for k, v in report.items() if k not in {"objects", "scope", "source_files"}}))
    else:
        print(payload, end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
