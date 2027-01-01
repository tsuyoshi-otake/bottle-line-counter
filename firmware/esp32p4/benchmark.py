"""Run ESP Emulator locally. Measures the emulator process separately from guest timers."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def run(target: Path, order: str) -> None:
    binary = shutil.which("esp-emu")
    if not binary:
        raise SystemExit("Install Espressif esp-emu and add it to PATH.")
    version = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT,
                                      text=True).strip().splitlines()[-1]
    images = {i: ROOT / "build" / f"replay-{i}.bin" for i in (1, 2)}
    small_image = images[1].read_bytes()
    large_image = images[2].read_bytes()
    if (len(small_image) != 32 * 1024**2 or small_image[:-4] != large_image[:-4]
            or int.from_bytes(small_image[-4:], "little") != 1
            or int.from_bytes(large_image[-4:], "little") != 2):
        raise ValueError("Images must differ only by their final worker-count word.")
    del small_image, large_image
    target.mkdir(parents=True, exist_ok=False)
    meta = dict(emulator_version=version, emulator_sha256=digest(Path(binary)),
                host_cpu=cpu_name(), host_os=platform.system(), host_arch=platform.machine(),
                order=order, workers_meaning="CNN execution workers. Both runs boot the dual-core P4.",
                host_scope="Linux perf_counter_ns around the emulator process, including boot, UART and exit.",
                app_sha256=digest(ROOT / "build/bottle_p4.bin"),
                app_bytes=(ROOT / "build/bottle_p4.bin").stat().st_size,
                source_tensor_sha256=digest(ROOT / "frames.bin"),
                model_sha256=digest(ROOT / "main/dense4.bin"),
                runs=[])
    for seq, workers in enumerate(map(int, order), start=1):
        log = target / f"run-{seq:02}-{workers}core.txt"
        command = ["esp-emu", "--chip", "esp32p4", "--firmware",
                   str(images[workers].relative_to(ROOT)), "--psram-size", "32M",
                   "--timeout", "3600s", "--exit-on", "P4_RUN_FINISHED",
                   "--fail-text", "Rebooting..."]
        print(f"Run {seq}/{len(order)}: {workers} worker(s)", flush=True)
        with log.open("wb") as output:
            start = time.perf_counter_ns()
            process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
            _, status, usage = os.wait4(process.pid, 0)
            elapsed_ns = time.perf_counter_ns() - start
            process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode or "P4_RUN_FINISHED" not in log.read_text():
            raise RuntimeError(f"Run interrupted. Inspect {log} (exit {process.returncode})")
        meta["runs"].append(dict(sequence=seq, workers=workers, log=log.name,
                                 command=command, image_sha256=digest(images[workers]),
                                 log_sha256=digest(log), host_wall_ns=elapsed_ns,
                                 user_s=usage.ru_utime, system_s=usage.ru_stime,
                                 host_peak_rss_kib=usage.ru_maxrss))
        (target / "runs.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{log.name}: elapsed {elapsed_ns / 1e9:.3f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "local-results")
    ap.add_argument("--order", default="1221", help="1 = serial, 2 = dual. Default ABBA.")
    args = ap.parse_args()
    if platform.system() != "Linux":
        ap.error("This measurement script records Linux wait4 peak RSS in KiB.")
    if not args.order or set(args.order) - {"1", "2"}:
        ap.error("Order must contain only 1 and 2.")
    run(args.out, args.order)
