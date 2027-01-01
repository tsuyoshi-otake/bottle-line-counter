#!/usr/bin/env bash
# Build for the already activated ESP-IDF target. Inputs are strictly hashed.
set -euo pipefail
cd "$(dirname "$0")"
chip=${1:?usage: bash build.sh s3|p4 [path-to-frames.bin]}
case "$chip" in
 s3) prefix=xtensa-esp32s3-elf-; boot=0 ;;
 p4) prefix=riscv32-esp-elf-; boot=0x2000 ;;
 *) exit 2 ;;
esac
frames=${2:-../esp32$chip/frames.bin}
echo "313b1bad7b1d8254fbd19329f74b148ecb35dec8934b3490833fe3e4f16d6657  $frames" | sha256sum -c -
b=build-$chip
mkdir -p "$b"
idf.py -B "$b" -DIDF_TARGET="esp32$chip" -DSDKCONFIG="$PWD/$b/sdkconfig" \
  -DSDKCONFIG_DEFAULTS="$PWD/../esp32$chip/sdkconfig.defaults" build
objects="$b/esp-idf/main/CMakeFiles/__idf_main.dir/__"
python audit.py --prefix "$prefix" --map "$b/bottle_hl.map" \
  --source core.c --source scheduler.c --source core.h --source rules.h \
  --out "$b/size.json" "$objects/core.c.obj" "$objects/scheduler.c.obj"
for n in 1 2; do
  python -c "import sys;sys.stdout.buffer.write(($n).to_bytes(4,'little'))" > "$b/workers.bin"
  esptool --chip "esp32$chip" merge-bin --output "$b/replay-$n.bin" --flash-size 32MB \
    "$boot" "$b/bootloader/bootloader.bin" 0x8000 "$b/partition_table/partition-table.bin" \
    0x10000 "$b/bottle_hl.bin" 0x100000 "$frames" 0x1fffffc "$b/workers.bin"
done
cmp -n 33554428 "$b/replay-1.bin" "$b/replay-2.bin"
