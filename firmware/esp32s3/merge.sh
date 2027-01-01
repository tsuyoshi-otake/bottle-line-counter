#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# All bytes except the last 32-bit scheduling selector are identical.
for workers in 1 2; do
  python -c 'import struct,sys; sys.stdout.buffer.write(struct.pack("<I",int(sys.argv[1])))' "$workers" > build/workers.bin
  esptool --chip esp32s3 merge-bin --output "build/replay-$workers.bin" --flash-size 32MB \
    0x0000 build/bootloader/bootloader.bin \
    0x8000 build/partition_table/partition-table.bin \
    0x10000 build/bottle_s3.bin 0x100000 frames.bin 0x1fffffc build/workers.bin
done
cmp -n 33554428 build/replay-1.bin build/replay-2.bin
