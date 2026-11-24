#!/usr/bin/env bash
# Parallel large-block copy of the synthetic-augmentation sqlite file to local disk
# (sqlite's 4 KiB page reads are ~0.4 MB/s on the network file system).
set -euo pipefail
src=/workspace/data/synthetic_augmentation/subformulae.sqlite
dst=/tmp/synth/subformulae.sqlite
size=$(stat -c %s "$src")
chunk=$((4096 * 1024 * 1024))
n=$(( (size + chunk - 1) / chunk ))
truncate -s "$size" "$dst.partial"
for i in $(seq 0 $((n - 1))); do
  dd if="$src" of="$dst.partial" bs=16M skip=$((i * 256)) seek=$((i * 256)) count=256 conv=notrunc status=none &
  if (( (i + 1) % 6 == 0 )); then wait; fi
done
wait
mv "$dst.partial" "$dst"
sha256sum "$dst"
