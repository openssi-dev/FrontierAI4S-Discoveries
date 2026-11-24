#!/usr/bin/env bash
# infer.sh INPUT_DIR OUTPUT_DIR  -> OUTPUT_DIR/predictions.parquet
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
unset MKL_THREADING_LAYER || true
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
if ! python3 "$HERE/src/infer.py" --input "$1" --output "$2" --package "$HERE"; then
    # the process died (e.g. inside the GPU libraries): the same network once more with the GPU hidden;
    # a failure that has nothing to do with the device fails again and the script exits non-zero
    echo "infer.sh: first attempt failed; repeating with the GPU hidden" >&2
    CUDA_VISIBLE_DEVICES= python3 "$HERE/src/infer.py" --input "$1" --output "$2" --package "$HERE" --device cpu
fi
