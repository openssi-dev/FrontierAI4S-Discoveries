#!/usr/bin/env bash
# basal + targets -> predictions for one context.  Usage: bash infer.sh INPUT_ROOT OUTPUT_ROOT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
# no transparent-huge-page requests from numpy (stalls in memory compaction on fragmented hosts; see README)
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
# [v15.1] start of the invocation, for the wall-clock guard of vcz/pipeline.py
export VCZ_T0=${VCZ_T0:-$(date +%s)}
rc=0
python "$here/predict.py" "$1" "$2" || rc=$?
if [ "$rc" -ne 0 ]; then
  # [v15.1] one retry without the GPU (a CUDA error, a card with too little free memory); see README
  echo "[vcz] first attempt failed with exit code $rc: one retry without the GPU" >&2
  rc=0
  CUDA_VISIBLE_DEVICES="" python "$here/predict.py" "$1" "$2" || rc=$?
fi
exit "$rc"
