#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: $0 EQUILIBRIA OUTPUT_PACKAGE DELAY0_NPZ DELAY1_NPZ DELAY2_NPZ" >&2
    exit 2
fi
method=$(cd "$(dirname "$0")" && pwd)
train="$method/train"
data=$1
output=$2
mkdir "$output"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$method"/submission/{*.py,infer.sh,candidate.json} "$output/"
python3 "$train/fluxmap2.py" fit --data "$data" --seeds 9101-9160 --out "$work/moments.npz"
python3 "$train/jac.py" --data "$data" --out "$work/jacobians.npz" --workers "${FIT_WORKERS:-8}"
python3 "$train/fit_target_map.py" "$data" "$work/targets.npz"
python3 "$train/build_v2.py" --stacked "$work/moments.npz" --jac "$work/jacobians.npz" \
    --tgt "$work/targets.npz" --rank 64 --out "$output/model.npz"
python3 "$train/design_observers.py" "$output/model.npz" "$output/lq.npz" "$3" "$4" "$5"
