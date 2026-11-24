#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 MP20_DIRECTORY RUN_DIRECTORY [trainer options]" >&2
    exit 2
fi
method=$(cd "$(dirname "$0")" && pwd)
data=$1
run=$2
shift 2
mkdir -p "$run"
export PYTHONPATH="$method/submission${PYTHONPATH:+:$PYTHONPATH}"
python3 "$method/train/prep.py" --csv "$data/train.csv" --out "$run/train.pkl" --jobs "${PREP_JOBS:-8}"
python3 "$method/train/prep.py" --csv "$data/val.csv" --out "$run/val.pkl" --jobs "${PREP_JOBS:-8}"
exec python3 "$method/train/train.py" --train "$run/train.pkl" --val "$run/val.pkl" \
    --train-csv "$data/train.csv" --val-csv "$data/val.csv" --out "$run" \
    --d-model 512 --n-layer 12 --n-head 8 --dropout 0.3 --lr 4e-4 --wd 0.05 \
    --bs 256 --epochs 40 --elem-feat 1 --ema 0.999 "$@"
