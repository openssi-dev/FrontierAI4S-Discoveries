#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: $0 RELEASED_PACKAGE ROLLOUTS STATIC_ANCHORS VACUUM_NPZ FIT_DIRECTORY" >&2
    exit 2
fi
method=$(cd "$(dirname "$0")" && pwd)
train="$method/train"
mkdir "$5"
python3 "$train/export.py" "$1" "$5/schedule.npz" --schedule-only
python3 "$train/train_flux.py" --data "$2" --vacuum "$4" --out "$5/flux"
python3 "$train/train_flux_residual.py" --data "$2" --anchors "$3" --vacuum "$4" \
    --flux-model "$5/flux/flux-model.npz" --schedule "$5/schedule.npz" --out "$5/residual"
python3 "$train/export.py" "$1" "$5/submission" --fit "$5"
