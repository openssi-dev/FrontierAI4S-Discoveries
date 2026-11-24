#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 PACKAGE REQUEST_DIRECTORY OUTPUT_DIRECTORY" >&2
    exit 2
fi
score=${CRYSTAL_SCORE:-/workspace/evaluation/score.sh}
[[ -f "$score" ]] || { echo "Set CRYSTAL_SCORE inside the CrystalGen benchmark environment." >&2; exit 2; }
mkdir -p "$3"
bash "$1/generate.sh" "$2" "$3/generated"
exec bash "$score" "$2" "$3/generated" "$3/score"
