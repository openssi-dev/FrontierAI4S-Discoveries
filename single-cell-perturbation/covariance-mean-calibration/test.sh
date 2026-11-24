#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 PACKAGE INPUT_DIRECTORY" >&2
    exit 2
fi
checker=${CELL_CHECKER:-/workspace/evaluation/check_submission.py}
[[ -f "$checker" ]] || { echo "Set CELL_CHECKER to the benchmark's check_submission.py." >&2; exit 2; }
exec python3 "$checker" --package "$1" --input "$2"
