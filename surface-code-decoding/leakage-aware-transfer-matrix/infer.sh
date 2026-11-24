#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -ne 2 ]; then echo "usage: infer.sh INPUT_ROOT OUTPUT_ROOT" >&2; exit 2; fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_CPP_MIN_LOG_LEVEL=3
exec "${QEC_PYTHON:-python}" -m tmdec.infer --submission "$ROOT" --input "$1" --output "$2"
