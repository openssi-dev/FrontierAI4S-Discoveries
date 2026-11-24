#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 PACKAGE OUTPUT_DIRECTORY [additional verifier arguments]" >&2
    exit 2
fi
verifier=${TOKAMAK_VERIFIER:-/workspace/evaluation/harbor_verify.py}
[[ -f "$verifier" ]] || { echo "Set TOKAMAK_VERIFIER inside the Tokamak benchmark environment." >&2; exit 2; }
package=$1
output=$2
shift 2
exec python3 "$verifier" --submission "$package" --output "$output" "$@"
