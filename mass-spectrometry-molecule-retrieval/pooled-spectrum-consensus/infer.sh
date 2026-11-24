#!/usr/bin/env bash
set -euo pipefail
package_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch MPLCONFIGDIR="$scratch/mpl" NUMBA_CACHE_DIR="$scratch/numba"
if [ ! -w "${HOME:-/nonexistent}" ]; then export HOME="$scratch"; fi
"${MASSSPECGYM_GLACIER_PYTHON:-/opt/glacier/bin/python}" "$package_root/infer.py" "$@"
