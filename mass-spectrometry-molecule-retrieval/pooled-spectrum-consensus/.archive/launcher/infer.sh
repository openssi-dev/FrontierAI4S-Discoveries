#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for candidate in python3 "${MASSSPECGYM_GLACIER_PYTHON:-/opt/glacier/bin/python}" /opt/conda/bin/python3; do
  if command -v "$candidate" >/dev/null 2>&1; then exec "$candidate" "$root/dispatch.py" "$@"; fi
done
echo "infer.sh: no Python interpreter found" >&2
exit 1
