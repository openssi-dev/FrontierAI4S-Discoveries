#!/usr/bin/env bash
# Relocated read-only replay of a built package.
#   replay.sh BUILD_DIR INPUT_ROOT TAG [CPUSET]
# Copies BUILD_DIR to /tmp/reloc-TAG/pkg (read-only), runs its infer.sh with an empty
# environment (no MPS pipe, no GLACIER_SOURCE, HOME=/nonexistent) on CPUSET, writes
# /tmp/reloc-TAG/out, and checks: exit status, file hashes of the copy unchanged, no file
# added to the copy, no inference process left behind.
set -uo pipefail
build="$1"; input="$2"; tag="$3"; cpus="${4:-0-15}"
root="/tmp/reloc-$tag"
chmod -R u+w "$root" 2>/dev/null; rm -rf "$root"; mkdir -p "$root"
cp -r "$build" "$root/pkg"
chmod -R a-w "$root/pkg"
(cd "$root/pkg" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$root/before.sha256"
/opt/glacier/bin/python /workspace/research/allcond/checks/measure.py \
  env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/nonexistent taskset -c "$cpus" \
  bash "$root/pkg/infer.sh" "$input" "$root/out"
code=$?
(cd "$root/pkg" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$root/after.sha256"
if cmp -s "$root/before.sha256" "$root/after.sha256"; then same=true; else same=false; fi
left=$(ps -eo pid,cmd | grep -c "[r]eloc-$tag/pkg/infer")
echo "{\"event\": \"replay_checked\", \"exit_code\": $code, \"package_files\": $(wc -l < "$root/before.sha256"), \"package_unchanged\": $same, \"processes_left\": $left, \"rankings\": $(wc -l < "$root/out/rankings.jsonl" 2>/dev/null || echo 0)}"
exit $code
