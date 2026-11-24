#!/usr/bin/env bash
# Development evaluation: evalsub.sh NAME INPUT_DIR CHECKPOINT [CHECKPOINT...]
set -euo pipefail
name="$1"; input="$2"; shift 2
cd /workspace/research
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src
mkdir -p "evals/$name"
args=(); for c in "$@"; do args+=(--checkpoint "$c"); done
/opt/glacier/bin/python allcond/pkg/infer.py "$input" "evals/$name" "${args[@]}" --workers "${EVAL_WORKERS:-10}" --save-predictions "evals/$name/pred" > "logs/eval-$name.log" 2>&1
query=(); if [ "$input" != validation-input ]; then query=(--query-input "$input"); fi
/opt/glacier/bin/python /workspace/evaluation/score.py --input-root /workspace/data --rankings "evals/$name/rankings.jsonl" "${query[@]}" --output "evals/$name/report-ind.json" > /dev/null
/opt/glacier/bin/python allcond/rerank.py "$input" "evals/$name/pred" "evals/$name/rankings-agg1.jsonl" --weight 1.0
/opt/glacier/bin/python /workspace/evaluation/score.py --input-root /workspace/data --rankings "evals/$name/rankings-agg1.jsonl" "${query[@]}" --output "evals/$name/report-agg1.json" > /dev/null
python3 allcond/analysis/show.py "evals/$name/report-ind.json" "evals/$name/report-agg1.json" > "evals/$name/summary.txt"
/opt/glacier/bin/python allcond/analysis/errors.py "$input" "evals/$name/pred" >> "evals/$name/summary.txt" 2>&1
echo done > "evals/$name/DONE"
