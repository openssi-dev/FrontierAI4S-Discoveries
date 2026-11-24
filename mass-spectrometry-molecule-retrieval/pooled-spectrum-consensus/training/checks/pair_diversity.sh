#!/usr/bin/env bash
# pair_diversity.sh - same-run snapshot pairs versus independent-seed pairs (forward only, saved
# simulations): which kind of second member helps the distance of the mean prediction more?
set -uo pipefail
cd /workspace/research
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src OMP_NUM_THREADS=6
py=/opt/glacier/bin/python
run() {  # NAME MEMBER MEMBER
  name="$1"; shift
  dirs=(); for m in "$@"; do dirs+=("evals/$m-full/pred"); done
  taskset -c 16-21 $py allcond/analysis/stack_members.py evals/stack/$name "${dirs[@]}"
  taskset -c 16-21 $py allcond/analysis/ensemble_mean.py validation-input evals/stack/$name evals/anchor2/$name-ensmean.pkl > logs/ensemble-mean-$name.log 2>&1
  rm -f evals/stack/$name/masses.npy evals/stack/$name/intens.npy
  echo "$name done at $(date -u)"
}
run 2M-same-B B20k B30k
run 2M-same-B2 B2-20k B2-30k
run 2M-seeds-30k B30k B2-30k
run 2M-seeds-20k B20k B2-20k
run 2M-cross B20k B2-30k
echo finished
