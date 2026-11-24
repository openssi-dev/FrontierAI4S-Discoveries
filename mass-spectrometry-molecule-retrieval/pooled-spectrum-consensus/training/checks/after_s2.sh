#!/usr/bin/env bash
# after_s2.sh
# Wait for fork S2 (synthetic auxiliary term, run B step 20,000 -> 30,000) to finish, then simulate
# the full validation fold with its 25k and 30k EMA checkpoints in one pass, split the members,
# cache the binned view and score each member alone under the released matched rule. The paired
# comparison is S2 30k against run B 30k (same seed, same real-data order).
# Third member of the pass: the weight average of run B's 20k/25k/30k EMA snapshots (E46 side study).
set -uo pipefail
cd /workspace/research
run=runs/S2-B20k-synth
until [ -f $run/checkpoints/step-0030000-ema.ckpt ] && grep -q '"step": 30000' $run/validation.jsonl 2>/dev/null; do sleep 30; done
n=0
while ps -eo cmd | grep -q '[S]2-B20k-synth --subset'; do sleep 10; n=$((n + 1)); [ $n -ge 30 ] && break; done
echo "S2 finished at $(date -u)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src
py=/opt/glacier/bin/python
pair=evals/S2-25k30k-full
if [ ! -f $pair/DONE ]; then
  mkdir -p $pair
  taskset -c 0-15 $py allcond/pkg/infer.py validation-input $pair \
    --checkpoint $run/checkpoints/step-0025000-ema.ckpt --checkpoint $run/checkpoints/step-0030000-ema.ckpt \
    --checkpoint soups/B-avg-20k+25k+30k.ckpt \
    --workers 14 --save-predictions $pair/pred > logs/eval-S2-25k30k-full.log 2>&1 || { echo "simulation failed"; exit 1; }
  echo done > $pair/DONE
fi
echo "simulated S2 25k+30k and the run-B weight average at $(date -u)"
export OMP_NUM_THREADS=6
index=0
for name in S2-25k-full S2-30k-full soupB3-full; do
  if [ ! -f evals/$name/pred/done.npy ]; then
    taskset -c 16-21 $py allcond/analysis/stack_members.py evals/$name/pred $pair/pred:$index
  fi
  index=$((index + 1))
  taskset -c 16-21 $py allcond/analysis/scorelab.py validation-input evals/$name/pred allcond/analysis/variants/v7.json > logs/scorelab-v7-$name.log 2>&1
  taskset -c 16-21 $py allcond/analysis/ensemble_mean.py validation-input evals/$name/pred evals/anchor2/$name-matched.pkl > logs/matched-$name.log 2>&1
  echo "scored $name at $(date -u)"
done
echo finished at $(date -u)
