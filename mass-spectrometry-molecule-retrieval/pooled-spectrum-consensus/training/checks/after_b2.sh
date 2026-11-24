#!/usr/bin/env bash
# Wait for run B2's 30k EMA checkpoint, stop the trainer (explicit PID), evaluate 30k and 20k on the
# full validation fold and cache the released scoring view. after_b2.sh TRAINER_PID
set -uo pipefail
pid="$1"
cd /workspace/research
run=runs/B2-all-b32-seed2
until [ -f $run/checkpoints/step-0030000-ema.ckpt ]; do
  kill -0 "$pid" 2>/dev/null || { echo "trainer $pid is gone before 30k" ; exit 1; }
  sleep 20
done
sleep 30
kill "$pid"; sleep 10; kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
echo "stopped trainer at $(date -u)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src
for step in 30 20; do
  name=B2-${step}k-full
  if [ ! -f evals/$name/DONE ]; then
    EVAL_WORKERS=12 taskset -c 0-15 bash allcond/evalsub.sh $name validation-input $run/checkpoints/step-00${step}000-ema.ckpt
  fi
  OMP_NUM_THREADS=6 taskset -c 0-7 /opt/glacier/bin/python allcond/analysis/scorelab.py validation-input evals/$name/pred allcond/analysis/variants/v7.json > logs/scorelab-v7-$name.log 2>&1
  echo "evaluated $name at $(date -u)"
done
echo finished
