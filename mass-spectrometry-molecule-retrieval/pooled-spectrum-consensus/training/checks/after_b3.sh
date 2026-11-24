#!/usr/bin/env bash
# after_b3.sh TRAINER_PID
# Wait for run B3 (dropout 0.2, seed 3) to finish at 30k, start fork S2 (synthetic auxiliary term
# from run B's 20k state) on cores 0-7, and evaluate B3's 20k and 30k EMA checkpoints on the full
# validation fold in one pass (shared featurization) on cores 8-21. Then split the two members,
# cache the binned view, score every member alone under the released matched rule, and build the
# six-member stack with the distance of the mean prediction.
set -uo pipefail
pid="$1"
cd /workspace/research
run=runs/B3-all-b32-seed3-drop02
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
[ -f $run/checkpoints/step-0030000-ema.ckpt ] || { echo "trainer $pid ended without a 30k checkpoint"; exit 1; }
echo "B3 finished at $(date -u)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src
py=/opt/glacier/bin/python

if [ ! -d runs/S2-B20k-synth ]; then
  (cd allcond && nohup setsid taskset -c 0-7 $py train.py --data-root /workspace/research/prep_all \
     --work-dir /workspace/research/runs/S2-B20k-synth --subset all --max-steps 30000 --validate-every 5000 \
     --checkpoint-every 5000 --workers 5 --seed 1 --fork /workspace/research/forks/B-step0020000-resume.ckpt \
     --synth /workspace/research/synth >> /workspace/research/logs/S2-B20k-synth.log 2>&1 &)
  echo "started S2 at $(date -u)"
fi

pair=evals/B3-20k30k-full
if [ ! -f $pair/DONE ]; then
  mkdir -p $pair
  taskset -c 8-21 $py allcond/pkg/infer.py validation-input $pair \
    --checkpoint $run/checkpoints/step-0020000-ema.ckpt --checkpoint $run/checkpoints/step-0030000-ema.ckpt \
    --workers 13 --save-predictions $pair/pred > logs/eval-B3-20k30k-full.log 2>&1 || { echo "simulation failed"; exit 1; }
  echo done > $pair/DONE
fi
echo "simulated B3 20k+30k at $(date -u)"

export OMP_NUM_THREADS=6
index=0
for step in 20 30; do
  name=B3-${step}k-full
  if [ ! -f evals/$name/pred/done.npy ]; then
    taskset -c 16-21 $py allcond/analysis/stack_members.py evals/$name/pred $pair/pred:$index
  fi
  index=$((index + 1))
  taskset -c 16-21 $py allcond/analysis/scorelab.py validation-input evals/$name/pred allcond/analysis/variants/v7.json > logs/scorelab-v7-$name.log 2>&1
  echo "binned view of $name at $(date -u)"
done
# every member alone under the released matched rule (M = 1: meanD == Dmean)
for name in B20k B30k B2-20k B2-30k B3-20k B3-30k; do
  taskset -c 16-21 $py allcond/analysis/ensemble_mean.py validation-input evals/$name-full/pred evals/anchor2/$name-matched.pkl > logs/matched-$name.log 2>&1
done
echo "single-member matched scores at $(date -u)"
taskset -c 16-21 $py allcond/analysis/stack_members.py evals/stack/6M evals/stack/4M evals/B3-20k-full/pred evals/B3-30k-full/pred
taskset -c 16-21 $py allcond/analysis/ensemble_mean.py validation-input evals/stack/6M evals/anchor2/6M-ensmean.pkl \
  --binned evals/anchor/B20k-v1.pkl,evals/anchor/B30k-v1.pkl,evals/anchor/B2-20k-v1.pkl,evals/anchor/B2-30k-v1.pkl,evals/B3-20k-full/pred/scorelab-v7.pkl,evals/B3-30k-full/pred/scorelab-v7.pkl \
  > logs/ensemble-mean-6M.log 2>&1
echo "six-member stack scored at $(date -u)"
INV="evals/I1/inv-50k.pkl:pooled+evals/I3/inv-30k.pkl:pooled+evals/I3/inv-100k.pkl:pooled"
taskset -c 16-21 $py allcond/analysis/big_pools.py "$INV" "4Mp:ENS=evals/anchor2/4M-ensmean.pkl:Dmean:1" \
  "6Mp:ENS=evals/anchor2/6M-ensmean.pkl:Dmean:1" --reference 4Mp > logs/big-pools-6M.log 2>&1
echo finished at $(date -u)
