#!/usr/bin/env bash
# after_b4s.sh (E52)
# Wait for run B4s (from scratch with the synthetic auxiliary term, seed 4) to finish, simulate the
# full validation fold with its 20k and 30k EMA checkpoints in one pass, split the members, score
# each member alone under the released matched rule, then score member sets with B4s inside the
# released rule (five-member forward set of generation-z3hoccsj + inverse + library branch):
#   6M-B4s-30k   released five + B4s 30k
#   7M-B4s       released five + B4s 20k + B4s 30k
#   5M-seeds     B 30k, B2 30k, S2 30k, B4s 20k, B4s 30k   (the two stock 20k snapshots replaced)
#   5M-B4s-swap  B4s 30k, B 30k, B2 20k, B2 30k, S2 30k    (B 20k replaced)
set -uo pipefail
cd /workspace/research
run=runs/B4s-all-b32-seed4-synth
until [ -f $run/checkpoints/step-0030000-ema.ckpt ] && grep -q '"step": 30000' $run/validation.jsonl 2>/dev/null; do sleep 30; done
n=0
while ps -eo cmd | grep -q '[B]4s-all-b32-seed4-synth --subset'; do sleep 10; n=$((n + 1)); [ $n -ge 30 ] && break; done
echo "B4s finished at $(date -u)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src
py=/opt/glacier/bin/python
pair=evals/B4s-20k30k-full
if [ ! -f $pair/DONE ]; then
  mkdir -p $pair
  taskset -c 0-15 $py allcond/pkg/infer.py validation-input $pair \
    --checkpoint $run/checkpoints/step-0020000-ema.ckpt --checkpoint $run/checkpoints/step-0030000-ema.ckpt \
    --workers 14 --save-predictions $pair/pred > logs/eval-B4s-20k30k-full.log 2>&1 || { echo "simulation failed"; exit 1; }
  echo done > $pair/DONE
fi
echo "simulated B4s 20k+30k at $(date -u)"
export OMP_NUM_THREADS=6
cores=0-15
index=0
for name in B4s-20k-full B4s-30k-full; do
  if [ ! -f evals/$name/pred/done.npy ]; then
    taskset -c $cores $py allcond/analysis/stack_members.py evals/$name/pred $pair/pred:$index
  fi
  index=$((index + 1))
  taskset -c $cores $py allcond/analysis/scorelab.py validation-input evals/$name/pred allcond/analysis/variants/v7.json > logs/scorelab-v7-$name.log 2>&1
  taskset -c $cores $py allcond/analysis/ensemble_mean.py validation-input evals/$name/pred evals/anchor2/$name-matched.pkl > logs/matched-$name.log 2>&1
  echo "scored $name at $(date -u)"
done
A=evals/anchor
P() { echo evals/$1-full/pred; }
V() { echo evals/$1-full/pred/scorelab-v7.pkl; }
compose() {  # NAME BINNED_LIST MEMBER...
  local name=$1 binned=$2; shift 2
  taskset -c $cores $py allcond/analysis/stack_members.py evals/stack/$name "$@"
  taskset -c $cores $py allcond/analysis/ensemble_mean.py validation-input evals/stack/$name evals/anchor2/$name-ensmean.pkl \
    --binned $binned > logs/ensemble-mean-$name.log 2>&1
  [ "${KEEP:-}" = "$name" ] || rm -f evals/stack/$name/masses.npy evals/stack/$name/intens.npy
  echo "$name scored at $(date -u)"
}
FIVE=$A/B20k-v1.pkl,$A/B30k-v1.pkl,$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl,$(V S2-30k)
compose 6M-B4s-30k $FIVE,$(V B4s-30k) evals/stack/5M-S2-30k $(P B4s-30k)
compose 7M-B4s $FIVE,$(V B4s-20k),$(V B4s-30k) evals/stack/5M-S2-30k $(P B4s-20k) $(P B4s-30k)
compose 5M-seeds $A/B30k-v1.pkl,$A/B2-30k-v1.pkl,$(V S2-30k),$(V B4s-20k),$(V B4s-30k) \
  $(P B30k) $(P B2-30k) $(P S2-30k) $(P B4s-20k) $(P B4s-30k)
compose 5M-B4s-swap $(V B4s-30k),$A/B30k-v1.pkl,$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl,$(V S2-30k) \
  $(P B4s-30k) $(P B30k) $(P B2-20k) $(P B2-30k) $(P S2-30k)
E=evals/anchor2
for name in 6M-B4s-30k 7M-B4s 5M-seeds 5M-B4s-swap; do
  taskset -c $cores $py allcond/analysis/knn_branch.py evaluate evals/knn/neigh-pkg.npz --inclusive --ks 20 --powers 6 \
    --modes debias --fuse sum:20:6:debias --weights 0/0 --forward $E/$name-ensmean.pkl \
    --reference-forward $E/5M-S2-30k-ensmean.pkl --base-knn evals/knn/knn-pkg-sum-20-6-debias-inclusive.pkl=0/0.4 \
    > logs/release-rule-$name.log 2>&1
  echo "release rule with $name at $(date -u)"
done
echo finished at $(date -u)
