#!/usr/bin/env bash
# s2_compositions.sh - forward member sets with the synthetic-auxiliary fork S2 (E47): distance of
# the mean prediction, forward only and in the released fused rule, against the released four
# members. Waits for after_s2.sh (single-member scores of S2 25k / 30k and the weight average).
#   4M-S2swap   B 20k, S2 30k, B2 20k, B2 30k      (run B 30k replaced by its synthetic-term twin)
#   5M-S2-30k   released four + S2 30k
#   6M-S2       released four + S2 25k + S2 30k
#   4M-soup     weight average of run B 20k/25k/30k, B 30k, B2 20k, B2 30k (B 20k replaced)
set -uo pipefail
cd /workspace/research
until grep -q "^finished at" logs/after-s2.log; do sleep 20; done
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src OMP_NUM_THREADS=6
py=/opt/glacier/bin/python
cores=${CORES:-8-15}
A=evals/anchor
P() { echo evals/$1-full/pred; }
V() { echo evals/$1-full/pred/scorelab-v7.pkl; }
compose() {  # NAME BINNED_LIST MEMBER...
  local name=$1 binned=$2; shift 2
  taskset -c $cores $py allcond/analysis/stack_members.py evals/stack/$name "$@"
  taskset -c $cores $py allcond/analysis/ensemble_mean.py validation-input evals/stack/$name evals/anchor2/$name-ensmean.pkl \
    --binned $binned > logs/ensemble-mean-$name.log 2>&1
  rm -f evals/stack/$name/masses.npy evals/stack/$name/intens.npy
  echo "$name scored at $(date -u)"
}
compose 4M-S2swap $A/B20k-v1.pkl,$(V S2-30k),$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl \
  $(P B20k) $(P S2-30k) $(P B2-20k) $(P B2-30k)
compose 5M-S2-30k $A/B20k-v1.pkl,$A/B30k-v1.pkl,$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl,$(V S2-30k) \
  evals/stack/4M $(P S2-30k)
compose 6M-S2 $A/B20k-v1.pkl,$A/B30k-v1.pkl,$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl,$(V S2-25k),$(V S2-30k) \
  evals/stack/4M $(P S2-25k) $(P S2-30k)
compose 4M-soup $(V soupB3),$A/B30k-v1.pkl,$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl \
  $(P soupB3) $(P B30k) $(P B2-20k) $(P B2-30k)
INV="evals/I1/inv-50k.pkl:pooled+evals/I3/inv-30k.pkl:pooled+evals/I3/inv-100k.pkl:pooled"
E=evals/anchor2
taskset -c $cores $py allcond/analysis/big_pools.py "$INV" "4Mp:ENS=$E/4M-ensmean.pkl:Dmean:1" \
  "swap:ENS=$E/4M-S2swap-ensmean.pkl:Dmean:1" "5Ms:ENS=$E/5M-S2-30k-ensmean.pkl:Dmean:1" \
  "6Ms:ENS=$E/6M-S2-ensmean.pkl:Dmean:1" "soup:ENS=$E/4M-soup-ensmean.pkl:Dmean:1" \
  --reference 4Mp > logs/big-pools-S2-compositions.log 2>&1
for name in 4M-S2swap 5M-S2-30k 6M-S2 4M-soup; do
  taskset -c $cores $py allcond/analysis/anchor_mix.py "$INV" ENS=$E/$name-ensmean.pkl Dmean --lambdas 1 > logs/anchor-mix-$name.log 2>&1
done
echo finished at $(date -u)
