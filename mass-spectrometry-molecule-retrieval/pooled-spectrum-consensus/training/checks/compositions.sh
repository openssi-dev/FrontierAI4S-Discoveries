#!/usr/bin/env bash
# compositions.sh - forward member sets with the dropout-0.2 run B3 (E46): distance of the mean
# prediction, forward only and in the released fused rule, against the released four members.
set -uo pipefail
cd /workspace/research
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps GLACIER_SOURCE=/workspace/research/ms-pred/src OMP_NUM_THREADS=6
py=/opt/glacier/bin/python
A=evals/anchor
B3=evals/B3-30k-full/pred/scorelab-v7.pkl
taskset -c 16-21 $py allcond/analysis/stack_members.py evals/stack/5M-B3-30k evals/stack/4M evals/B3-30k-full/pred
taskset -c 16-21 $py allcond/analysis/ensemble_mean.py validation-input evals/stack/5M-B3-30k evals/anchor2/5M-B3-30k-ensmean.pkl \
  --binned $A/B20k-v1.pkl,$A/B30k-v1.pkl,$A/B2-20k-v1.pkl,$A/B2-30k-v1.pkl,$B3 > logs/ensemble-mean-5M-B3-30k.log 2>&1
rm -f evals/stack/5M-B3-30k/masses.npy evals/stack/5M-B3-30k/intens.npy
taskset -c 16-21 $py allcond/analysis/stack_members.py evals/stack/3S-30k evals/B30k-full/pred evals/B2-30k-full/pred evals/B3-30k-full/pred
taskset -c 16-21 $py allcond/analysis/ensemble_mean.py validation-input evals/stack/3S-30k evals/anchor2/3S-30k-ensmean.pkl \
  --binned $A/B30k-v1.pkl,$A/B2-30k-v1.pkl,$B3 > logs/ensemble-mean-3S-30k.log 2>&1
rm -f evals/stack/3S-30k/masses.npy evals/stack/3S-30k/intens.npy
INV="evals/I1/inv-50k.pkl:pooled+evals/I3/inv-30k.pkl:pooled+evals/I3/inv-100k.pkl:pooled"
taskset -c 16-21 $py allcond/analysis/big_pools.py "$INV" "4Mp:ENS=evals/anchor2/4M-ensmean.pkl:Dmean:1" \
  "6Mp:ENS=evals/anchor2/6M-ensmean.pkl:Dmean:1" "5Mp:ENS=evals/anchor2/5M-B3-30k-ensmean.pkl:Dmean:1" \
  "3Sp:ENS=evals/anchor2/3S-30k-ensmean.pkl:Dmean:1" --reference 4Mp > logs/big-pools-B3-compositions.log 2>&1
taskset -c 16-21 $py allcond/analysis/anchor_mix.py "$INV" ENS=evals/anchor2/6M-ensmean.pkl Dmean --lambdas 1 > logs/anchor-mix-6M.log 2>&1
taskset -c 16-21 $py allcond/analysis/anchor_mix.py "$INV" ENS=evals/anchor2/5M-B3-30k-ensmean.pkl Dmean --lambdas 1 > logs/anchor-mix-5M-B3-30k.log 2>&1
taskset -c 16-21 $py allcond/analysis/anchor_mix.py "$INV" ENS=evals/anchor2/3S-30k-ensmean.pkl Dmean --lambdas 1 > logs/anchor-mix-3S-30k.log 2>&1
echo finished at $(date -u)
