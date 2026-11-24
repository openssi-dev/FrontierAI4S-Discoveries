#!/bin/bash
# E65: controls and shard behaviour of the cross-pool consensus term at the released setting (answers = 10)
cd /workspace/research
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps OMP_NUM_THREADS=2
PY=/opt/glacier/bin/python
V=10:3:half=0.5
A="--pred evals/fullfold/5Ms-I9b+I13-L-ion/pred --brief --m 10 --tau 0.02 --variants $V --lams 1/1"
N="--neigh evals/netprop/neigh-val.npz"
taskset -c 0-1 $PY allcond/analysis/netprop.py evaluate $A $N --shuffle 1 > logs/netprop-released-shuffle.log 2>&1 &
taskset -c 2-3 $PY allcond/analysis/netprop.py evaluate $A $N --control random-candidate > logs/netprop-released-randcand.log 2>&1 &
taskset -c 4-5 $PY allcond/analysis/netprop.py evaluate $A $N --shuffle 2 > logs/netprop-released-shuffle2.log 2>&1 &
for spec in 0.5:1 0.25:1 0.25:2 0.1:1 0.1:2 0.03:1 0.03:2; do
  tag=$(echo $spec | tr ':.' '-_')
  [ -f evals/netprop/neigh-sub-$tag.npz ] || taskset -c 6-7 $PY allcond/analysis/netprop.py search --out evals/netprop/neigh-sub-$tag.npz --pools $spec > logs/netprop-search-$tag.log 2>&1
  taskset -c 6-7 $PY allcond/analysis/netprop.py evaluate $A --neigh evals/netprop/neigh-sub-$tag.npz --pools $spec > logs/netprop-released-sub-$tag.log 2>&1
done
wait
echo done > logs/netprop-released.done
