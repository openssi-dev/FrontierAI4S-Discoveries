#!/bin/bash
# E65: controls, sensitivity and shard behaviour of the cross-pool consensus term at the chosen setting
cd /workspace/research
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps OMP_NUM_THREADS=2
PY=/opt/glacier/bin/python
V=10:3:half=0.5
run() { cores=$1; tag=$2; shift 2; taskset -c $cores $PY allcond/analysis/netprop.py evaluate --pred evals/fullfold/5Ms-I9b+I13-L-ion/pred --brief "$@" > logs/netprop-final-$tag.log 2>&1; }
N="--neigh evals/netprop/neigh-val.npz"
run 8-9 shuffle $N --m 5 --tau 0.02 --variants $V --lams 1/1 --shuffle 1 &
run 10-11 randcand $N --m 5 --tau 0.02 --variants $V --lams 1/1 --control random-candidate &
run 12-13 rounds2 $N --m 5 --tau 0.02 --variants $V --lams 1/1 --rounds 2 &
run 14-15 rounds3 $N --m 5 --tau 0.02 --variants $V --lams 1/1 --rounds 3 &
run 16-17 kp $N --m 5 --tau 0.02 --variants 5:3:half=0.5,20:3:half=0.5,10:2:half=0.5,10:6:half=0.5,10:3:half=0.3 --lams 0.5/1,1/1,2/2 &
run 18-19 m1 $N --m 1 --variants $V --lams 1/1 &
run 20-21 m3 $N --m 3 --tau 0.02 --variants $V --lams 1/1 &
wait
run 8-9 m10 $N --m 10 --tau 0.02 --variants $V --lams 1/1 &
run 10-11 t01 $N --m 5 --tau 0.01 --variants $V --lams 1/1 &
run 12-13 t05 $N --m 5 --tau 0.05 --variants $V --lams 1/1 &
run 14-15 nodebias $N --m 5 --tau 0.02 --variants $V --lams 1/1 --debias none &
for spec in 0.25:1 0.25:2 0.1:1 0.03:1; do
  tag=$(echo $spec | tr ':.' '-_')
  taskset -c 16-21 $PY allcond/analysis/netprop.py search --out evals/netprop/neigh-sub-$tag.npz --pools $spec > logs/netprop-search-$tag.log 2>&1
  taskset -c 16-21 $PY allcond/analysis/netprop.py evaluate --pred evals/fullfold/5Ms-I9b+I13-L-ion/pred --brief --neigh evals/netprop/neigh-sub-$tag.npz --pools $spec --m 5 --tau 0.02 --variants $V,10:3:norm --lams 1/1,0.5/0.5 > logs/netprop-final-sub-$tag.log 2>&1
done
wait
echo done > logs/netprop-final.done
