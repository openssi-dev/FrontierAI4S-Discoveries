#!/bin/bash
# E59: learning curve of the inverse model in the number of synthetic structures (I3 recipe, 50k steps, seed 1)
cd /workspace/research
for frac in 0.25 0.5 0.125; do
  name=I7-ff512x6-real08-struct$frac
  CUDA_MPS_PIPE_DIRECTORY=/tmp/mps taskset -c 0-7 /opt/glacier/bin/python allcond/inv/train_inv.py --out runs/$name --real-frac 0.08 --synth-structures $frac --steps 50000 --seed 1 > logs/$name.log 2>&1
done
echo finished at $(date -u +%H:%M:%S) >> logs/structure-curve.done
