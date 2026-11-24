#!/usr/bin/env python3
"""Inverse-branch distances of a query set (inference-style store of ``prepare_inv.py pools``).

eval_inv.py CHECKPOINT POOLS.npz OUT.pkl [--blank] [--max-peaks K]

Writes {'cos': [...], 'nll': [...]} - one candidate-ordered distance vector per query - for
fusion studies (``analysis/fuse.py``). ``--blank`` hides every peak (formula-only control).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
sys.path.insert(0, str(HERE))
import numpy as np
import inverse
import invrun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('pools', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--blank', action='store_true')
    p.add_argument('--max-peaks', type=int, default=0)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--cand-fps', type=Path, help='E56: candidate fingerprints of an alternative target (altfp.py), aligned with the store')
    args = p.parse_args()
    device = torch.device('cuda')
    model = invrun.load_model(args.checkpoint, device)
    tick = time.monotonic()
    out = {}
    if isinstance(model, inverse.SetFormer):
        store = invrun.SetPools(args.pools, device)
        merged = store.run(model, [(s, None) for s in range(len(store.members))])
        singles = store.run(model, [(s, np.array([n])) for s in range(len(store.members)) for n in range(len(store.members[s]))])
        out['set'], out['cos'] = [None] * store.queries, [None] * store.queries
        low = 0
        for s, vector in enumerate(merged):
            for qi in store.members[s]:
                out['set'][qi] = vector
                out['cos'][qi] = singles[low]
                low += 1
    else:
        store = invrun.PoolStore(args.pools, device)
        if args.cand_fps:
            fps = torch.from_numpy(np.load(args.cand_fps)).to(device)
            assert fps.shape[0] == store.cand_fps.shape[0]
            store.cand_fps = fps
        out['cos'], out['nll'] = store.distances(model, max_peaks=args.max_peaks or None, blank=args.blank, batch=args.batch)
        out['pooled'], _ = store.distances(model, max_peaks=args.max_peaks or None, blank=args.blank, pooled=True, batch=args.batch)
    print(f'{store.queries} queries, {store.pair_start[-1]} pairs, {time.monotonic() - tick:.1f} s')
    with args.out.open('wb') as stream:
        pickle.dump(out, stream)


if __name__ == '__main__':
    main()
