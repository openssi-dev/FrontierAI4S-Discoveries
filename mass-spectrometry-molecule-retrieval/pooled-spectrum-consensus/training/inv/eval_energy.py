#!/usr/bin/env python3
"""Inverse distances with an imputed collision energy for spectra without one (lab, E59 b; labels: evaluation only).

eval_energy.py CHECKPOINT POOLS.npz OUT.pkl [--grid 10,20,30,45,60]

The synthetic corpus of the inverse model has a collision energy in every row; real spectra without
one are covered by the 8-20 % real rows only. Test: does the model read such a spectrum better when it
is told an energy? Saved per query (candidate order, pooled prediction as in the release):
  nan      released behaviour (missing-energy embedding)
  eX       missing energies replaced by X eV
  grid     bit probabilities averaged over the grid energies
  gridnan  ... over the grid energies and the missing-energy embedding
Spectra with a recorded energy keep it in every variant.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
sys.path.insert(0, str(HERE.parent / 'analysis'))
import inverse
import invrun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('pools', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--grid', default='10,20,30,45,60')
    p.add_argument('--batch', type=int, default=2048)
    args = p.parse_args()
    device = torch.device('cuda')
    model = invrun.load_model(args.checkpoint, device)
    store = invrun.PoolStore(args.pools, device)
    recorded = store.energy.clone()
    missing = torch.isnan(recorded)
    grid = [float(x) for x in args.grid.split(',')]
    settings = {'nan': None, **{f'e{int(e)}': e for e in grid}}
    variants = {name: [name] for name in settings}
    variants['grid'] = [f'e{int(e)}' for e in grid]
    variants['gridnan'] = variants['grid'] + ['nan']
    out = {name: [None] * store.queries for name in variants}
    tick = time.monotonic()
    with torch.no_grad():
        for group in store.groups(None, 6000):
            low, high = int(store.pair_start[group[0]]), int(store.pair_start[group[-1] + 1])
            need = bool(missing[np.concatenate([store.members[s] for s in group])].any())
            probs = {}
            for name, value in settings.items():
                if value is not None and not need:
                    probs[name] = probs['nan']
                    continue
                store.energy = recorded if value is None else torch.where(missing, torch.full_like(recorded, value), recorded)
                probs[name] = torch.sigmoid(store.logits(model, low, high, batch=args.batch))
            store.energy = recorded
            for s in group:
                nq, nf = len(store.members[s]), int(store.formula_start[s + 1] - store.formula_start[s])
                if nq == 0 or nf == 0:
                    continue
                span = slice(int(store.pair_start[s]) - low, int(store.pair_start[s + 1]) - low)
                cs = slice(int(store.cand_start[s]), int(store.cand_start[s + 1]))
                bits = inverse.unpack_bits(store.cand_fps[cs])
                for name, parts in variants.items():
                    prob = torch.stack([probs[k][span].view(nq, nf, -1) for k in parts]).mean(0).mean(0, keepdim=True)
                    c, _ = inverse.pool_distances(torch.logit(prob.clamp(1e-6, 1 - 1e-6)), store.cand_formula[cs], bits)
                    c = c.cpu().numpy()[0]
                    for qi in store.members[s]:
                        out[name][qi] = c
    print(f'{store.queries} queries, {time.monotonic() - tick:.1f} s')
    with args.out.open('wb') as stream:
        pickle.dump(out, stream)
    import scorelab
    import infer
    root = Path('/workspace/research/validation-input')
    queries = list(infer.read_jsonl(root / 'queries.jsonl'))
    pools = {r['candidate_pool_id']: r['candidates'] for r in infer.read_jsonl(root / 'candidate_pools.jsonl')}
    ev = scorelab.Evaluator(queries, pools)
    adduct = np.array([q['adduct'] for q in queries])
    none = np.array([q.get('collision_energy') is None for q in queries])
    first = np.array([m[0] for m in ev.by_pool.values()])
    for name in variants:
        rank = ev.ranks(out[name], 1.0)
        hit = rank == 0
        print(f'{name:8s} pool rule all={hit.mean():.4f} dom={hit[ev.domain].mean():.4f} non={hit[~ev.domain].mean():.4f} '
              f'| no CE [M+H]+ {hit[none & (adduct == "[M+H]+")].mean():.4f} no CE [M+Na]+ {hit[none & (adduct == "[M+Na]+")].mean():.4f} '
              f'| macro={hit[first].mean():.4f}', flush=True)


if __name__ == '__main__':
    main()
