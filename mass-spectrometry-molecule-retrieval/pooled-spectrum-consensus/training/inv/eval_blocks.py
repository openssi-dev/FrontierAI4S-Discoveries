#!/usr/bin/env python3
"""Pooled inverse distances per fingerprint block for a multi-family target (lab, E56; labels: evaluation only).

eval_blocks.py CHECKPOINT POOLS.npz CAND_FPS.npy OUT.pkl [--block 2048]

For every pool the predicted bit probabilities of its spectra are averaged per candidate formula
(as in the released `pooled` inverse distance). Saved per query (candidate order):
  all      cosine distance over all bits
  b0..bK   cosine distance inside block k
  mean     mean of the block cosine distances
  zmean    mean of the block distances after standardizing each block over the pool's supported candidates
Prints the pool-rule Hit@1 of every variant alone.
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


def cosine(prob, bits):
    dot = (prob * bits).sum(-1)
    return 1 - dot / (prob.norm(dim=-1).clamp(min=1e-6) * bits.norm(dim=-1).clamp(min=1e-6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('pools', type=Path)
    p.add_argument('cand_fps', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--block', type=int, default=2048)
    p.add_argument('--batch', type=int, default=2048)
    args = p.parse_args()
    device = torch.device('cuda')
    model = invrun.load_model(args.checkpoint, device)
    store = invrun.PoolStore(args.pools, device)
    store.cand_fps = torch.from_numpy(np.load(args.cand_fps)).to(device)
    bits_total = store.cand_fps.shape[1] * 8
    blocks = [slice(start, start + args.block) for start in range(0, bits_total, args.block)]
    names = ['all'] + [f'b{k}' for k in range(len(blocks))] + ['mean', 'zmean']
    out = {name: [None] * store.queries for name in names}
    tick = time.monotonic()
    with torch.no_grad():
        for group in store.groups(None, 6000):
            low, high = int(store.pair_start[group[0]]), int(store.pair_start[group[-1] + 1])
            logits = store.logits(model, low, high, batch=args.batch)
            for s in group:
                nq, nf = len(store.members[s]), int(store.formula_start[s + 1] - store.formula_start[s])
                if nq == 0 or nf == 0:
                    continue
                part = logits[int(store.pair_start[s]) - low:int(store.pair_start[s + 1]) - low].view(nq, nf, -1)
                prob = torch.sigmoid(part).mean(0)                                       # [F, bits]
                cs = slice(int(store.cand_start[s]), int(store.cand_start[s + 1]))
                which = store.cand_formula[cs]
                supported = which >= 0
                cand = inverse.unpack_bits(store.cand_fps[cs])
                pred = prob[which.clamp(min=0)]                                          # [C, bits]
                result = {'all': cosine(pred, cand)}
                per = []
                for k, block in enumerate(blocks):
                    d = cosine(pred[:, block], cand[:, block])
                    result[f'b{k}'] = d
                    per.append(d)
                per = torch.stack(per)                                                   # [K, C]
                result['mean'] = per.mean(0)
                if supported.sum() > 1:
                    sub = per[:, supported]
                    z = (per - sub.mean(1, keepdim=True)) / sub.std(1, keepdim=True).clamp(min=1e-6)
                else:
                    z = per
                result['zmean'] = z.mean(0)
                for name, d in result.items():
                    worst = d[supported].max() + 1 if supported.any() else torch.tensor(1.0, device=device)
                    d = torch.where(supported, d, worst.expand_as(d)).cpu().numpy()
                    for qi in store.members[s]:
                        out[name][qi] = d
    print(f'{store.queries} queries, {time.monotonic() - tick:.1f} s')
    with args.out.open('wb') as stream:
        pickle.dump(out, stream)
    import scorelab
    import infer
    root = Path('/workspace/research/validation-input')
    queries = list(infer.read_jsonl(root / 'queries.jsonl'))
    pools = {r['candidate_pool_id']: r['candidates'] for r in infer.read_jsonl(root / 'candidate_pools.jsonl')}
    ev = scorelab.Evaluator(queries, pools)
    for name in names:
        rank = ev.ranks(out[name], 1.0)
        hit = rank == 0
        first = np.array([m[0] for m in ev.by_pool.values()])
        print(f'{name:6s} pool rule all={hit.mean():.4f} dom={hit[ev.domain].mean():.4f} non={hit[~ev.domain].mean():.4f} '
              f'h5={np.mean(rank < 5):.4f} macro={hit[first].mean():.4f}', flush=True)


if __name__ == '__main__':
    main()
