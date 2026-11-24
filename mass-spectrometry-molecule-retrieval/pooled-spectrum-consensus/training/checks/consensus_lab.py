"""Packaged consensus term (pkg/consensus.py) on saved full-fold branch outputs, against the lab numbers.

consensus_lab.py --pred evals/fullfold/NAME/pred [--options '{"k": 10, ...}'] [--weights 1/1] [--save FILE]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'analysis'))
sys.path.insert(0, str(HERE.parent / 'pkg'))
import consensus
import netprop
import scorelab

ROOT = Path('/workspace/research')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pred', required=True)
    p.add_argument('--config', default='builds/5Ms-I9b+I13-L-ion/model_config.json')
    p.add_argument('--options', default='{}')
    p.add_argument('--weights', default='1/1')
    p.add_argument('--save')
    args = p.parse_args()
    import torch
    queries, pools = netprop.load()
    ev = scorelab.Evaluator(queries, pools)
    pred = {name: pickle.load(open(ROOT / args.pred / f'{name}.pkl', 'rb')) for name in ('distances', 'inverse', 'library', 'ion')}
    base = netprop.released(queries, pools, pred, json.load(open(ROOT / args.config)))
    store = np.load(ROOT / 'inv/pools-validation-input.npz')
    slot = {pid: n for n, pid in enumerate(store['pool_id'])}
    data = {'pool_id': store['pool_id'], 'pool_cand_start': store['pool_cand_start'], 'cand_fps': store['cand_fps'],
            'query_pool': np.array([slot.get(q['candidate_pool_id'], -1) for q in queries], dtype=np.int32)}
    started = time.monotonic()
    terms = consensus.run(queries, pools, data, base, json.loads(args.options), torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                          lambda event, **values: print(event, json.dumps(values)))
    print(f'term: {time.monotonic() - started:.1f} s')
    first = np.array([rows[0] for rows in ev.by_pool.values()]) if isinstance(ev.by_pool, dict) else None
    rank0 = ev.ranks(base, 1.0)
    for item in args.weights.split(','):
        wd, wo = (float(x) for x in item.split('/'))
        fused = [b if (b is None or t is None) else b + (wd if dom else wo) * t for b, t, dom in zip(base, terms, ev.domain)]
        rank = ev.ranks(fused, 1.0)
        line = f'weights {wd}/{wo}: Hit@1 {np.mean(rank == 0):.4f} ({np.mean(rank == 0) - np.mean(rank0 == 0):+.4f})  Hit@5 {np.mean(rank < 5):.4f}  Hit@20 {np.mean(rank < 20):.4f}'
        if first is not None:
            d = (rank[first] == 0).astype(float) - (rank0[first] == 0).astype(float)
            sizes = ev.sizes
            big = np.zeros(len(sizes), dtype=bool)
            big[np.argsort(-sizes)[:20]] = True
            capped = np.minimum(sizes, 30.0)
            d5 = (rank[first] < 5).astype(float) - (rank0[first] < 5).astype(float)
            line += (f'  macro {np.mean(rank[first] == 0):.4f} ({d.mean():+.4f})  pools +{int((d > 0).sum())} -{int((d < 0).sum())}'
                     f'  no top 20 {np.sum(d * sizes * ~big) / np.sum(sizes * ~big):+.4f}  cap30 {np.sum(d * capped) / capped.sum():+.4f}  macro@5 {d5.mean():+.4f}')
        print(line)
    if args.save:
        pickle.dump({q['query_id']: t for q, t in zip(queries, terms)}, open(ROOT / args.save, 'wb'))


if __name__ == '__main__':
    main()
