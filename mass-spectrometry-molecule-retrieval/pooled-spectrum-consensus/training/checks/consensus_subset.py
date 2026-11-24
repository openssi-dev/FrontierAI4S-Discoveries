"""Packaged consensus term on a SUBSET of the validation input, against a replay of the package on that subset.

consensus_subset.py --queries val-sub/queries.jsonl --rankings evals/replay/NAME-sub/rankings.jsonl
                    [--pred evals/fullfold/BASE/pred] [--build builds/NAME]

The term depends on the whole input set, so a replay on a subset cannot be compared with the full-fold run.
This check recomputes the term for the subset from the saved full-fold branch outputs (forward, inverse,
library, intact-ion of the base build; those do not depend on the other pools of the input) with the
packaged ``consensus.run`` and compares the label rank of every query with the replay's rankings.
Validation labels only evaluate.
"""
import argparse
import json
import pickle
import sys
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
    p.add_argument('--queries', required=True)
    p.add_argument('--rankings', required=True)
    p.add_argument('--pred', default='evals/fullfold/5Ms-I9b+I13-L-ion/pred')
    p.add_argument('--build', default='builds/5Ms-I9b+I13-L-ion-net')
    args = p.parse_args()
    import torch
    config = json.load(open(ROOT / args.build / 'model_config.json'))
    wanted = [json.loads(line)['query_id'] for line in open(ROOT / args.queries)]
    queries, pools = netprop.load()
    by_id = {q['query_id']: q for q in queries}
    queries = [by_id[q] for q in wanted if q in by_id]           # hand-built queries of the edge input have no label
    ev = scorelab.Evaluator(queries, pools)
    pred = {name: pickle.load(open(ROOT / args.pred / f'{name}.pkl', 'rb')) for name in ('distances', 'inverse', 'library', 'ion')}
    base = netprop.released(queries, pools, pred, config)
    store = np.load(ROOT / 'inv/pools-validation-input.npz')
    slot = {pid: n for n, pid in enumerate(store['pool_id'])}
    data = {'pool_id': store['pool_id'], 'pool_cand_start': store['pool_cand_start'], 'cand_fps': store['cand_fps'],
            'query_pool': np.array([slot.get(q['candidate_pool_id'], -1) for q in queries], dtype=np.int32)}
    terms = consensus.run(queries, pools, data, base, config['consensus'], torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                          lambda event, **values: print(event, json.dumps(values)))
    weights = config['consensus']
    fused = [b if (b is None or t is None) else b + (weights['weight_domain'] if dom else weights['weight_other']) * t
             for b, t, dom in zip(base, terms, ev.domain)]
    rank0, rank = ev.ranks(base, 1.0), ev.ranks(fused, 1.0)
    replay = {r['query_id']: r['ranking'] for r in map(json.loads, open(ROOT / args.rankings))}
    got = np.array([replay[q['query_id']].index(ev.ids[q['candidate_pool_id']][ev.target[i]]) for i, q in enumerate(queries)])
    first = np.array([rows[0] for rows in ev.by_pool.values()])
    d = (rank[first] == 0).astype(float) - (rank0[first] == 0).astype(float)
    print(f'subset: {len(queries)} labelled queries, {len(first)} pools')
    print(f'base (no term)   Hit@1 {np.mean(rank0 == 0):.4f}  Hit@5 {np.mean(rank0 < 5):.4f}  Hit@20 {np.mean(rank0 < 20):.4f}  macro {np.mean(rank0[first] == 0):.4f}')
    print(f'lab, with term   Hit@1 {np.mean(rank == 0):.4f}  Hit@5 {np.mean(rank < 5):.4f}  Hit@20 {np.mean(rank < 20):.4f}  macro {np.mean(rank[first] == 0):.4f}'
          f'  pools +{int((d > 0).sum())} -{int((d < 0).sum())}')
    print(f'replay           Hit@1 {np.mean(got == 0):.4f}  Hit@5 {np.mean(got < 5):.4f}  Hit@20 {np.mean(got < 20):.4f}  macro {np.mean(got[first] == 0):.4f}')
    print(f'label rank: replay == lab for {int(np.sum(got == rank))} / {len(rank)} queries; top-1 status equal for {int(np.sum((got == 0) == (rank == 0)))}; '
          f'largest rank difference {int(np.max(np.abs(got - rank)))}')


if __name__ == '__main__':
    main()
