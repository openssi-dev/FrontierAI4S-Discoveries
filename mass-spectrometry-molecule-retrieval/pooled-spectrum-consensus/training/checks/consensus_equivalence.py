"""Package against lab for the cross-pool consensus term on the full validation fold.

consensus_equivalence.py --package evals/fullfold/NAME --base evals/fullfold/BASE --lab evals/netprop/term-*.pkl --variant 10:3:half=0.5

Compares (i) the branch outputs of the package run with those of the base run (same saved
simulations), (ii) the term of the packaged consensus.py with the lab term of analysis/netprop.py
(an independent numpy implementation without the tie rule), (iii) the rank of the label in the
package's rankings with the lab's fused rank.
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
import netprop
import scorelab

ROOT = Path('/workspace/research')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', required=True)
    p.add_argument('--base', required=True)
    p.add_argument('--lab', required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--weight', type=float, default=1.0)
    p.add_argument('--own-branches', action='store_true', help='(iii) from the branch outputs of the package run itself (when they differ from the base run by design)')
    p.add_argument('--config', default='builds/5Ms-I9b+I13-L-ion/model_config.json', help='fusion constants of the lab rule (the package under test)')
    args = p.parse_args()
    queries, pools = netprop.load()
    ev = scorelab.Evaluator(queries, pools)
    load = lambda root, name: pickle.load(open(ROOT / root / 'pred' / f'{name}.pkl', 'rb'))
    for name in ('distances', 'inverse', 'library', 'ion'):
        a, b = load(args.package, name), load(args.base, name)
        worst, same_none = 0.0, 0
        for q in queries:
            x, y = a[q['query_id']], b[q['query_id']]
            if x is None or y is None:
                same_none += (x is None) == (y is None)
                continue
            both = np.isfinite(x) & np.isfinite(y)
            assert np.array_equal(np.isfinite(x), np.isfinite(y))
            if both.any():
                worst = max(worst, float(np.max(np.abs(x[both] - y[both]))))
        print(f'{name}: largest absolute difference package run - base run {worst:.3g}')
    lab = pickle.load(open(ROOT / args.lab, 'rb'))
    term_lab = lab['term'][args.variant]
    term_pkg = load(args.package, 'consensus')
    worst, covered, differ = 0.0, 0, 0
    for q, t in zip(queries, term_lab):
        u = term_pkg[q['query_id']]
        if (t is None) != (u is None):
            differ += 1
            continue
        if t is None:
            continue
        covered += 1
        worst = max(worst, float(np.max(np.abs(t - u))))
    print(f'consensus term: {covered} queries covered by both, coverage differs for {differ}, largest absolute difference {worst:.3g}')
    pred = {name: load(args.package if args.own_branches else args.base, name) for name in ('distances', 'inverse', 'library', 'ion')}
    config = json.load(open(ROOT / args.config))
    base = netprop.released(queries, pools, pred, config)
    fused = [b if (b is None or t is None) else b + args.weight * t for b, t in zip(base, term_lab)]
    rank_lab = ev.ranks(fused, 1.0)
    order = {json.loads(line)['query_id']: json.loads(line)['ranking'] for line in open(ROOT / args.package / 'rankings.jsonl')}
    rank_pkg = np.array([order[q['query_id']].index(pools[q['candidate_pool_id']][ev.target[i]]['candidate_id']) for i, q in enumerate(queries)])
    print(f'label rank: package == lab for {int(np.sum(rank_pkg == rank_lab))} / {len(queries)} queries; Hit@1 package {np.mean(rank_pkg == 0):.4f} lab {np.mean(rank_lab == 0):.4f}; '
          f'Hit@5 {np.mean(rank_pkg < 5):.4f} / {np.mean(rank_lab < 5):.4f}; Hit@20 {np.mean(rank_pkg < 20):.4f} / {np.mean(rank_lab < 20):.4f}')
    per_spectrum = ev.ranks(fused, 0.0)
    print(f'per spectrum (no pool mean): base {np.mean(ev.ranks(base, 0.0) == 0):.4f} with the term {np.mean(per_spectrum == 0):.4f}')


if __name__ == '__main__':
    main()
