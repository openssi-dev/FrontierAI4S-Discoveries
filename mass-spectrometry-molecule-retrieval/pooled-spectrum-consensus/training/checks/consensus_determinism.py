"""Is the packaged cross-pool consensus term bit-reproducible, and does it keep exact ties?

consensus_determinism.py --pred evals/fullfold/NAME/pred --build builds/NAME [--module allcond/pkg] [--runs 3]

Runs ``consensus.run`` of ``--module`` (default: the build's own copy) ``--runs`` times on the full validation
input with the saved branch outputs of a packaged run and reports
(i) whether the runs are bit-identical,
(ii) the largest absolute difference to the term saved by the packaged run (``pred/consensus.pkl``),
(iii) for candidates of one pool with identical fingerprints (their votes are mathematically equal):
     how many such groups exist and in how many the computed votes differ in some bit.
No label is read.
"""
import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'analysis'))
sys.path.insert(0, str(HERE.parent / 'pkg'))
import netprop

ROOT = Path('/workspace/research')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pred', required=True)
    p.add_argument('--build', required=True)
    p.add_argument('--module', default=None)
    p.add_argument('--runs', type=int, default=3)
    args = p.parse_args()
    import torch
    source = ROOT / (args.module or args.build) / 'consensus.py'
    spec = importlib.util.spec_from_file_location('consensus_under_test', source)
    consensus = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(consensus)
    config = json.load(open(ROOT / args.build / 'model_config.json'))
    queries, pools = netprop.load()
    pred = {name: pickle.load(open(ROOT / args.pred / f'{name}.pkl', 'rb')) for name in ('distances', 'inverse', 'library', 'ion')}
    base = netprop.released(queries, pools, pred, config)
    store = np.load(ROOT / 'inv/pools-validation-input.npz')
    slot = {pid: n for n, pid in enumerate(store['pool_id'])}
    data = {'pool_id': store['pool_id'], 'pool_cand_start': store['pool_cand_start'], 'cand_fps': store['cand_fps'],
            'query_pool': np.array([slot.get(q['candidate_pool_id'], -1) for q in queries], dtype=np.int32)}
    device = torch.device('cuda')
    print(f'module {source.relative_to(ROOT)}')
    runs = [consensus.run(queries, pools, data, base, config['consensus'], device,
                          lambda event, **values: print(event, json.dumps(values))) for _ in range(args.runs)]
    for n in range(1, args.runs):
        differing = sum(not ((a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b)))
                        for a, b in zip(runs[0], runs[n]))
        print(f'run 1 against run {n + 1}: {differing} of {len(queries)} queries differ in some bit')
    saved = pickle.load(open(ROOT / args.pred / 'consensus.pkl', 'rb'))
    worst, covered = 0.0, 0
    for q, t in zip(queries, runs[0]):
        u = saved[q['query_id']]
        assert (t is None) == (u is None)
        if t is not None:
            covered += 1
            worst = max(worst, float(np.max(np.abs(t - u))))
    print(f'against the term saved by the packaged run: {covered} queries, largest absolute difference {worst:.3g}')
    groups = broken = spectra_broken = 0
    start, packed = data['pool_cand_start'], data['cand_fps']       # arrays in memory (an NpzFile re-reads on every access)
    twins = {}
    for index, q in enumerate(queries):
        t = runs[0][index]
        s = int(data['query_pool'][index])
        if t is None or s < 0:
            continue
        if s not in twins:
            keys = [row.tobytes() for row in packed[start[s]:start[s + 1]]]
            members = {}
            for n, key in enumerate(keys):
                members.setdefault(key, []).append(n)
            twins[s] = [np.asarray(rows) for rows in members.values() if len(rows) > 1]
        bad = False
        for rows in twins[s]:
            values = t[rows]
            groups += 1
            if not np.all(values == values[0]):
                broken += 1
                bad = True
        spectra_broken += bad
    print(f'candidates with identical fingerprints in one pool: {groups} (spectrum, group) pairs; votes differ in some bit in {broken} '
          f'({spectra_broken} spectra)')


if __name__ == '__main__':
    main()
