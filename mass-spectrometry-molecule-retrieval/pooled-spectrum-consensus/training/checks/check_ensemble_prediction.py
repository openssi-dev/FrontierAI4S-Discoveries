"""Package `ensemble: "prediction"` against the laboratory code (development only).

check_ensemble_prediction.py INPUT_ROOT STACK_DIR LAB.pkl

Runs `pkg/infer.py::score_queries` on the saved simulations of the stacked members with the
released matched view, once with `ensemble = "distance"` (compared with the laboratory key
`meanD`) and once with `ensemble = "prediction"` (key `Dmean` of `analysis/ensemble_mean.py`).
Queries without a fragment peak have no laboratory value (the package falls back to bins).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/workspace/research/allcond/analysis')
import scorelab
import infer


def main():
    root, stack, lab_path = sys.argv[1:4]
    queries, pools, plan, masses, intens, done = scorelab.load(Path(root), [Path(stack)])
    base = dict(json.load(open('/workspace/research/allcond/pkg/model_config.json')))
    base['views'] = [{'precursor_window': 0.5, 'pred_power': 0.75, 'match_ppm': 20, 'match_floor_mda': 4,
                      'match_by_instrument': {'Orbitrap': [10, 1]}}]
    lab = pickle.load(open(lab_path, 'rb'))
    kept = {}
    for mode, key in (('distance', 'meanD'), ('prediction', 'Dmean')):
        config = dict(base, ensemble=mode)
        got = infer.score_queries(plan, masses, intens, done, config, torch.device('cuda'))
        kept[mode] = got
        worst, fallback, absent, top_differs, n = 0.0, 0, 0, 0, 0
        for g, w in zip(got, lab[key]):
            if g is None:
                absent += 1
                continue
            if w is None:
                fallback += 1
                continue
            n += 1
            worst = max(worst, float(np.abs(np.asarray(g) - np.asarray(w)).max()))
            top_differs += int(np.argmin(g) != np.argmin(w))
        print(f'{mode} vs {key}: members {masses.shape[0]}; queries compared {n}; package-only (binned fallback) {fallback}; '
              f'unscored {absent}; max abs difference {worst:.3e}; arg-min differs in {top_differs}', flush=True)
    same = sum(int(a is not None and b is not None and np.array_equal(a, b)) for a, b in zip(kept['distance'], kept['prediction']))
    print(f'queries with identical distance arrays in both modes: {same} (expected: the binned-fallback queries)')


if __name__ == '__main__':
    main()
