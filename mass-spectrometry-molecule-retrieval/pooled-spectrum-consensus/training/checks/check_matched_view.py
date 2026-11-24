"""Package scoring code against the laboratory code for the tolerance-matched view (development only).

check_matched_view.py INPUT_ROOT PRED_DIR ANCHOR.pkl KEY PPM FLOOR_MDA

Runs `pkg/infer.py::score_queries` with one matched view on the saved simulations of one member
and compares every per-query distance array with the laboratory pickle (`analysis/anchorlab.py`).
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
    root, pred, lab_path, key, ppm, floor = sys.argv[1:7]
    other_key = sys.argv[7] if len(sys.argv) > 7 else None      # optional: KEY2 PPM2 FLOOR2 for non-Orbitrap spectra
    queries, pools, plan, masses, intens, done = scorelab.load(Path(root), [Path(pred)])
    config = json.load(open('/workspace/research/allcond/pkg/model_config.json'))
    config = dict(config)
    config['views'] = [{'precursor_window': 0.5, 'pred_power': 0.75, 'match_ppm': float(ppm), 'match_floor_mda': float(floor)}]
    if other_key:
        config['views'] = [{'precursor_window': 0.5, 'pred_power': 0.75, 'match_ppm': float(sys.argv[8]),
                            'match_floor_mda': float(sys.argv[9]), 'match_by_instrument': {'Orbitrap': [float(ppm), float(floor)]}}]
    got = infer.score_queries(plan, masses, intens, done, config, torch.device('cuda'))
    lab = pickle.load(open(lab_path, 'rb'))
    want, first = lab[key], lab[next(iter(lab))]
    if other_key:
        want = [w if q.get('instrument_type') == 'Orbitrap' else o for q, w, o in zip(queries, want, lab[other_key])]
    worst, missing, top_differs, n = 0.0, 0, 0, 0
    for g, w, f in zip(got, want, first):
        w = w if w is not None else f
        if g is None or w is None:
            missing += (g is None) != (w is None)
            continue
        n += 1
        worst = max(worst, float(np.abs(np.asarray(g) - np.asarray(w)).max()))
        top_differs += int(np.argmin(g) != np.argmin(w))
    print(f'queries compared {n}; presence mismatches {missing}; max abs difference {worst:.3e}; arg-min differs in {top_differs}')


if __name__ == '__main__':
    main()
