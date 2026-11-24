"""Lab-vs-package check of the library-neighbour branch on the validation input.

library_equivalence.py LIBRARY.pt LAB.pkl [--options JSON]

Runs pkg/library.py (the code that ships) on validation-input with the candidate store made by
invrun.build_store (inv/pools-validation-input.npz) and compares its distances with the lab
distances saved by analysis/knn_branch.py evaluate --save (same configuration).
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / 'pkg'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('lab', type=Path)
    parser.add_argument('--options', default='{"kind": "sum", "k": 20, "power": 6, "debias": true}')
    args = parser.parse_args()
    import torch
    import library
    queries = [json.loads(line) for line in open(ROOT / 'validation-input/queries.jsonl')]
    store = dict(np.load(ROOT / 'inv/pools-validation-input.npz'))
    asset = torch.load(args.library, map_location='cpu', weights_only=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    started = time.monotonic()
    got = library.run(queries, store, asset, json.loads(args.options), device, lambda event, **v: print(event, v, flush=True))
    print(f'package branch: {time.monotonic() - started:.1f} s on {device}')
    lab = pickle.load(open(args.lab, 'rb'))
    print('lab configuration', lab['config'])
    worst, missing, top_changed, compared = 0.0, 0, 0, 0
    for mine, theirs in zip(got, lab['knn']):
        if (mine is None) != (theirs is None):
            missing += 1
            continue
        if mine is None:
            continue
        compared += 1
        worst = max(worst, float(np.max(np.abs(mine - theirs))))
        top_changed += int(np.argmin(mine) != np.argmin(theirs))
    print(json.dumps({'queries': len(got), 'compared': compared, 'coverage_mismatch': missing,
                      'max_abs_difference': worst, 'top_candidate_changed': top_changed}))


if __name__ == '__main__':
    main()
