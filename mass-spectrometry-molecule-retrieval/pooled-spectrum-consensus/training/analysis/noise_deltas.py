"""Table of small formula differences between measured-only peaks and the nearest simulated peak (train fold, E70)

noise_deltas.py [--sim inv/selfsim/cal2-train.npz] [--out inv/noise_deltas.json] [--top 64] [--max-l1 4]

A measured annotated peak that the self-simulation of the same train-fold molecule and condition lacks
is usually a small step away from a simulated one (one carbon, one oxygen, a hydrogen shift, CO, H2O).
The table of the most frequent steps (measured-only minus nearest simulated peak) and their frequencies
drives the ``noise_near`` augmentation of simulated training rows (``invdata.batch_of``). Train-fold
spectra and train-fold-trained forward members only.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/workspace/research')
sys.path.insert(0, str(ROOT / 'allcond/pkg'))
import inverse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sim', default='inv/selfsim/cal2-train.npz')
    parser.add_argument('--out', default='inv/noise_deltas.json')
    parser.add_argument('--top', type=int, default=64)
    parser.add_argument('--max-l1', type=int, default=4)
    args = parser.parse_args()
    keys = ('offset', 'peaks', 'adduct', 'instrument', 'energy', 'mol')
    real = np.load(ROOT / 'inv/real-train.npz')
    sim = np.load(ROOT / args.sim)
    R = {k: real[k] for k in keys}
    S = {k: sim[k] for k in keys}
    code = lambda e: -1 if np.isnan(e) else int(round(float(e)))
    index = {}
    for i in range(len(R['mol'])):
        index.setdefault((int(R['mol'][i]), int(R['adduct'][i]), int(R['instrument'][i]), code(R['energy'][i])), []).append(i)
    total, near, counts = 0, 0, collections.Counter()
    for j in range(len(S['mol'])):
        rows = index.get((int(S['mol'][j]), int(S['adduct'][j]), int(S['instrument'][j]), code(S['energy'][j])))
        sp = S['peaks'][S['offset'][j]:S['offset'][j + 1]].astype(np.int64)
        if not rows or len(sp) == 0:
            continue
        sset = {tuple(p) for p in sp.tolist()}
        for i in rows[:3]:
            for p in R['peaks'][R['offset'][i]:R['offset'][i + 1]].astype(np.int64):
                if tuple(p.tolist()) in sset:
                    continue
                total += 1
                d = p[None] - sp
                l1 = np.abs(d).sum(1)
                k = int(np.argmin(l1))
                if l1[k] <= args.max_l1:
                    near += 1
                    counts[tuple(d[k].tolist())] += 1
    top = counts.most_common(args.top)
    covered = sum(v for _, v in top)
    table = {'schema': 'allcond-inverse-noise-deltas/v1', 'source': f'inv/real-train.npz against {args.sim} (train fold)', 'elements': list(inverse.ELEMENTS),
             'measured_only_peaks': total, 'share_within_max_l1': near / total, 'share_covered': covered / total, 'max_l1': args.max_l1,
             'deltas': [list(k) for k, _ in top], 'weights': [v / covered for _, v in top]}
    tmp = ROOT / (args.out + '.tmp')
    tmp.write_text(json.dumps(table) + '\n')
    tmp.replace(ROOT / args.out)
    print(json.dumps({k: table[k] for k in ('measured_only_peaks', 'share_within_max_l1', 'share_covered')}), len(top))


if __name__ == '__main__':
    main()
