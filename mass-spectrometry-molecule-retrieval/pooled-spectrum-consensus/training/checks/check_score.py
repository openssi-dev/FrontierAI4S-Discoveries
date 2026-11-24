"""Package inverse score (invrun.PoolStore.ensemble_distances) against the lab variants of eval_score.py (E59 c).

check_score.py LAB.pkl OUT.pkl CHECKPOINT [CHECKPOINT ...] [--powers 1.0,0.7]

Compares, per query, the package distances for every power with the lab keys cos_pm (power 1) and
powNNN; candidates the inverse model does not support are excluded from the numeric comparison
(lab: worst + 1, package: 1) and reported separately through the argmin agreement.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
import invrun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lab', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--pools', type=Path, default=Path('/workspace/research/inv/pools-validation-input.npz'))
    p.add_argument('--powers', default='1.0,0.7')
    args = p.parse_args()
    device = torch.device('cuda')
    members = [torch.load(path, map_location='cpu', weights_only=True) for path in args.checkpoints]
    models = [invrun.build_model(member, device) for member in members]
    store = invrun.PoolStore(args.pools, device)
    with args.lab.open('rb') as stream:
        lab = pickle.load(stream)
    out = {}
    for power in (float(x) for x in args.powers.split(',')):
        key = 'cos_pm' if power == 1.0 else f'pow{int(round(power * 100)):03d}'
        mine = store.ensemble_distances(models, power=power, batch=2048)
        out[key] = mine
        worst, same_top, scored = 0.0, 0, 0
        for a, b in zip(mine, lab[key]):
            if a is None or b is None:
                assert a is None and b is None
                continue
            scored += 1
            keep = a < 1.0
            if keep.any():
                worst = max(worst, float(np.abs(a[keep] - b[keep]).max()))
            same_top += int(np.argmin(a) == np.argmin(b))
        print(f'{key}: {scored} scored queries, largest difference on supported candidates {worst:.2e}, same best candidate {same_top}/{scored}', flush=True)
    with args.out.open('wb') as stream:
        pickle.dump(out, stream)


if __name__ == '__main__':
    main()
