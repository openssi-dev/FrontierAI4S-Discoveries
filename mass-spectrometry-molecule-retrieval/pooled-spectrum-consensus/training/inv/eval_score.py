#!/usr/bin/env python3
"""Scoring functions between the pooled inverse prediction and the candidate fingerprints (lab, E59 c; labels: evaluation only).

eval_score.py OUT.pkl CHECKPOINT [CHECKPOINT ...] [--pools inv/pools-validation-input.npz]

The release compares the pooled bit probabilities p (mean over the spectra of a pool) of every inverse
member with the candidate bits y by cosine distance and averages the members' distances. Variants
saved per query (candidate order; lower = better):
  cos        released: mean over members of 1 - cos(p_m, y)
  cos_pm     one cosine of the members' mean probability ("pm" = probability mean; all variants below use it)
  idf05/idf1 cosine weighted by (log 1/f_b) ** 0.5 / ** 1, f_b = bit frequency among train-fold + synthetic structures
  cen        cosine of (p - f, y - f)
  poolcen    cosine of (p - mu, y - mu), mu = mean bits of the pool's supported candidates
  tani       1 - soft Tanimoto   sum(p y) / (sum p + sum y - sum(p y))
  dot        -sum(p y)
  lin        -sum(y (2 p - 1))
  nll02/nll10  clipped cross-entropy, probabilities clipped to [eps, 1 - eps], eps = 0.02 / 0.10
  pow05/pow2 cosine of (p ** 0.5, y) / (p ** 2, y)
  geo        cosine with the pool prediction averaged in logit space instead of probability space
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

STORE = Path('/workspace/research/inv')


def bit_frequency(device):
    path = STORE / 'bit_freq.npy'
    if not path.exists():
        total, count = torch.zeros(inverse.FP_BITS, dtype=torch.float64, device=device), 0
        for name in ('real-train', 'synth'):
            fps = torch.from_numpy(np.load(STORE / f'{name}.npz')['fps']).to(device)
            for start in range(0, fps.shape[0], 16384):
                total += inverse.unpack_bits(fps[start:start + 16384]).double().sum(0)
            count += fps.shape[0]
        np.save(path, (total / count).cpu().numpy())
    return torch.from_numpy(np.load(path)).float().to(device)


def cosine(a, b, w=None):
    if w is not None:
        return 1 - (a * b * w).sum(-1) / ((a * a * w).sum(-1).sqrt().clamp(min=1e-6) * (b * b * w).sum(-1).sqrt().clamp(min=1e-6))
    return 1 - (a * b).sum(-1) / (a.norm(dim=-1).clamp(min=1e-6) * b.norm(dim=-1).clamp(min=1e-6))


def variants(p, y, freq, idf, mu):
    """p, y [C, bits] -> dict of distances [C]."""
    dot = (p * y).sum(-1)
    out = {'cos_pm': cosine(p, y), 'idf05': cosine(p, y, idf.sqrt()), 'idf1': cosine(p, y, idf),
           'cen': cosine(p - freq, y - freq), 'poolcen': cosine(p - mu, y - mu),
           'tani': 1 - dot / (p.sum(-1) + y.sum(-1) - dot).clamp(min=1e-6), 'dot': -dot, 'lin': -(y * (2 * p - 1)).sum(-1),
           'pow05': cosine(p.sqrt(), y), 'pow2': cosine(p * p, y)}
    for name, eps in (('nll02', 0.02), ('nll10', 0.10)):
        q = p.clamp(eps, 1 - eps)
        out[name] = -(y * q.log() + (1 - y) * (1 - q).log()).sum(-1)
    for gamma in (0.2, 0.3, 0.4, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        out[f'pow{int(round(gamma * 100)):03d}'] = cosine(p ** gamma, y)
    for name, eps in (('log01', 0.01), ('log05', 0.05), ('log20', 0.2)):
        out[name] = cosine(torch.log1p(p / eps), y)
    out['pow05idf05'] = cosine(p.sqrt(), y, idf.sqrt())
    out['pow05idf025'] = cosine(p.sqrt(), y, idf ** 0.25)
    for gamma in (0.6, 0.7, 0.85):
        for beta in (0.25, 0.5):
            out[f'pow{int(round(gamma * 100)):03d}idf{int(round(beta * 100)):03d}'] = cosine(p ** gamma, y, idf ** beta)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--pools', type=Path, default=STORE / 'pools-validation-input.npz')
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--blank', action='store_true', help='control: the networks see no peak (formula, adduct, instrument, energy only)')
    p.add_argument('--mix', type=Path, action='append', default=[],
                   help='E72: further stores of the same queries and pools (other views of the spectra); the pool prediction is the weighted mean of the views')
    p.add_argument('--mix-weight', type=float, action='append', default=[], help='weight of each --mix view (the first store gets the rest)')
    p.add_argument('--max-peaks', type=int, default=inverse.MAX_PEAKS, help='peaks per spectrum read from the stores')
    args = p.parse_args()
    device = torch.device('cuda')
    models = [invrun.load_model(path, device) for path in args.checkpoints]
    store = invrun.PoolStore(args.pools, device, max_peaks=args.max_peaks)
    views = [invrun.PoolStore(path, device, max_peaks=args.max_peaks) for path in args.mix]
    assert len(args.mix_weight) == len(views)
    for view in views:
        assert view.queries == store.queries and torch.equal(torch.as_tensor(view.pair_start), torch.as_tensor(store.pair_start))
    view_weights = [1.0 - sum(args.mix_weight)] + list(args.mix_weight)
    freq = bit_frequency(device)
    idf = torch.log(1.0 / freq.clamp(min=1e-6))
    out = {}
    tick = time.monotonic()
    with torch.no_grad():
        for group in store.groups(None, 6000):
            low, high = int(store.pair_start[group[0]]), int(store.pair_start[group[-1] + 1])
            logits = [store.logits(model, low, high, batch=args.batch, blank=args.blank) for model in models]
            more = [[view.logits(model, low, high, batch=args.batch, blank=args.blank) for model in models] for view in views]
            for s in group:
                nq, nf = len(store.members[s]), int(store.formula_start[s + 1] - store.formula_start[s])
                if nq == 0 or nf == 0:
                    continue
                span = slice(int(store.pair_start[s]) - low, int(store.pair_start[s + 1]) - low)
                cs = slice(int(store.cand_start[s]), int(store.cand_start[s + 1]))
                which = store.cand_formula[cs]
                supported = which >= 0
                y = inverse.unpack_bits(store.cand_fps[cs])
                parts = [x[span].view(nq, nf, -1) for x in logits]
                probs = [torch.sigmoid(x).mean(0)[which.clamp(min=0)] for x in parts]                # per member [C, bits]
                if views:
                    probs = [view_weights[0] * q for q in probs]
                    for weight, other in zip(view_weights[1:], more):
                        for m, x in enumerate(other):
                            probs[m] = probs[m] + weight * torch.sigmoid(x[span].view(nq, nf, -1)).mean(0)[which.clamp(min=0)]
                mean = torch.stack(probs).mean(0)
                mu = y[supported].mean(0, keepdim=True) if supported.any() else y.mean(0, keepdim=True)
                result = variants(mean, y, freq, idf, mu)
                result['cos'] = torch.stack([cosine(q, y) for q in probs]).mean(0)
                geo = torch.sigmoid(torch.stack([x.mean(0) for x in parts]).mean(0))[which.clamp(min=0)]
                result['geo'] = cosine(geo, y)
                result['pow05m'] = torch.stack([cosine(q.sqrt(), y) for q in probs]).mean(0)                  # per member, then mean
                for gamma in (0.6, 0.7, 0.8):
                    result[f'pow{int(round(gamma * 100)):03d}m'] = torch.stack([cosine(q ** gamma, y) for q in probs]).mean(0)
                result['pow05s'] = cosine(torch.stack([torch.sigmoid(x).sqrt().mean(0)[which.clamp(min=0)] for x in parts]).mean(0), y)  # sqrt before pooling
                for name, d in result.items():
                    worst = d[supported].max() + 1 if supported.any() else torch.tensor(1.0, device=device)
                    d = torch.where(supported, d, worst.expand_as(d)).cpu().numpy()
                    column = out.setdefault(name, [None] * store.queries)
                    for qi in store.members[s]:
                        column[qi] = d
    print(f'{store.queries} queries, {len(models)} members, {time.monotonic() - tick:.1f} s')
    with args.out.open('wb') as stream:
        pickle.dump(out, stream)
    import scorelab
    import infer
    root = Path('/workspace/research/validation-input')
    queries = list(infer.read_jsonl(root / 'queries.jsonl'))
    pools = {r['candidate_pool_id']: r['candidates'] for r in infer.read_jsonl(root / 'candidate_pools.jsonl')}
    ev = scorelab.Evaluator(queries, pools)
    first = np.array([m[0] for m in ev.by_pool.values()])
    for name in ['cos'] + sorted(k for k in out if k != 'cos'):
        rank = ev.ranks(out[name], 1.0)
        hit = rank == 0
        print(f'{name:8s} pool rule all={hit.mean():.4f} dom={hit[ev.domain].mean():.4f} non={hit[~ev.domain].mean():.4f} '
              f'h5={np.mean(rank < 5):.4f} macro={hit[first].mean():.4f}', flush=True)


if __name__ == '__main__':
    main()
