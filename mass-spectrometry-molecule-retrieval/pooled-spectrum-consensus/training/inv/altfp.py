#!/usr/bin/env python3
"""Alternative fingerprint targets for the inverse branch (lab, E56).

altfp.py build NAME [--workers N]     -> inv/alt-NAME/{synth,real-train,real-validation}.fps.npy and
                                         pools-validation-input.cand_fps.npy, aligned with the stores of
                                         prepare_inv.py (structure slots / candidate rows)
altfp.py stats NAME                   -> bit density per block on the train-fold structures

Targets (packed bits, np.packbits order):
  multi8192  AtomPair 2048 (count simulation) | TopologicalTorsion 2048 (count simulation) |
             feature-Morgan radius 2 (FCFP4-like) 2048 | RDKit path fingerprint (paths <= 5) 2048
  ap4096     AtomPair 4096 (count simulation)
  morgan3c   Morgan radius 3, 4096 bits with count simulation
"""
import argparse
import csv
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
import inverse

STORE = Path('/workspace/research/inv')
DATA = Path('/workspace/data')
LABELS = DATA / 'synthetic_augmentation' / 'labels.tsv'
_CACHE = {}


def blocks(name):
    from rdkit.Chem import rdFingerprintGenerator as G
    if name not in _CACHE:
        if name == 'multi8192':
            _CACHE[name] = [G.GetAtomPairGenerator(fpSize=2048), G.GetTopologicalTorsionGenerator(fpSize=2048),
                            G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
                            G.GetRDKitFPGenerator(maxPath=5, fpSize=2048)]
        elif name == 'ap4096':
            _CACHE[name] = [G.GetAtomPairGenerator(fpSize=4096)]
        elif name == 'morgan3c':
            _CACHE[name] = [G.GetMorganGenerator(radius=3, fpSize=4096, countSimulation=True)]
        else:
            raise KeyError(name)
    return _CACHE[name]


BITS = {'multi8192': 8192, 'ap4096': 4096, 'morgan3c': 4096}


def fingerprint(mol, name):
    return np.packbits(np.concatenate([g.GetFingerprintAsNumPy(mol).astype(bool) for g in blocks(name)]))


def chunk_job(job):
    name, smiles, with_key = job
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for text in smiles:
        mol = Chem.MolFromSmiles(text) if text else None
        formula = inverse.mol_formula(mol) if mol is not None else None
        if formula is None:
            out.append(None)
            continue
        key = (inverse.fingerprint(mol).tobytes(), formula.astype(np.int16).tobytes()) if with_key else None
        out.append((fingerprint(mol, name), key))
    return out


def compute(name, smiles, workers, with_key=False):
    jobs = [(name, smiles[i:i + 2000], with_key) for i in range(0, len(smiles), 2000)]
    with multiprocessing.Pool(workers) as pool:
        return [d for part in pool.imap(chunk_job, jobs, chunksize=1) for d in part]


def build(args):
    name, width = args.name, BITS[args.name] // 8
    out = STORE / f'alt-{name}'
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {}
    for fold in ('train', 'validation'):
        store = {k: v for k, v in np.load(STORE / f'real-{fold}.npz').items() if k in ('fps', 'row', 'mol')}
        rows = [json.loads(line)['target_smiles'] for line in (DATA / f'{fold}.jsonl').open()]
        slots = store['fps'].shape[0]
        smiles = [None] * slots
        for row, slot in zip(store['row'], store['mol']):
            if smiles[slot] is None:
                smiles[slot] = rows[row]
        got = compute(name, smiles, args.workers, with_key=True)
        assert all(g is not None for g in got)
        assert all(g[1][0] == store['fps'][s].tobytes() for s, g in enumerate(got)), 'slot order differs from the store'
        np.save(out / f'real-{fold}.fps.npy', np.stack([g[0] for g in got]))
        report[f'real-{fold}'] = slots
        print(json.dumps({'store': f'real-{fold}', 'structures': slots, 'seconds': time.monotonic() - started}), flush=True)
    # synthetic corpus: slots are matched to the label SMILES by (released Morgan fingerprint, formula)
    store = {k: v for k, v in np.load(STORE / 'synth.npz').items() if k in ('fps', 'root', 'mol')}
    slots = store['fps'].shape[0]
    first = np.full(slots, -1, dtype=np.int64)
    mol = store['mol']
    first[mol[::-1]] = np.arange(len(mol))[::-1]
    roots = store['root'][first]
    smiles, seen = [], set()
    with LABELS.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['smiles'] not in seen:
                seen.add(row['smiles'])
                smiles.append(row['smiles'])
    got = compute(name, smiles, args.workers, with_key=True)
    by_key = {}
    for g in got:
        if g is not None:
            by_key.setdefault(g[1], []).append(g[0])
    fps = np.zeros((slots, width), dtype=np.uint8)
    ambiguous = missing = 0
    for s in range(slots):
        options = by_key.get((store['fps'][s].tobytes(), roots[s].astype(np.int16).tobytes()))
        if not options:
            missing += 1
            continue
        ambiguous += len(options) > 1 and any((o != options[0]).any() for o in options[1:])
        fps[s] = options[0] if len(options) == 1 else options.pop(0)
    assert missing == 0, missing
    np.save(out / 'synth.fps.npy', fps)
    report.update(synth=slots, synth_ambiguous_slots=int(ambiguous))
    print(json.dumps({'store': 'synth', 'structures': slots, 'ambiguous': int(ambiguous), 'seconds': time.monotonic() - started}), flush=True)
    # inference-style candidate store of the validation fold
    store = {k: v for k, v in np.load(STORE / 'pools-validation-input.npz').items() if k in ('pool_id', 'cand_formula')}
    pools = {}
    for line in open('/workspace/research/validation-input/candidate_pools.jsonl'):
        pool = json.loads(line)
        pools[pool['candidate_pool_id']] = [c['smiles'] for c in pool['candidates']]
    smiles = [text for pid in store['pool_id'] for text in pools[str(pid)]]
    supported = store['cand_formula'] >= 0
    assert len(smiles) == len(supported)
    unique = sorted({text for text, ok in zip(smiles, supported) if ok})
    got = dict(zip(unique, compute(name, unique, args.workers)))
    fps = np.zeros((len(smiles), width), dtype=np.uint8)
    for n, (text, ok) in enumerate(zip(smiles, supported)):
        if ok:
            fps[n] = got[text][0]
    np.save(out / 'pools-validation-input.cand_fps.npy', fps)
    report.update(candidates=len(smiles), unique_supported=len(unique), seconds=time.monotonic() - started)
    (out / 'manifest.json').write_text(json.dumps(dict(report, target=name, bits=BITS[name]), indent=1) + '\n')
    print(json.dumps(report), flush=True)


def stats(args):
    rows = [json.loads(line)['target_smiles'] for line in (DATA / 'train.jsonl').open()]
    smiles = sorted(set(rows))[::10]
    started = time.monotonic()
    got = [g[0] for g in compute(args.name, smiles, args.workers) if g is not None]
    seconds = time.monotonic() - started
    bits = np.unpackbits(np.stack(got), axis=1)
    print(f'{len(got)} structures, {seconds / len(got) * 1e3 * args.workers:.3f} ms per structure and core; on-bits mean {bits.sum(1).mean():.1f}')
    for start in range(0, bits.shape[1], 2048):
        block = bits[:, start:start + 2048]
        print(f'  bits {start:5d}-{start + 2047:5d}: on per molecule {block.sum(1).mean():7.1f}; bits ever on {int((block.sum(0) > 0).sum())}; '
              f'bits on in > 50 % {int((block.mean(0) > 0.5).sum())}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['build', 'stats'])
    p.add_argument('name')
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    {'build': build, 'stats': stats}[args.mode](args)


if __name__ == '__main__':
    main()
