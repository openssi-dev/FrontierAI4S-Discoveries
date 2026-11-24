#!/usr/bin/env python3
"""New structures for self-simulation by single-bond crossover of the supplied structures (lab, E61).

The inverse model improves log-linearly with the number of simulated structures (E59 a) and rows
simulated by our own forward models are worth more than the corpus rows (E60). The supplied data
hold 435 k corpus structures and 25 k train-fold structures; this script makes more of them:

    A-B  +  C-D   ->   A-D        (A-B and C-D cut at a bond of the same BRICS type)

Every new bond joins two atom environments that are joined by the same kind of bond in a supplied
molecule. Only train-fold and corpus structures are read; no validation or test structure, label
or candidate pool is involved.

genstruct.py cuts [--per-molecule 4] [--workers 12]
    -> inv/gen/cuts.pkl : BRICS single-bond cuts of every train-fold and corpus structure
genstruct.py build NAME --count N [--seed 0] [--heavy-share 0.5] [--heavy-range 450,1000] [--workers 12]
    -> inv/gen-NAME.json (SMILES per slot), inv/gen-NAME.npz (fps, root, mol: the layout the
       self-simulation reads), inv/gen-NAME.manifest.json
    Target masses: with probability heavy-share uniform in heavy-range, otherwise the mass of a
    random supplied structure. Kept: sanitizable, supported elements, net charge 0, no radical, <= 1000 Da, formula
    table within the package limit, 2D structure (InChIKey block 1) not among the supplied
    structures and not generated before.
"""
import argparse
import json
import multiprocessing
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
import inverse
import invrun

ROOT = Path('/workspace/research')
STORE = ROOT / 'inv'
DATA = Path('/workspace/data')
MAX_MASS = 1000.0


def supplied_smiles():
    corpus = json.loads((STORE / 'selfsim' / 'structures.json').read_text())
    train = sorted({json.loads(line)['target_smiles'] for line in (DATA / 'train.jsonl').open()})
    return corpus + train


def cut_chunk(job):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import BRICS, Descriptors
    RDLogger.DisableLog('rdApp.*')
    start, smiles, per_molecule, seed = job
    rng = np.random.default_rng(seed + start)
    cuts, keys = [], []
    for offset, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text) if text else None
        if mol is None:
            keys.append(None)
            continue
        keys.append(Chem.MolToInchiKey(mol)[:14])
        try:
            bonds = list(BRICS.FindBRICSBonds(mol))
        except Exception:
            continue
        if not bonds:
            continue
        for pick in rng.permutation(len(bonds))[:per_molecule]:
            (i, j), (ei, ej) = bonds[pick]
            bond = mol.GetBondBetweenAtoms(i, j)
            if bond is None or bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            try:
                broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(1, 1)])
                atoms = Chem.GetMolFrags(broken)
                pieces = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)
            except Exception:
                continue
            if len(pieces) != 2:
                continue
            first = 0 if i in atoms[0] else 1
            side = [pieces[first], pieces[1 - first]]
            text_side = [Chem.MolToSmiles(p) for p in side]
            mass = [Descriptors.ExactMolWt(p) for p in side]                    # the dummy atom weighs 1 (isotope label)
            cuts.append((f'{ei}-{ej}', text_side[0], text_side[1], mass[0] - 1.0, mass[1] - 1.0, start + offset))
    return cuts, keys


def cuts(args):
    started = time.monotonic()
    smiles = supplied_smiles()
    jobs = [(i, smiles[i:i + 2000], args.per_molecule, args.seed) for i in range(0, len(smiles), 2000)]
    with multiprocessing.Pool(args.workers) as pool:
        got = pool.map(cut_chunk, jobs, chunksize=1)
    all_cuts = [c for part, _ in got for c in part]
    keys = [k for _, part in got for k in part]
    by_type = {}
    for kind, left, right, mass_left, mass_right, source in all_cuts:
        entry = by_type.setdefault(kind, {'left': [], 'right': [], 'mass_left': [], 'mass_right': [], 'source': []})
        entry['left'].append(left); entry['right'].append(right)
        entry['mass_left'].append(mass_left); entry['mass_right'].append(mass_right); entry['source'].append(source)
    for entry in by_type.values():
        for name in ('mass_left', 'mass_right'):
            entry[name] = np.array(entry[name], dtype=np.float32)
        entry['source'] = np.array(entry['source'], dtype=np.int64)
    (STORE / 'gen').mkdir(parents=True, exist_ok=True)
    with (STORE / 'gen' / 'cuts.pkl').open('wb') as stream:
        pickle.dump({'types': by_type, 'keys': sorted({k for k in keys if k}), 'molecules': len(smiles)}, stream)
    print(json.dumps({'molecules': len(smiles), 'cuts': len(all_cuts), 'molecules_with_cut': len({c[5] for c in all_cuts}),
                      'types': {k: len(v['left']) for k, v in sorted(by_type.items(), key=lambda kv: -len(kv[1]['left']))},
                      'seconds': time.monotonic() - started}))


def join_chunk(pairs):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    params = Chem.MolzipParams()
    params.label = Chem.MolzipLabel.Isotope
    out = []
    for left, right in pairs:
        try:
            mol = Chem.molzip(Chem.MolFromSmiles(left), Chem.MolFromSmiles(right), params)
            Chem.SanitizeMol(mol)
            text = Chem.MolToSmiles(mol)
            mol = Chem.MolFromSmiles(text)
            formula = inverse.mol_formula(mol) if mol is not None else None
            if formula is not None and (Chem.GetFormalCharge(mol) != 0 or Descriptors.NumRadicalElectrons(mol) != 0):
                formula = None
        except Exception:
            formula = None
        if formula is None or float(formula.astype(np.float64) @ inverse.MONO) > MAX_MASS \
                or float(np.prod(formula[inverse.HEAVY].astype(np.float64) + 1)) > invrun.MAX_TABLE:
            out.append(None)
            continue
        out.append((text, Chem.MolToInchiKey(mol)[:14], formula.astype(np.int16), inverse.fingerprint(mol)))
    return out


def build(args):
    started = time.monotonic()
    with (STORE / 'gen' / 'cuts.pkl').open('rb') as stream:
        state = pickle.load(stream)
    types = state['types']
    names = sorted(types)
    sizes = np.array([len(types[k]['left']) for k in names], dtype=np.float64)
    order = {k: np.argsort(types[k]['mass_right'], kind='stable') for k in names}
    sorted_mass = {k: types[k]['mass_right'][order[k]] for k in names}
    corpus_mass = np.load(STORE / 'synth.npz')['root'][::5].astype(np.float64) @ inverse.MONO
    low, high = (float(x) for x in args.heavy_range.split(','))
    rng = np.random.default_rng(args.seed)
    seen = set(state['keys'])
    known = len(seen)
    smiles, formulae, fps = [], [], []
    tried = failed = duplicate = 0
    with multiprocessing.Pool(args.workers) as pool:
        while len(smiles) < args.count:
            n = int(min(max((args.count - len(smiles)) * 1.6, 20000), 400000))
            target = np.where(rng.random(n) < args.heavy_share, rng.uniform(low, high, n), rng.choice(corpus_mass, n))
            kind = rng.choice(len(names), n, p=sizes / sizes.sum())
            pairs = []
            for t, k in zip(target, kind):
                entry = types[names[k]]
                x = int(rng.integers(len(entry['left'])))
                need = t - float(entry['mass_left'][x])
                if need <= 0:
                    continue
                masses = sorted_mass[names[k]]
                width = max(3, len(masses) // 100)
                y = int(order[names[k]][int(np.clip(np.searchsorted(masses, need) + rng.integers(-width, width + 1), 0, len(masses) - 1))])
                if entry['source'][x] == entry['source'][y]:
                    continue
                pairs.append((entry['left'][x], entry['right'][y]))
            tried += len(pairs)
            chunks = [pairs[i:i + 1000] for i in range(0, len(pairs), 1000)]
            for part in pool.imap(join_chunk, chunks, chunksize=1):
                for item in part:
                    if item is None:
                        failed += 1
                    elif item[1] in seen:
                        duplicate += 1
                    elif len(smiles) < args.count:
                        seen.add(item[1])
                        smiles.append(item[0]); formulae.append(item[2]); fps.append(item[3])
            print(json.dumps({'kept': len(smiles), 'tried': tried, 'failed': failed, 'duplicate': duplicate,
                              'seconds': time.monotonic() - started}), flush=True)
    name = f'gen-{args.name}'
    root = np.stack(formulae)
    (STORE / f'{name}.json').write_text(json.dumps(smiles))
    np.savez(STORE / f'{name}.npz', fps=np.stack(fps), root=root, mol=np.arange(len(smiles), dtype=np.int32))
    mass = root.astype(np.float64) @ inverse.MONO
    manifest = {'schema': 'allcond-generated-structures/v1', 'name': name, 'structures': len(smiles), 'seed': args.seed,
                'heavy_share': args.heavy_share, 'heavy_range': args.heavy_range, 'supplied_2d_keys': known,
                'tried': tried, 'failed': failed, 'duplicate': duplicate,
                'mass_percentiles_1_10_50_90_99': [float(x) for x in np.percentile(mass, [1, 10, 50, 90, 99])],
                'seconds': time.monotonic() - started}
    (STORE / f'{name}.manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    q = sub.add_parser('cuts')
    q.add_argument('--per-molecule', type=int, default=4)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--workers', type=int, default=12)
    q = sub.add_parser('build')
    q.add_argument('name')
    q.add_argument('--count', type=int, required=True)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--heavy-share', type=float, default=0.5)
    q.add_argument('--heavy-range', default='450,1000')
    q.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    {'cuts': cuts, 'build': build}[args.mode](args)


if __name__ == '__main__':
    main()
