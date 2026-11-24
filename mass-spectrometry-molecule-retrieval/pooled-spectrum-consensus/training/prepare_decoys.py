#!/usr/bin/env python3
"""Decoy molecules for contrastive fine-tuning (train fold only).

For every unique training structure this writes two lists of decoy SMILES with the
same molecular formula as the training target:

* ``isomers``   - structures from the supplied synthetic-augmentation molecule list and
                  from the other training molecules (the PubChem isomer table used by the
                  stock ms-pred contrastive stage is not available offline);
* ``mutations`` - bond/ring rearrangements of the target made by the stock
                  ``ms_pred.iceberg.graph_mutate.mutate`` (the other half of the stock recipe).

Only train.jsonl and synthetic_augmentation/labels.tsv are read. No validation or test
structure, pool or label is read.

Usage: prepare_decoys.py OUT.json [--isomers 32] [--mutations 8] [--workers 20]
"""
import argparse
import collections
import csv
import hashlib
import json
import multiprocessing
import random
import sys
from pathlib import Path

SOURCE = Path('/workspace/research/ms-pred/src')
TRAIN = Path('/workspace/data/train.jsonl')
AUGMENT = Path('/workspace/data/synthetic_augmentation/labels.tsv')


def describe(smiles):
    """(formula, 2D InChIKey block, canonical non-stereo SMILES) or None outside model support."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from ms_pred.common import chem_utils
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if any(a.GetAtomicNum() not in chem_utils.VALID_ATOM_NUM for a in mol.GetAtoms()):
            return None
        if Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1:
            return None
        Chem.RemoveStereochemistry(mol)
        mol = Chem.RemoveHs(mol)
        if not 1 <= mol.GetNumAtoms() <= 100:
            return None
        return CalcMolFormula(mol), Chem.MolToInchiKey(mol)[:14], Chem.MolToSmiles(mol)
    except Exception:
        return None


def describe_chunk(chunk):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, str(SOURCE))
    return [describe(s) for s in chunk]


INDEX = {}
LIMITS = {}


def decoys_for(job):
    """Decoys of one training structure: nearest and random same-formula isomers plus mutations."""
    import numpy as np
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, str(SOURCE))
    from ms_pred.iceberg.graph_mutate import mutate
    block, formula, smiles = job
    seed = int(hashlib.sha256(block.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)

    def fingerprint(s):
        return AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)

    pool = sorted(s for b, s in INDEX.get(formula, ()) if b != block)
    half = LIMITS['isomers'] // 2
    nearest = []
    if len(pool) > LIMITS['isomers']:
        if len(pool) > 4000:                      # bound the similarity search for very common formulae
            pool = rng.sample(pool, 4000)
        sims = DataStructs.BulkTanimotoSimilarity(fingerprint(smiles), [fingerprint(s) for s in pool])
        order = sorted(range(len(pool)), key=lambda i: (-sims[i], pool[i]))
        nearest = [pool[i] for i in order[:half]]
        rest = [pool[i] for i in order[half:]]
        isomers = nearest + rng.sample(rest, LIMITS['isomers'] - half)
    else:
        isomers = pool
    known = {block} | {b for b, _ in INDEX.get(formula, ())}
    mutations = []
    for _ in range(LIMITS['mutations'] * 4):
        if len(mutations) >= LIMITS['mutations']:
            break
        try:
            mol = Chem.MolFromSmiles(smiles)
            new = mutate(mol, mutation_rate=1.0)
            if new is None:
                continue
            info = describe(Chem.MolToSmiles(new))
        except Exception:
            continue
        if info is None or info[0] != formula or info[1] in known:
            continue
        known.add(info[1])
        mutations.append(info[2])
    return block, {'formula': formula, 'isomers': isomers, 'mutations': mutations,
                   'isomers_available': len(INDEX.get(formula, ())) - (1 if any(b == block for b, _ in INDEX.get(formula, ())) else 0)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--isomers', type=int, default=32)
    p.add_argument('--mutations', type=int, default=8)
    p.add_argument('--workers', type=int, default=20)
    args = p.parse_args()
    LIMITS.update(isomers=args.isomers, mutations=args.mutations)

    train = {}
    spectra = collections.Counter()
    with TRAIN.open() as stream:
        for line in stream:
            row = json.loads(line)
            spectra[row['target_smiles']] += 1
            train.setdefault(row['target_smiles'], row['target_inchikey'])
    augment = set()
    with AUGMENT.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            augment.add(row['smiles'])
    train_smiles, augment_smiles = sorted(train), sorted(augment)
    everything = train_smiles + augment_smiles
    chunks = [everything[i:i + 2000] for i in range(0, len(everything), 2000)]
    with multiprocessing.Pool(args.workers) as pool:
        described = [d for part in pool.imap(describe_chunk, chunks, chunksize=1) for d in part]
    by_formula = collections.defaultdict(dict)
    for info in described:
        if info is not None:
            by_formula[info[0]].setdefault(info[1], info[2])
    INDEX.update({formula: sorted(members.items()) for formula, members in by_formula.items()})
    jobs, per_smiles = {}, {}
    for smiles, info in zip(train_smiles, described[:len(train_smiles)]):
        if info is None:
            continue
        per_smiles[smiles] = info[1]
        jobs.setdefault(info[1], (info[1], info[0], info[2]))
    with multiprocessing.Pool(args.workers) as pool:      # fork: workers inherit INDEX
        table = dict(pool.imap(decoys_for, sorted(jobs.values()), chunksize=50))
    weights = collections.Counter()
    for smiles, count in spectra.items():
        entry = table.get(per_smiles.get(smiles))
        weights['spectra'] += count
        if entry is None:
            weights['unsupported_target'] += count
            continue
        weights['with_isomer'] += count * bool(entry['isomers'])
        weights['with_mutation'] += count * bool(entry['mutations'])
        weights['with_any'] += count * bool(entry['isomers'] or entry['mutations'])
        weights['with_3_any'] += count * (len(entry['isomers']) + len(entry['mutations']) >= 3)
    stats = {'train_structures': len(table), 'described_molecules': sum(len(v) for v in INDEX.values()),
             'spectrum_weighted': dict(weights),
             'mean_isomers': sum(len(e['isomers']) for e in table.values()) / max(len(table), 1),
             'mean_mutations': sum(len(e['mutations']) for e in table.values()) / max(len(table), 1)}
    payload = {'schema': 'allcond-decoys/v1', 'sources': [str(TRAIN), str(AUGMENT)],
               'limits': dict(LIMITS), 'stats': stats, 'by_smiles': per_smiles, 'decoys': table}
    args.output.write_text(json.dumps(payload, sort_keys=True))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
