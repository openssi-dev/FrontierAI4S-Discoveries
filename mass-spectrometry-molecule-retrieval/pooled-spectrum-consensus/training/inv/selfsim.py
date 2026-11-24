#!/usr/bin/env python3
"""Self-simulated spectra as extra training rows of the inverse model (lab, E60).

The inverse model sees spectra without a recorded collision energy and sodium adducts almost only
through real train rows (12 k structures); the supplied synthetic corpus (435 k structures) has an
energy in every row. Our own forward simulators were trained on the real rows of every condition, so
they can render the synthetic STRUCTURES in the under-covered conditions. Only train-fold-trained
models and the supplied structures are involved; no validation structure is simulated for training.

selfsim.py structures
    -> inv/selfsim/structures.json : one SMILES per structure slot of inv/synth.npz
selfsim.py simulate NAME --source synth|real-train|real-validation --conditions "[M+H]+|Orbitrap|none,..."
                        [--bundle builds/5Ms-I1+I3x2-L] [--members 0,1,2,3,4] [--limit N] [--workers 10]
    -> inv/selfsim/NAME/{masses.npy,intens.npy,done.npy,rows.npz}
    real-* sources simulate, per condition, only the structures that have a real row in it
    (calibration / realism analysis; real-validation is analysis only).
selfsim.py simulate NAME --source synth --from-rows K | --from-train K [--window 2000] [--seed 0] [--hash-range LOW,HIGH]
    conditions per structure: those of K of its own corpus rows, or K real train-fold conditions
    drawn from rows of similar molecular mass (missing energies included).
selfsim.py merge OUT.npz IN.npz [IN.npz ...]      concatenate annotated stores (structure tables of different sources are appended)
selfsim.py annotate NAME OUT.npz [--floor 0.02] [--workers 12]
    -> store with the layout of prepare_inv.py (mol = structure slot of the SOURCE store, fps copied)
"""
import argparse
import csv
import json
import multiprocessing
import os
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
LABELS = DATA / 'synthetic_augmentation' / 'labels.tsv'
STATE = {}


# --------------------------------------------------------------------------
# structure slots -> SMILES
# --------------------------------------------------------------------------

def key_chunk(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for text in smiles:
        mol = Chem.MolFromSmiles(text) if text else None
        formula = inverse.mol_formula(mol) if mol is not None else None
        out.append(None if formula is None else (inverse.fingerprint(mol).tobytes(), formula.astype(np.int16).tobytes()))
    return out


def slot_roots(store):
    mol = store['mol']
    first = np.full(store['fps'].shape[0], -1, dtype=np.int64)
    first[mol[::-1]] = np.arange(len(mol))[::-1]
    assert (first >= 0).all()
    return store['root'][first]


def structures(args):
    started = time.monotonic()
    store = {k: v for k, v in np.load(STORE / 'synth.npz').items() if k in ('fps', 'root', 'mol')}
    roots = slot_roots(store)
    smiles, seen = [], set()
    with LABELS.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['smiles'] not in seen:
                seen.add(row['smiles'])
                smiles.append(row['smiles'])
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with multiprocessing.Pool(args.workers) as pool:
        keys = [k for part in pool.imap(key_chunk, chunks, chunksize=1) for k in part]
    by_key = {}
    for text, key in zip(smiles, keys):
        if key is not None:
            by_key.setdefault(key, []).append(text)
    out, shared = [], 0
    for s in range(store['fps'].shape[0]):
        options = by_key[(store['fps'][s].tobytes(), roots[s].astype(np.int16).tobytes())]
        shared += len(options) > 1
        out.append(options[0] if len(options) == 1 else options.pop(0))
    target = STORE / 'selfsim'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'structures.json').write_text(json.dumps(out))
    print(json.dumps({'slots': len(out), 'label_smiles': len(smiles), 'slots_sharing_a_key': shared,
                      'seconds': time.monotonic() - started}))


def source_structures(name):
    """(SMILES per slot, store) of a source store."""
    store = dict(np.load(STORE / f'{name}.npz'))
    if name == 'synth':
        return json.loads((STORE / 'selfsim' / 'structures.json').read_text()), store
    if name.startswith('gen-'):                                                         # genstruct.py build
        return json.loads((STORE / f'{name}.json').read_text()), store
    fold = name.split('-', 1)[1]
    rows = [json.loads(line)['target_smiles'] for line in (DATA / f'{fold}.jsonl').open()]
    smiles = [None] * store['fps'].shape[0]
    for row, slot in zip(store['row'], store['mol']):
        if smiles[slot] is None:
            smiles[slot] = rows[row]
    return smiles, store


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------

def parse_conditions(text):
    out = []
    for item in text.split(','):
        adduct, instrument, energy = item.split('|')
        out.append((adduct, instrument, None if energy == 'none' else float(energy)))
    return out


def simulate(args):
    import infer
    if os.environ.get('GLACIER_SOURCE'):
        sys.path.insert(0, os.environ['GLACIER_SOURCE'])
    import torch
    from ms_pred import common
    started = time.monotonic()
    smiles, store = source_structures(args.source)
    conditions = parse_conditions(args.conditions) if args.conditions else []
    queries, pools, slots_of = [], {}, {}
    per_condition = None
    if args.from_rows:
        # the conditions of up to K of each structure's own rows (energy rounded), structures with slot hash in [low, high)
        assert args.source == 'synth'
        low, high = (float(x) for x in args.hash_range.split(','))
        mol = store['mol'].astype(np.int64)
        share = ((mol * 2654435761) % 4294967296) / 4294967296.0                     # the hash of train_inv.py --synth-structures
        rows = np.flatnonzero((share >= low) & (share < high))
        rows = np.random.default_rng(0).permutation(rows)
        rows = rows[np.argsort(mol[rows], kind='stable')]
        first = np.r_[0, np.flatnonzero(np.diff(mol[rows])) + 1]
        rank = np.arange(len(rows)) - np.repeat(first, np.diff(np.r_[first, len(rows)]))
        rows = rows[rank < args.from_rows]
        energy = np.round(store['energy'][rows]).astype(np.int64)
        key = np.stack([store['adduct'][rows].astype(np.int64), store['instrument'][rows].astype(np.int64), energy, mol[rows]], 1)
        key = np.unique(key, axis=0)                                                    # one simulation per (condition, structure)
        per_condition = {}
        for a, i, e, m in key:
            per_condition.setdefault((int(a), int(i), int(e)), []).append(int(m))
        names = list(inverse.INSTRUMENTS) + ['']
        conditions = [(inverse.ADDUCTS[a], names[i], float(e)) for a, i, e in per_condition]
        per_condition = [np.array(v, dtype=np.int64) for v in per_condition.values()]
    if args.from_train:
        # K conditions per structure, each copied from a real train-fold row of similar molecular mass
        # (rows within +-WINDOW positions in the mass order): the simulated rows follow the train fold's
        # joint distribution of mass and acquisition condition, missing energies included.
        assert not args.source.startswith('real-') and not args.from_rows
        low, high = (float(x) for x in args.hash_range.split(','))
        real = {k: v for k, v in np.load(STORE / 'real-train.npz').items() if k in ('root', 'adduct', 'instrument', 'energy')}
        real_mass = real['root'].astype(np.float64) @ inverse.MONO
        order = np.argsort(real_mass, kind='stable')
        slots = np.arange(store['fps'].shape[0], dtype=np.int64)
        share = ((slots * 2654435761) % 4294967296) / 4294967296.0
        slots = slots[(share >= low) & (share < high)]
        position = np.searchsorted(real_mass[order], slot_roots(store)[slots].astype(np.float64) @ inverse.MONO)
        rng = np.random.default_rng(args.seed)
        key = []
        for _ in range(args.from_train):
            row = order[np.clip(position + rng.integers(-args.window, args.window + 1, len(slots)), 0, len(order) - 1)]
            energy = real['energy'][row]
            energy = np.where(np.isnan(energy), -1, np.round(energy)).astype(np.int64)
            key.append(np.stack([real['adduct'][row].astype(np.int64), real['instrument'][row].astype(np.int64), energy, slots], 1))
        key = np.unique(np.concatenate(key), axis=0)                                    # one simulation per (condition, structure)
        per_condition = {}
        for a, i, e, m in key:
            per_condition.setdefault((int(a), int(i), int(e)), []).append(int(m))
        names = list(inverse.INSTRUMENTS) + ['']
        conditions = [(inverse.ADDUCTS[a], names[i], None if e < 0 else float(e)) for a, i, e in per_condition]
        per_condition = [np.array(v, dtype=np.int64) for v in per_condition.values()]
    for number, (adduct, instrument, energy) in enumerate(conditions):
        if per_condition is not None:
            slots = per_condition[number]
        elif not args.source.startswith('real-'):
            slots = np.arange(len(smiles))
        else:
            sel = (store['adduct'] == inverse.ADDUCTS.index(adduct)) & (store['instrument'] == invrun.instrument_index(instrument))
            sel &= np.isnan(store['energy']) if energy is None else np.isclose(store['energy'], energy)
            slots = np.unique(store['mol'][sel])
        if args.limit and len(slots) > args.limit:
            slots = np.sort(np.random.default_rng(0).choice(slots, args.limit, replace=False))
        for start in range(0, len(slots), 256):
            pid = f'c{number}p{start // 256}'
            pools[pid] = [{'smiles': smiles[s]} for s in slots[start:start + 256]]
            slots_of[pid] = slots[start:start + 256]
            queries.append({'query_id': pid, 'candidate_pool_id': pid, 'adduct': adduct, 'instrument_type': instrument,
                            'collision_energy': energy, 'precursor_mz': 0.0})
    bundle = ROOT / args.bundle
    config = json.loads((bundle / 'model_config.json').read_text())
    members = infer.load_members([bundle / 'model.pt'])[0]
    members = [members[int(m)] for m in args.members.split(',')]

    def instrument_index(name):
        return common.instrument2onehot_pos.get(name or 'Unknown', common.instrument2onehot_pos['Unknown'])

    plan = infer.Plan(queries, pools, args.workers, instrument_index, set(common.ion2onehot_pos))
    masses, intens, done = infer.simulate(plan, members, config, args.workers, torch.device('cuda'))
    row_slot, row_task, row_adduct, row_instrument, row_energy = [], [], [], [], []
    for (pid, adduct, _, energy), group in plan.groups.items():
        query = queries[group['queries'][0]]
        tasks = group['tasks']
        ok = tasks >= 0
        ok[ok] = done[tasks[ok]]
        row_slot.append(slots_of[pid][ok])
        row_task.append(tasks[ok])
        row_adduct.append(np.full(int(ok.sum()), inverse.ADDUCTS.index(adduct), dtype=np.uint8))
        row_instrument.append(np.full(int(ok.sum()), invrun.instrument_index(query['instrument_type']), dtype=np.uint8))
        row_energy.append(np.full(int(ok.sum()), float('nan') if energy is None else energy, dtype=np.float32))
    out = STORE / 'selfsim' / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'masses.npy', masses)
    np.save(out / 'intens.npy', intens)
    np.save(out / 'done.npy', done)
    np.savez(out / 'rows.npz', slot=np.concatenate(row_slot), task=np.concatenate(row_task), adduct=np.concatenate(row_adduct),
             instrument=np.concatenate(row_instrument), energy=np.concatenate(row_energy))
    mode = f'from-train {args.from_train} window {args.window} seed {args.seed}' if args.from_train else f'from-rows {args.from_rows}'
    report = {'name': args.name, 'source': args.source, 'conditions': args.conditions or f'{mode} hash-range {args.hash_range} ({len(conditions)} conditions)',
              'bundle': args.bundle, 'members': args.members,
              'structures': len(smiles), 'tasks': int(len(done)), 'failed': int((~done).sum()),
              'rows': int(sum(len(r) for r in row_slot)), 'seconds': time.monotonic() - started}
    (out / 'simulate.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report), flush=True)


# --------------------------------------------------------------------------
# annotation
# --------------------------------------------------------------------------

def merged_spectrum(masses, intens, max_candidates=50):
    """Mean of the members' max-normalized predictions (square-root intensity scale), strongest first."""
    members = masses.shape[0]
    peak = intens.max(1, keepdims=True)
    scaled = np.where(peak > 0, intens / np.maximum(peak, 1e-12), 0.0)
    m, s = masses.reshape(-1).astype(np.float64), scaled.reshape(-1).astype(np.float64)
    keep = (m > 0) & (s > 0)
    if not keep.any():
        return np.zeros(0), np.zeros(0)
    m, s = m[keep], s[keep]
    _, index = np.unique(np.round(m * 1e4).astype(np.int64), return_inverse=True)
    total = np.bincount(index, weights=s) / members
    mass = np.bincount(index, weights=m) / np.bincount(index)
    order = np.argsort(-total, kind='stable')[:max_candidates]
    return mass[order], total[order] / total[order[0]]


def annotate_chunk(job):
    low, high = job
    if 'masses' not in STATE:
        root = STATE['root']
        STATE['masses'] = np.load(root / 'masses.npy', mmap_mode='r')
        STATE['intens'] = np.load(root / 'intens.npy', mmap_mode='r')
    rows, roots, floor = STATE['rows'], STATE['roots'], STATE['floor']
    tables, out = {}, []
    for n in range(low, high):
        task = int(rows['task'][n])
        formula = roots[rows['slot'][n]]
        key = formula.tobytes()
        if float(np.prod(formula[inverse.HEAVY].astype(np.float64) + 1)) > invrun.MAX_TABLE:
            out.append((np.zeros((0, len(inverse.ELEMENTS)), np.uint8), np.zeros(0, np.float32), 0))
            continue
        table = tables.get(key)
        if table is None:
            if len(tables) > 64:
                tables.clear()
            table = tables[key] = inverse.SubformulaTable(formula)
        mz, inten = merged_spectrum(np.asarray(STATE['masses'][:, task]), np.asarray(STATE['intens'][:, task]).astype(np.float32))
        cut = inten >= floor
        mz, inten = mz[cut], inten[cut]
        peaks, kept = inverse.annotate(table, mz, inten, inverse.ADDUCTS[int(rows['adduct'][n])], invrun.PPM, invrun.FLOOR)
        out.append((peaks, kept, len(mz)))
    return out


def annotate(args):
    started = time.monotonic()
    if args.max_peaks != inverse.MAX_PEAKS:                                # before the worker pool forks
        inverse.MAX_PEAKS = args.max_peaks
        inverse.annotate.__defaults__ = (args.max_peaks,)
    root = STORE / 'selfsim' / args.name
    report = json.loads((root / 'simulate.json').read_text())
    source = {k: v for k, v in np.load(STORE / f"{report['source']}.npz").items() if k in ('fps', 'root', 'mol')}
    rows = dict(np.load(root / 'rows.npz'))
    STATE.update(root=root, rows=rows, roots=slot_roots(source), floor=args.floor)
    total = len(rows['slot'])
    jobs = [(i, min(i + 4000, total)) for i in range(0, total, 4000)]
    with multiprocessing.Pool(args.workers) as pool:
        got = [g for part in pool.imap(annotate_chunk, jobs, chunksize=1) for g in part]
    counts = np.array([len(g[1]) for g in got], dtype=np.int64)
    keep = counts > 0
    np.savez(args.out,
             root=STATE['roots'][rows['slot'][keep]].astype(np.int16),
             offset=np.concatenate([[0], np.cumsum(counts[keep])]),
             peaks=np.concatenate([g[0] for g, k in zip(got, keep) if k]).astype(np.uint8),
             inten=np.concatenate([g[1] for g, k in zip(got, keep) if k]).astype(np.float32),
             adduct=rows['adduct'][keep], instrument=rows['instrument'][keep], energy=rows['energy'][keep],
             mol=rows['slot'][keep].astype(np.int32), fps=source['fps'])
    manifest = dict(report, schema='allcond-inverse-selfsim/v1', floor=args.floor, spectra=int(keep.sum()), without_peak=int((~keep).sum()),
                    mean_annotated_peaks=float(counts[keep].mean()), mean_candidates=float(np.mean([g[2] for g in got])),
                    ppm=invrun.PPM, floor_da=invrun.FLOOR, max_peaks=inverse.MAX_PEAKS, annotate_seconds=time.monotonic() - started)
    Path(str(args.out).replace('.npz', '.manifest.json')).write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest), flush=True)


def merge(args):
    """Concatenate annotated stores of one source (same structure slots and fingerprints)."""
    parts = [dict(np.load(path)) for path in args.inputs]
    tables, shift = [parts[0]['fps']], [0]                                              # structure tables: shared when equal, else appended
    for part in parts[1:]:
        for table, start in zip(tables, shift):
            if part['fps'].shape == table.shape and (part['fps'][::997] == table[::997]).all():
                shift.append(start)
                break
        else:
            shift.append(sum(len(t) for t in tables))
            tables.append(part['fps'])
    for part, start in zip(parts, shift):
        part['mol'] = part['mol'].astype(np.int64) + start
    counts = np.concatenate([np.diff(part['offset']) for part in parts])
    out = {k: np.concatenate([part[k] for part in parts]) for k in ('root', 'peaks', 'inten', 'adduct', 'instrument', 'energy', 'mol')}
    out['mol'] = out['mol'].astype(np.int32)
    np.savez(args.out, offset=np.concatenate([[0], np.cumsum(counts)]), fps=np.concatenate(tables), **out)
    manifest = {'schema': 'allcond-inverse-selfsim/v1', 'merged': [str(path) for path in args.inputs],
                'parts': [json.loads(Path(str(path).replace('.npz', '.manifest.json')).read_text()) for path in args.inputs],
                'spectra': int(len(out['mol'])), 'structures': int(len(np.unique(out['mol'])))}
    Path(str(args.out).replace('.npz', '.manifest.json')).write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps({k: manifest[k] for k in ('merged', 'spectra', 'structures')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    q = sub.add_parser('structures')
    q.add_argument('--workers', type=int, default=12)
    q = sub.add_parser('simulate')
    q.add_argument('name')
    q.add_argument('--source', required=True, help='synth | real-train | real-validation | gen-NAME (genstruct.py build)')
    q.add_argument('--conditions', default='')
    q.add_argument('--from-rows', type=int, default=0,
                   help='synth source: simulate the (adduct, instrument, rounded energy) of up to K of every structure\'s own corpus rows')
    q.add_argument('--from-train', type=int, default=0,
                   help='synth source: K conditions per structure copied from real train-fold rows of similar molecular mass')
    q.add_argument('--window', type=int, default=2000, help='with --from-train: half-width of the mass-rank window (rows)')
    q.add_argument('--seed', type=int, default=0, help='with --from-train: sampling seed')
    q.add_argument('--hash-range', default='0,1', help='with --from-rows / --from-train: structures whose slot hash share lies in [LOW, HIGH)')
    q.add_argument('--bundle', default='builds/5Ms-I1+I3x2-L')
    q.add_argument('--members', default='0,1,2,3,4')
    q.add_argument('--limit', type=int, default=0)
    q.add_argument('--workers', type=int, default=10)
    q = sub.add_parser('annotate')
    q.add_argument('name')
    q.add_argument('out', type=Path)
    q.add_argument('--floor', type=float, default=0.02)
    q.add_argument('--max-peaks', type=int, default=inverse.MAX_PEAKS, help='E73: annotated peaks stored per spectrum')
    q.add_argument('--workers', type=int, default=12)
    q = sub.add_parser('merge')
    q.add_argument('out', type=Path)
    q.add_argument('inputs', type=Path, nargs='+')
    args = p.parse_args()
    {'structures': structures, 'simulate': simulate, 'annotate': annotate, 'merge': merge}[args.mode](args)


if __name__ == '__main__':
    main()
