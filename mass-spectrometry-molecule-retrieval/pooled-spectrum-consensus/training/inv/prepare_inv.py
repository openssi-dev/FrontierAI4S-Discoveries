#!/usr/bin/env python3
"""Training/evaluation stores for the inverse branch (``pkg/inverse.py``).

prepare_inv.py synth OUT_DIR [--sqlite /tmp/synth/subformulae.sqlite]
    Supplied synthetic corpus: root formula = the corpus' ``cand_form``, peak sub-formulae =
    the corpus' own assignment (identical to ``inverse.SubformulaTable`` at 20 ppm / 4 mDa,
    see ``check_assign.py``), intensity = ``ms2_inten`` squared (as in ``prepare_synth.py``).
prepare_inv.py real OUT_DIR --fold train|validation
    Experimental spectra of a labelled fold annotated under the LABEL formula (training
    targets for train; a diagnostic only for validation).
prepare_inv.py pools OUT_DIR --input INPUT_ROOT
    Inference-style store of a query set: every query annotated under every distinct
    candidate formula of its pool, plus candidate fingerprints. Reads no label.

Stores (npz): root int16 [N,E]; offset int64 [N+1]; peaks uint8 [T,E]; inten float32 [T]
(strongest first, at most ``inverse.MAX_PEAKS`` per spectrum); adduct, instrument uint8 [N];
energy float32 [N] (NaN = not recorded); mol int32 [N] -> fps uint8 [M,512].
"""
import argparse
import csv
import hashlib
import json
import multiprocessing
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
import inverse
import invrun

DATA = Path('/workspace/data')
LABELS = DATA / 'synthetic_augmentation' / 'labels.tsv'
ENERGY = re.compile(r'_ev-(\d+(?:\.\d+)?)$')
PPM, FLOOR = invrun.PPM, invrun.FLOOR
STATE = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


instrument_index = invrun.instrument_index


def fingerprint_chunk(chunk):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for smiles in chunk:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            out.append(None)
            continue
        formula = inverse.mol_formula(mol)
        out.append(None if formula is None else (inverse.fingerprint(mol), formula, Chem.GetFormalCharge(mol)))
    return out


def fingerprints(smiles_list, workers):
    chunks = [smiles_list[i:i + 2000] for i in range(0, len(smiles_list), 2000)]
    with multiprocessing.Pool(workers) as pool:
        return [d for part in pool.imap(fingerprint_chunk, chunks, chunksize=1) for d in part]


def save(out, name, rows, fps, extra):
    """rows: list of (root, peaks, inten, adduct, instrument, energy, mol)."""
    counts = np.array([len(r[2]) for r in rows], dtype=np.int64)
    np.savez(out / name,
             root=np.stack([r[0] for r in rows]).astype(np.int16),
             offset=np.concatenate([[0], np.cumsum(counts)]),
             peaks=np.concatenate([r[1] for r in rows]).astype(np.uint8),
             inten=np.concatenate([r[2] for r in rows]).astype(np.float32),
             adduct=np.array([r[3] for r in rows], dtype=np.uint8),
             instrument=np.array([r[4] for r in rows], dtype=np.uint8),
             energy=np.array([r[5] for r in rows], dtype=np.float32),
             mol=np.array([r[6] for r in rows], dtype=np.int32),
             fps=fps, **extra)


# --------------------------------------------------------------------------
# synthetic corpus
# --------------------------------------------------------------------------

def extract_synth(job):
    low, high = job
    db = sqlite3.connect(f"file:{STATE['sqlite']}?mode=ro", uri=True)
    cache = {}
    names, roots, adducts, counts, peaks, intens = [], [], [], [], [], []
    for spec, payload in db.execute('SELECT spec, payload FROM subformulae WHERE spec >= ? AND spec < ? ORDER BY spec',
                                    (low, high)):
        data = json.loads(payload)
        table = data.get('output_tbl')
        root = inverse.parse_formula(data['cand_form'])
        if not table or root is None or data['cand_ion'] not in inverse.ADDUCTS:
            continue
        inten = np.asarray(table['ms2_inten'], dtype=np.float64) ** 2
        order = np.argsort(-inten, kind='stable')[:inverse.MAX_PEAKS]
        rows = []
        for k in order:
            text = table['formula'][k]
            vec = cache.get(text)
            if vec is None:
                vec = cache[text] = inverse.parse_formula(text)
            rows.append(vec)
        if not rows or any(v is None for v in rows):
            continue
        inten = inten[order] / inten[order].max()
        names.append(spec)
        roots.append(root)
        adducts.append(inverse.ADDUCTS.index(data['cand_ion']))
        counts.append(len(rows))
        peaks.append(np.minimum(np.stack(rows), 255).astype(np.uint8))
        intens.append(inten.astype(np.float32))
    db.close()
    return (names, np.stack(roots).astype(np.int16), np.array(adducts, dtype=np.uint8), np.array(counts, dtype=np.int32),
            np.concatenate(peaks), np.concatenate(intens))


def run_synth(args):
    started = time.monotonic()
    STATE['sqlite'] = str(args.sqlite)
    labels, smiles_list, smiles_index = {}, [], {}
    with LABELS.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            index = smiles_index.get(row['smiles'])
            if index is None:
                index = smiles_index[row['smiles']] = len(smiles_list)
                smiles_list.append(row['smiles'])
            energy = ENERGY.search(row['spec'])
            labels[row['spec']] = (index, instrument_index(row['instrument']), float(energy.group(1)) if energy else float('nan'))
    described = fingerprints(smiles_list, args.workers)
    print(json.dumps({'labels': len(labels), 'label_smiles': len(smiles_list),
                      'described': sum(d is not None for d in described), 'seconds': time.monotonic() - started}), flush=True)
    prefixes = sorted({name.rsplit('_', 4)[0] for name in labels})
    jobs = [(prefix + token, prefix + token[:-1] + '`') for prefix in prefixes for token in ('_Orbitrap_', '_QTOF_')]
    with multiprocessing.Pool(args.workers) as pool:
        parts = pool.map(extract_synth, jobs, chunksize=1)
    print(json.dumps({'payloads_kept': sum(len(p[0]) for p in parts), 'seconds': time.monotonic() - started}), flush=True)
    slot_of, fps = {}, []
    root, adduct, instrument, energy, mol, counts, peaks, inten = [], [], [], [], [], [], [], []
    skipped = {'structure': 0, 'formula_mismatch': 0}
    for names, part_root, part_adduct, part_counts, part_peaks, part_inten in parts:
        keep = np.zeros(len(names), dtype=bool)
        for i, name in enumerate(names):
            index, ins, ev = labels[name]
            info = described[index]
            if info is None:
                skipped['structure'] += 1
                continue
            if not np.array_equal(info[1], part_root[i]):
                skipped['formula_mismatch'] += 1
                continue
            slot = slot_of.get(index)
            if slot is None:
                slot = slot_of[index] = len(fps)
                fps.append(info[0])
            keep[i] = True
            instrument.append(ins)
            energy.append(ev)
            mol.append(slot)
        root.append(part_root[keep])
        adduct.append(part_adduct[keep])
        counts.append(part_counts[keep])
        mask = np.repeat(keep, part_counts)
        peaks.append(part_peaks[mask])
        inten.append(part_inten[mask])
    counts = np.concatenate(counts)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / 'synth.npz', root=np.concatenate(root), offset=np.concatenate([[0], np.cumsum(counts, dtype=np.int64)]),
             peaks=np.concatenate(peaks), inten=np.concatenate(inten), adduct=np.concatenate(adduct),
             instrument=np.array(instrument, dtype=np.uint8), energy=np.array(energy, dtype=np.float32),
             mol=np.array(mol, dtype=np.int32), fps=np.stack(fps))
    manifest = {'schema': 'allcond-inverse-synth/v1', 'spectra': int(len(counts)), 'structures': len(fps),
                'peaks': int(counts.sum()), 'skipped': skipped, 'max_peaks': inverse.MAX_PEAKS,
                'intensity': 'ms2_inten squared, max scaled to 1', 'sources': {'labels.tsv': digest(LABELS)},
                'sha256': digest(args.output / 'synth.npz'), 'elapsed_seconds': time.monotonic() - started}
    (args.output / 'synth.manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest, indent=1))


# --------------------------------------------------------------------------
# labelled experimental folds (label formula)
# --------------------------------------------------------------------------

def annotate_real_chunk(chunk):
    out = []
    tables = {}
    for row, formula in chunk:
        key = formula.tobytes()
        table = tables.get(key)
        if table is None:
            if len(tables) > 64:
                tables.clear()
            table = tables[key] = inverse.SubformulaTable(formula)
        mz, inten = inverse.select_peaks(row['mzs'], row['intensities'])
        peaks, kept = inverse.annotate(table, mz, inten, row['adduct'], PPM, FLOOR)
        out.append((peaks, kept, len(mz), float(inten.sum()), float(kept.sum())))
    return out


def run_real(args):
    started = time.monotonic()
    path = DATA / f'{args.fold}.jsonl'
    rows = [json.loads(line) for line in path.open()]
    smiles_list, smiles_index = [], {}
    for row in rows:
        if row['target_smiles'] not in smiles_index:
            smiles_index[row['target_smiles']] = len(smiles_list)
            smiles_list.append(row['target_smiles'])
    described = fingerprints(smiles_list, args.workers)
    jobs, kept_rows, skipped = [], [], {'structure': 0, 'adduct': 0}
    for i, row in enumerate(rows):
        info = described[smiles_index[row['target_smiles']]]
        if info is None:
            skipped['structure'] += 1
        elif row['adduct'] not in inverse.ADDUCTS:
            skipped['adduct'] += 1
        else:
            jobs.append(({k: row[k] for k in ('mzs', 'intensities', 'adduct')}, info[1]))
            kept_rows.append(i)
    chunks = [jobs[i:i + 500] for i in range(0, len(jobs), 500)]
    with multiprocessing.Pool(args.workers) as pool:
        annotated = [a for part in pool.imap(annotate_real_chunk, chunks, chunksize=1) for a in part]
    slot_of, fps, out = {}, [], []
    for i, (peaks, inten, _, _, _) in zip(kept_rows, annotated):
        row = rows[i]
        index = smiles_index[row['target_smiles']]
        slot = slot_of.get(index)
        if slot is None:
            slot = slot_of[index] = len(fps)
            fps.append(described[index][0])
        energy = row['collision_energy']
        out.append((described[index][1], peaks, inten, inverse.ADDUCTS.index(row['adduct']),
                    instrument_index(row['instrument_type']), float('nan') if energy is None else float(energy), slot))
    args.output.mkdir(parents=True, exist_ok=True)
    name = f'real-{args.fold}.npz'
    save(args.output, name, out, np.stack(fps), {'row': np.array(kept_rows, dtype=np.int64)})
    selected = np.array([a[2] for a in annotated])
    total = np.array([a[3] for a in annotated])
    explained = np.array([a[4] for a in annotated])
    manifest = {'schema': 'allcond-inverse-real/v1', 'fold': args.fold, 'spectra': len(out), 'structures': len(fps),
                'skipped': skipped, 'ppm': PPM, 'floor': FLOOR, 'max_peaks': inverse.MAX_PEAKS,
                'mean_selected_peaks': float(selected.mean()), 'mean_annotated_peaks': float(np.mean([len(a[1]) for a in annotated])),
                'no_annotated_peak': int(sum(len(a[1]) == 0 for a in annotated)),
                'mean_explained_intensity': float(np.mean(explained / np.maximum(total, 1e-9))),
                'source_sha256': digest(path), 'sha256': digest(args.output / name),
                'elapsed_seconds': time.monotonic() - started}
    (args.output / f'real-{args.fold}.manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest, indent=1))


# --------------------------------------------------------------------------
# inference-style store: queries x distinct candidate formulae
# --------------------------------------------------------------------------

def run_pools(args):
    started = time.monotonic()
    queries = [json.loads(line) for line in (args.input / 'queries.jsonl').open()]
    pools = {}
    for line in (args.input / 'candidate_pools.jsonl').open():
        pool = json.loads(line)
        pools[pool['candidate_pool_id']] = pool['candidates']
    store = invrun.build_store(queries, pools, args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f'pools-{args.input.name}.npz'
    np.savez(args.output / name, **store)
    manifest = {'schema': 'allcond-inverse-pools/v1', 'input': str(args.input), 'queries': len(queries),
                'pools': len(store['pool_id']), 'pairs': int(len(store['offset']) - 1),
                'distinct_formulae': int(store['pool_formula_start'][-1]), 'candidates': int(store['pool_cand_start'][-1]),
                'unsupported_candidates': int((store['cand_formula'] < 0).sum()),
                'mean_annotated_peaks': float(np.diff(store['offset']).mean()), 'ppm': PPM, 'floor': FLOOR,
                'query_sha256': digest(args.input / 'queries.jsonl'), 'sha256': digest(args.output / name),
                'elapsed_seconds': time.monotonic() - started}
    (args.output / f'pools-{args.input.name}.manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['synth', 'real', 'pools'])
    p.add_argument('output', type=Path)
    p.add_argument('--sqlite', type=Path, default=Path('/tmp/synth/subformulae.sqlite'))
    p.add_argument('--fold', default='train')
    p.add_argument('--input', type=Path)
    p.add_argument('--workers', type=int, default=11)
    p.add_argument('--top-peaks', type=int, default=50, help='E73: strongest measured peaks offered to the annotation')
    p.add_argument('--max-peaks', type=int, default=inverse.MAX_PEAKS, help='E73: annotated / simulated peaks stored per spectrum')
    args = p.parse_args()
    if args.max_peaks != inverse.MAX_PEAKS or args.top_peaks != 50:      # before the worker pools fork
        inverse.MAX_PEAKS = args.max_peaks
        assert inverse.select_peaks.__defaults__ == (50,) and len(inverse.annotate.__defaults__) == 1
        inverse.select_peaks.__defaults__ = (args.top_peaks,)
        inverse.annotate.__defaults__ = (args.max_peaks,)
    {'synth': run_synth, 'real': run_real, 'pools': run_pools}[args.mode](args)


if __name__ == '__main__':
    main()
