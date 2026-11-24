#!/usr/bin/env python3
"""Compact store of the supplied synthetic-augmentation spectra (ICEBERG simulations).

Reads ``synthetic_augmentation/labels.tsv`` and a local copy of ``subformulae.sqlite``
(``copy_synth.sh``; sqlite page reads are very slow on the network file system) and writes

* ``spectra.npz``     per spectrum: structure index, adduct (0 ``[M+H]+``, 1 ``[M+Na]+``),
                      labelled instrument (0 Orbitrap, 1 QTOF), collision energy in eV (from the
                      spectrum name, NaN if absent), peak offsets; per peak: m/z (the theoretical
                      ``mono_mass`` of the assigned subformula ion) and intensity;
* ``structures.json`` canonical heavy-atom SMILES (the inference canonicalization), exact mass
                      and 2D InChIKey block of every supported structure;
* ``manifest.json``   counts, parameters and sha256 of inputs and outputs.

Intensity space: the payload's ``ms2_inten`` squared, strongest ``--max-peaks`` peaks,
maximum scaled to 1. Squaring makes the peak-height distribution match the prepared real
targets (``raw_spec`` = square root of max-normalized intensity): real mean sum 5.7 /
15.7 peaks above 0.1, synthetic squared 5.4 / 12.9, synthetic as stored 13.6 / 43.8.

Only the synthetic corpus is read here: no train/validation/test spectrum or label.

Usage: prepare_synth.py OUT_DIR [--sqlite /tmp/synth/subformulae.sqlite] [--workers 11]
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

LABELS = Path('/workspace/data/synthetic_augmentation/labels.tsv')
SOURCE = Path('/workspace/research/ms-pred/src')
PACKAGE = Path(__file__).resolve().parent / 'pkg'
ADDUCT = {'[M+H]+': 0, '[M+Na]+': 1}
INSTRUMENT = {'Orbitrap': 0, 'QTOF': 1}
ENERGY = re.compile(r'_ev-(\d+(?:\.\d+)?)$')
STATE = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def describe_chunk(chunk):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(PACKAGE))
    import infer
    out = []
    for smiles in chunk:
        info = infer.canonical_support(smiles)
        if info is None:
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(info[0])
        if mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1:
            out.append(None)
            continue
        out.append((info[0], float(ExactMolWt(mol)), Chem.MolToInchiKey(mol)[:14]))
    return out


def extract(job):
    """Peaks of one key range, in key order."""
    low, high = job
    db = sqlite3.connect(f"file:{STATE['sqlite']}?mode=ro", uri=True)
    names, counts, mzs, intens = [], [], [], []
    limit = STATE['max_peaks']
    for spec, payload in db.execute('SELECT spec, payload FROM subformulae WHERE spec >= ? AND spec < ? ORDER BY spec',
                                    (low, high)):
        table = json.loads(payload).get('output_tbl') or {'mono_mass': [], 'ms2_inten': []}   # null: no peak
        mz = np.asarray(table['mono_mass'], dtype=np.float64)
        inten = np.asarray(table['ms2_inten'], dtype=np.float64) ** 2
        keep = np.isfinite(mz) & np.isfinite(inten) & (inten > 0) & (mz > 0)
        mz, inten = mz[keep], inten[keep]
        if len(mz) > limit:
            top = np.argsort(-inten, kind='stable')[:limit]
            mz, inten = mz[top], inten[top]
        if len(mz):
            inten = inten / inten.max()
            order = np.argsort(mz, kind='stable')
            mz, inten = mz[order], inten[order]
        names.append(spec)
        counts.append(len(mz))
        mzs.append(mz.astype(np.float32))
        intens.append(inten.astype(np.float32))
    db.close()
    return (names, np.asarray(counts, dtype=np.int32),
            np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
            np.concatenate(intens) if intens else np.zeros(0, np.float32))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--sqlite', type=Path, default=Path('/tmp/synth/subformulae.sqlite'))
    p.add_argument('--workers', type=int, default=11)
    p.add_argument('--max-peaks', type=int, default=50)
    args = p.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    STATE.update(sqlite=str(args.sqlite), max_peaks=args.max_peaks)

    labels = {}
    smiles_list, smiles_index = [], {}
    with LABELS.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            index = smiles_index.get(row['smiles'])
            if index is None:
                index = smiles_index[row['smiles']] = len(smiles_list)
                smiles_list.append(row['smiles'])
            energy = ENERGY.search(row['spec'])
            labels[row['spec']] = (index, ADDUCT.get(row['ionization'], 255), INSTRUMENT.get(row['instrument'], 255),
                                   float(energy.group(1)) if energy else float('nan'))
    print(json.dumps({'labels': len(labels), 'label_smiles': len(smiles_list),
                      'seconds': time.monotonic() - started}), flush=True)

    chunks = [smiles_list[i:i + 2000] for i in range(0, len(smiles_list), 2000)]
    with multiprocessing.Pool(args.workers) as pool:
        described = [d for part in pool.imap(describe_chunk, chunks, chunksize=1) for d in part]
    structures, structure_of, by_canonical = [], {}, {}
    for index, info in enumerate(described):
        if info is None:
            continue
        slot = by_canonical.get(info[0])
        if slot is None:
            slot = by_canonical[info[0]] = len(structures)
            structures.append({'smiles': info[0], 'mass': info[1], 'block': info[2]})
        structure_of[index] = slot
    print(json.dumps({'supported_label_smiles': len(structure_of), 'structures': len(structures),
                      'seconds': time.monotonic() - started}), flush=True)

    prefixes = sorted({name.rsplit('_', 4)[0] for name in labels})       # msg_synth_filt_part_NNN
    jobs = []
    for prefix in prefixes:                      # split each part further on the instrument token
        for token in ('_Orbitrap_', '_QTOF_'):
            jobs.append((prefix + token, prefix + token[:-1] + '`'))      # '`' is the successor of '_'
    with multiprocessing.Pool(args.workers) as pool:
        parts = pool.map(extract, jobs, chunksize=1)
    seen = sum(len(part[0]) for part in parts)
    print(json.dumps({'payloads': seen, 'seconds': time.monotonic() - started}), flush=True)
    if seen != len(labels):
        db = sqlite3.connect(f'file:{args.sqlite}?mode=ro', uri=True)
        total = db.execute('SELECT COUNT(*) FROM subformulae').fetchone()[0]
        db.close()
        raise SystemExit(f'key-range split covered {seen} payloads; labels {len(labels)}; table {total}')

    structure, adduct, instrument, energy, counts, mz, inten = [], [], [], [], [], [], []
    skipped = {'unsupported_structure': 0, 'unknown_condition': 0, 'no_peaks': 0}
    for names, part_counts, part_mz, part_inten in parts:
        starts = np.concatenate([[0], np.cumsum(part_counts)])
        keep_rows = np.zeros(len(names), dtype=bool)
        for i, name in enumerate(names):
            index, a, ins, ev = labels[name]
            slot = structure_of.get(index)
            if slot is None:
                skipped['unsupported_structure'] += 1
            elif a == 255 or ins == 255:
                skipped['unknown_condition'] += 1
            elif part_counts[i] == 0:
                skipped['no_peaks'] += 1
            else:
                keep_rows[i] = True
                structure.append(slot)
                adduct.append(a)
                instrument.append(ins)
                energy.append(ev)
        peak_keep = np.repeat(keep_rows, part_counts)
        counts.append(part_counts[keep_rows])
        mz.append(part_mz[peak_keep])
        inten.append(part_inten[peak_keep])
        assert starts[-1] == len(part_mz)
    counts = np.concatenate(counts)
    offset = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    np.savez(args.output / 'spectra.npz',
             structure=np.asarray(structure, dtype=np.int32), adduct=np.asarray(adduct, dtype=np.uint8),
             instrument=np.asarray(instrument, dtype=np.uint8), energy=np.asarray(energy, dtype=np.float32),
             offset=offset, mz=np.concatenate(mz), inten=np.concatenate(inten))
    (args.output / 'structures.json').write_text(json.dumps(structures))
    used = len(set(structure))
    manifest = {
        'schema': 'allcond-synthetic/v1',
        'sources': {'labels.tsv': digest(LABELS),
                    'subformulae.sqlite': json.loads((LABELS.parent / 'manifest.json').read_text())['files']['subformulae.sqlite']['sha256']},
        'parameters': {'max_peaks': args.max_peaks, 'intensity': 'ms2_inten squared, max scaled to 1',
                       'mz': 'mono_mass'},
        'counts': {'label_rows': len(labels), 'spectra': int(len(counts)), 'peaks': int(offset[-1]),
                   'structures': len(structures), 'structures_with_spectra': used, 'skipped': skipped,
                   'adduct': {k: int((np.asarray(adduct) == v).sum()) for k, v in ADDUCT.items()},
                   'instrument': {k: int((np.asarray(instrument) == v).sum()) for k, v in INSTRUMENT.items()},
                   'energy_missing': int(np.isnan(np.asarray(energy)).sum())},
        'files': {name: digest(args.output / name) for name in ('spectra.npz', 'structures.json')},
        'elapsed_seconds': time.monotonic() - started,
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
