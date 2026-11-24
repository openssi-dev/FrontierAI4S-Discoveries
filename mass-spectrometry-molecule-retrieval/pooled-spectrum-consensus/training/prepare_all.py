#!/usr/bin/env python3
"""Prepare native MAGMa targets for EVERY train/validation spectrum.

Differences from the starter ``glacier/prepare.py`` (released-domain only):

* no adduct/instrument/collision-energy eligibility filter: ``[M+Na]+``, missing
  instrument and missing collision energy are all prepared;
* a missing collision energy is written as ``collision nan`` (ms-pred's native
  missing-energy token) and stored as NaN in the tree;
* payloads already computed by the operator's released-domain preparation can be
  reused verbatim (same source, same parameters) through ``--reuse``.

Only the public train and validation folds are read. Validation targets are
used for the validation loss only, never for fitting.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def finite_energy(row):
    energy = row.get('collision_energy')
    return isinstance(energy, (int, float)) and math.isfinite(energy)


def energy_value(row):
    return float(row['collision_energy']) if finite_energy(row) else float('nan')


_ENGINE_CACHE = {}


def _install_engine_cache():
    """Reuse the exhaustive fragment enumeration across spectra of one molecule.

    ``magma_augmentation`` only reads the engine after ``generate_fragments``;
    enumeration is >95% of the cost and depends only on the SMILES.
    """
    from ms_pred.magma import fragmentation, run_magma
    if getattr(run_magma.fragmentation, '_task_cached', False):
        return
    original = fragmentation.FragmentEngine

    class Proxy:
        _task_cached = True

        def __getattr__(self, name):
            return getattr(fragmentation, name)

        @staticmethod
        def FragmentEngine(mol_str, **kwargs):
            engine = _ENGINE_CACHE.get(mol_str)
            if engine is None:
                _ENGINE_CACHE.clear()
                engine = original(mol_str=mol_str, **kwargs)
                generate = engine.generate_fragments
                state = {'done': False}

                def generate_once():
                    if not state['done']:
                        try:
                            generate()
                        except Exception:
                            _ENGINE_CACHE.pop(mol_str, None)
                            raise
                        state['done'] = True

                engine.generate_fragments = generate_once
                _ENGINE_CACHE[mol_str] = engine
            return engine

    run_magma.fragmentation = Proxy()


def group_worker(item):
    rows, spectra_path = item
    _install_engine_cache()
    return [worker((row, spectra_path)) for row in rows]


def worker(item):
    import numpy as np
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    from ms_pred import common
    from ms_pred.magma.run_magma import magma_augmentation
    row, spectra_path = item
    name = row['query_id']
    try:
        mol = Chem.MolFromSmiles(row['target_smiles'])
        if mol is None or mol.GetNumHeavyAtoms() > 100:
            return name, None, 'invalid_or_over_100_heavy_atoms'
        if any(a.GetAtomicNum() not in common.VALID_ATOM_NUM for a in mol.GetAtoms()):
            return name, None, 'unsupported_atom'
        if row['adduct'] not in common.ion2onehot_pos:
            return name, None, 'unsupported_adduct'
        result = magma_augmentation(
            name, Path(spectra_path), {name: row['target_smiles']},
            {name: row['adduct']}, max_peaks=50, ppm_diff=20, merge_specs=False,
        )
        if result is None or not result[1]:
            return name, None, 'no_magma_fragment'
        if len(result[1]) != 1:
            return name, None, 'multiple_conditions'
        _, target = result[1][0]
        spectrum = common.MassSpec(
            energy_value(row), masses=np.asarray(row['mzs'], dtype=float),
            intens=np.asarray(row['intensities'], dtype=float),
        ).process_spec_file(parentmass=row['precursor_mz'])
        spectrum.denoise(max_num_inten=50, inten_thresh=0.001)
        energy = float(target.collision_energy)
        tree = {
            'root_canonical_smiles': target.root_canonical_smiles,
            'collision_energy': energy if math.isfinite(energy) else 'nan',
            'adduct': row['adduct'],
            'frags': {str(i): {'frag': int(frag)} for i, frag in enumerate(target.int_frags)},
            'raw_spec': spectrum.spec.tolist(),
        }
        return name, json.dumps(tree, separators=(',', ':')), None
    except Exception as error:  # keep the pool alive; record the reason
        return name, None, f'error:{type(error).__name__}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, default=Path('/workspace/data'))
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--source-root', type=Path, default=Path('/opt/ms-pred'))
    p.add_argument('--reuse', type=Path, help='existing targets.sqlite whose payloads may be copied')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit-train', type=int)
    p.add_argument('--limit-validation', type=int)
    args = p.parse_args()
    sys.path.insert(0, str(args.source_root.resolve() / 'src'))
    from ms_pred import common
    started = time.monotonic()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sources = {name: digest(args.input_root / f'{name}.jsonl') for name in ['train', 'validation']}
    config = {'source_files': sources, 'limits': [args.limit_train, args.limit_validation],
              'max_peaks': 50, 'ppm_diff': 20, 'domain': 'all_conditions',
              'reuse': str(args.reuse) if args.reuse else None}
    (root / 'preparation.json').write_text(json.dumps(config, indent=2) + '\n')
    selected, counts, identities = [], {}, {}
    for fold, limit in [('train', args.limit_train), ('validation', args.limit_validation)]:
        rows = [json.loads(line) for line in (args.input_root / f'{fold}.jsonl').open() if line.strip()]
        identities[fold] = {r['target_inchikey'].split('-')[0] for r in rows}
        all_count = len(rows)
        rows = sorted(rows, key=lambda r: hashlib.sha256(r['query_id'].encode()).hexdigest())
        rows = rows[:limit] if limit is not None else rows
        counts[fold] = {'available': all_count, 'selected': len(rows)}
        for row in rows:
            selected.append(dict(row, preparation_fold=fold))
    if identities['train'] & identities['validation']:
        raise ValueError('training and validation molecular identities overlap')
    names = [r['query_id'] for r in selected]
    if len(set(names)) != len(names):
        raise ValueError('duplicate query identifiers')
    specs_path = root / 'spectra.hdf5'
    if not specs_path.exists():
        import numpy as np
        h5 = common.HDF5Dataset(specs_path.with_suffix('.partial'), mode='w')
        try:
            for row in selected:
                peaks = np.column_stack([row['mzs'], row['intensities']])
                header = f"collision {row['collision_energy']}" if finite_energy(row) else 'collision nan'
                value = common.spec_to_ms_str([(header, peaks)], {'parentmass': row['precursor_mz']})
                h5.write_str(row['query_id'], value)
        finally:
            h5.close()
        os.replace(specs_path.with_suffix('.partial'), specs_path)
    db = sqlite3.connect(root / 'targets.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS targets (query_id TEXT PRIMARY KEY, payload TEXT, reason TEXT)')
    done = {r[0] for r in db.execute('SELECT query_id FROM targets')}
    reused = 0
    if args.reuse:
        wanted = set(names) - done
        old = sqlite3.connect(args.reuse.resolve().as_uri() + '?mode=ro', uri=True)
        for query_id, payload, reason in old.execute('SELECT query_id, payload, reason FROM targets'):
            if query_id in wanted:
                db.execute('INSERT INTO targets VALUES (?, ?, ?)', (query_id, payload, reason))
                done.add(query_id)
                reused += 1
        old.close()
        db.commit()
    groups = {}
    for r in selected:
        if r['query_id'] not in done:
            groups.setdefault(r['target_smiles'], []).append(r)
    # Largest molecules first so stragglers do not dominate the tail.
    pending = sorted(groups.values(), key=lambda g: -len(g[0]['target_smiles']))
    pending = [(g, str(specs_path)) for g in pending]
    total_pending = sum(len(g) for g, _ in pending)
    print(json.dumps({'total': len(names), 'reused': reused, 'pending': total_pending,
                      'pending_molecules': len(pending)}), flush=True)
    prepared = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, results in enumerate(executor.map(group_worker, pending, chunksize=1), 1):
            db.executemany('INSERT INTO targets VALUES (?, ?, ?)', results)
            prepared += len(results)
            if i % 200 == 0:
                db.commit()
                print(json.dumps({'prepared': prepared, 'pending': total_pending, 'molecules': i,
                                  'elapsed_seconds': time.monotonic() - started}), flush=True)
    db.commit()
    reasons = dict(db.execute('SELECT reason, COUNT(*) FROM targets WHERE payload IS NULL GROUP BY reason'))
    annotated = {r[0] for r in db.execute('SELECT query_id FROM targets WHERE payload IS NOT NULL')}
    for fold in counts:
        rows = [r for r in selected if r['preparation_fold'] == fold and r['query_id'] in annotated]
        counts[fold]['annotated'] = len(rows)
        with (root / f'{fold}.jsonl').open('w') as f:
            for row in rows:
                f.write(json.dumps(row, separators=(',', ':')) + '\n')
    db.close()
    files = {name: digest(root / name) for name in ['targets.sqlite', 'train.jsonl', 'validation.jsonl']}
    manifest = {'schema': 'massspecgym-glacier-training/all-conditions-v1', 'config': config,
                'counts': counts, 'reused': reused, 'excluded_reasons': reasons, 'files': files,
                'elapsed_seconds': time.monotonic() - started,
                'policy': 'Train for fitting; validation for selection only; no test inputs consumed.'}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
