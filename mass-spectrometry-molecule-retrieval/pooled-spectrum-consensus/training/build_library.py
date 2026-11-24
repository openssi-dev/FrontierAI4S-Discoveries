#!/usr/bin/env python3
"""Build the train-fold spectral library used by the library-neighbour branch (pkg/library.py).

build_library.py OUT_DIR [--bin 0.01] [--prior-sample 1024] [--seed 0]

Inputs: /workspace/data/train.jsonl (train-fold spectra) and inv/real-train.npz (train-fold
structure index and 4096-bit Morgan fingerprints, made by prepare_inv.py from the same file).
No validation or test record is read. Output: OUT_DIR/train-library.pt and manifest.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(HERE / 'pkg'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--train', type=Path, default=Path('/workspace/data/train.jsonl'))
    parser.add_argument('--store', type=Path, default=RESEARCH / 'inv' / 'real-train.npz')
    parser.add_argument('--bin', type=float, default=0.01)
    parser.add_argument('--prior-sample', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    import torch
    import library
    started = time.monotonic()
    store = np.load(args.store)
    row, molecule, fingerprints = store['row'], store['mol'], store['fps']
    order = np.argsort(molecule, kind='stable')
    wanted = {int(r): n for n, r in enumerate(row[order])}
    records = [None] * len(order)
    folds = set()
    with args.train.open() as stream:
        for number, line in enumerate(stream):
            if number in wanted:
                item = json.loads(line)
                folds.add(item.get('fold', 'train'))
                records[wanted[number]] = (np.asarray(item['mzs'], dtype=np.float64),
                                           np.asarray(item['intensities'], dtype=np.float64), float(item['precursor_mz']))
    if any(r is None for r in records) or folds - {'train'}:
        raise ValueError(f'library source is not the complete train fold: {folds}')
    sample = np.random.default_rng(args.seed).choice(len(fingerprints), args.prior_sample, replace=False)
    asset = library.build(records, molecule[order], fingerprints, args.bin, sample)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(asset, args.out / 'train-library.pt')
    manifest = {'schema': 'train-library/v1', 'fold': 'train', 'spectra': len(records), 'molecules': int(len(fingerprints)),
                'bin': args.bin, 'prior_sample': args.prior_sample, 'prior_seed': args.seed,
                'fragment_entries': int(asset['frag']['data'].numel()), 'loss_entries': int(asset['loss']['data'].numel()),
                'source': str(args.train), 'source_sha256': sha256(args.train),
                'structure_store': str(args.store), 'structure_store_sha256': sha256(args.store),
                'sha256': sha256(args.out / 'train-library.pt'), 'elapsed_seconds': time.monotonic() - started}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
