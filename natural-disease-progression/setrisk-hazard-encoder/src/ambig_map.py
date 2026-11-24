#!/usr/bin/env python3
"""Train-derived map: raw ICD-9 diagnosis code -> scored disease categories it can stand for.

Training-time only (never read at inference). Diagnoses of ICD-9-coded stays whose category mapping is
ambiguous or missing are visible as raw ICD-9 codes. The training label table flags, per patient and
scored disease, `ambiguous_prior` (a history record that may or may not be that disease). A raw code c
is mapped to disease j when every training patient carrying c (at least 2) has `ambiguous_prior` for j.
The map is used by `pseudo.py` (index-stay records of the pseudo-index view: one candidate = event,
several candidates = unknown cell) and by the phenotype task in `train.py`.

    python src/ambig_map.py [--out cache/icd9_ambig_map.json]      # after prep.py --fit ... --with-first

Inputs: cache/train/labels.npz, cache/train/dx_roles.npz (training partition only).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("NDP_ROOT", "/workspace/research"))


def build(cache: Path, diseases: list[str], min_patients: int = 2, thr: float = 0.999) -> dict:
    from scipy.sparse import csr_matrix
    amb = np.load(cache / "labels.npz")["ambiguous_prior"]
    dx = np.load(cache / "dx_roles.npz")
    si, code, status = dx["si"], dx["code"], dx["status"]
    sel = (status == "ambiguous") | (status == "unmapped")
    codes, inv = np.unique(code[sel], return_inverse=True)
    M = csr_matrix((np.ones(int(sel.sum()), np.float32), (si[sel], inv)), shape=(amb.shape[0], len(codes)))
    M = (M > 0).astype(np.float32)                       # patient x code incidence
    n_c = np.asarray(M.sum(0)).ravel()
    frac = (M.T @ amb.astype(np.float32)) / np.maximum(n_c[:, None], 1)
    out = collections.defaultdict(list)
    for c, j in zip(*np.nonzero((frac >= thr) & (n_c[:, None] >= min_patients))):
        out[str(codes[c])].append(diseases[j])
    return dict(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "cache/icd9_ambig_map.json")
    ap.add_argument("--manifest", type=Path, default=Path("/workspace/data/manifest.json"))
    a = ap.parse_args()
    diseases = json.loads(a.manifest.read_text())["scored_diseases"]
    mp = build(ROOT / "cache/train", diseases)
    a.out.write_text(json.dumps(mp))
    print(f"{len(mp)} raw ICD-9 codes mapped; candidates per code:",
          dict(sorted(collections.Counter(len(v) for v in mp.values()).items())))


if __name__ == "__main__":
    main()
