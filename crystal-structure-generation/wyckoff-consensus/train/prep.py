"""Convert MP-20 CIFs into Wyckoff-orbit records (space group, orbits, standard-cell lattice)."""
import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from symm import LETTERS, hall_ops, snap_orbit, wyckoff_tables  # noqa: E402


def canonical_rep(points):
    """Lexicographically smallest point of an orbit (coords wrapped, tiny values -> 0)."""
    pts = np.asarray(points, dtype=np.float64)
    pts = pts - np.floor(pts)
    pts[np.abs(pts - 1.0) < 1e-4] = 0.0
    pts[np.abs(pts) < 1e-4] = 0.0
    key = np.round(pts, 4)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    return pts[order[0]]


def encode_structure(cif: str, symprec: float = 0.01):
    import spglib
    from pymatgen.core import Lattice, Structure

    warnings.filterwarnings("ignore")
    s = Structure.from_str(cif, fmt="cif")
    cell = (s.lattice.matrix, s.frac_coords, [int(sp.Z) for sp in s.species])
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if ds is None:
        return None
    sg, hall = int(ds.number), int(ds.hall_number)
    mult, _ = wyckoff_tables()
    prim_to_input = {}
    for i, p in enumerate(ds.mapping_to_primitive):
        prim_to_input.setdefault(int(p), i)
    std_pos = np.asarray(ds.std_positions)
    std_types = np.asarray(ds.std_types)
    orbits = {}
    for j, p in enumerate(ds.std_mapping_to_primitive):
        i = prim_to_input[int(p)]
        key = int(ds.crystallographic_orbits[i])
        orbits.setdefault(key, {"letter": ds.wyckoffs[i], "z": int(std_types[j]), "pts": []})
        orbits[key]["pts"].append(std_pos[j])
    lat = Lattice(ds.std_lattice)
    rot, trans = hall_ops(hall)
    out = []
    ok = True
    for orb in orbits.values():
        letter = orb["letter"]
        m = mult[sg][letter]
        if len(orb["pts"]) != m:
            ok = False
        rep = canonical_rep(orb["pts"])
        out.append((LETTERS.index(letter), orb["z"], rep, m))
    out.sort(key=lambda o: (o[0], o[1], tuple(np.round(o[2], 4))))
    return {
        "sg": sg,
        "hall": hall,
        "abc": tuple(float(v) for v in lat.abc),
        "angles": tuple(float(v) for v in lat.angles),
        "orbits": out,
        "n_prim": len(s),
        "n_conv": len(std_types),
        "mult_ok": ok,
        "formula": s.composition.reduced_formula,
    }


def _safe(cif):
    try:
        return encode_structure(cif)
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}


def main():
    import pandas as pd
    from joblib import Parallel, delayed

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    recs = Parallel(n_jobs=args.jobs, batch_size=64)(delayed(_safe)(c) for c in df.cif)
    for r, mid in zip(recs, df.material_id):
        if r is not None:
            r["material_id"] = mid
    with open(args.out, "wb") as f:
        pickle.dump(recs, f)
    bad = sum(1 for r in recs if r is None or "error" in r)
    print(f"{len(recs)} records, {bad} failed, mult mismatch {sum(1 for r in recs if r and 'error' not in r and not r['mult_ok'])}")


if __name__ == "__main__":
    main()
