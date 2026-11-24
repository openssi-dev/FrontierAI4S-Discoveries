#!/usr/bin/env python3
"""Bond-valence parameters fitted on the MP-20 training structures only (development probe).

For every training structure whose formula is tested by the oxidation-state prior (filters.oxi_score: one
positive state per cation element, anions at their closed-shell charge) and for every cation site i with state
v_i, the bond-valence parameter that makes the site's valence sum exact is
    R0_i = b * ln(v_i / sum_j exp(-d_ij / b)),   b = 0.37 A,  j = anion neighbours within CUT.
Only sites whose anion neighbours are all of one species are used.  The table holds the median R0 per
(cation Z, state, anion Z) with the number of sites and the spread.  No energy or external data enters.

usage: fit_bvs.py OUT_JSON
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/research/wyckoff4")
B = 0.37
CUT = 6.0


def best_assignment(composition):
    """{symbol: charge} for every element (most probable neutral assignment under the oxidation prior)."""
    import filters as FL

    table = FL._oxi()
    amount = {e.symbol: int(round(v)) for e, v in composition.reduced_composition.items()}
    assignments = FL.neutral_assignments(amount)
    if not assignments:
        return None
    cls = table.get(FL.anion_split(amount)[2], table["all"])
    best, arg = -np.inf, None
    for a in assignments:
        lp = sum(np.log(max(float(cls.get(s, table["all"].get(s, {})).get(str(q), 0.0)), 1e-6)) for s, q in a.items())
        if lp > best:
            best, arg = lp, a
    out = dict(arg)
    for s in amount:
        if s not in out:
            out[s] = FL._CLOSED_SHELL[s]
    return out


def sites(cif):
    from pymatgen.core import Structure

    s = Structure.from_str(cif, fmt="cif")
    charge = best_assignment(s.composition)
    if charge is None:
        return []
    sym = [sp.symbol for sp in s.species]
    out = []
    for i, nbrs in enumerate(s.get_all_neighbors(r=CUT)):
        if charge[sym[i]] <= 0:
            continue
        an = [(q.specie.symbol, q.nn_distance) for q in nbrs if charge[q.specie.symbol] < 0]
        kinds = {a for a, _ in an}
        if len(kinds) != 1:
            continue
        ssum = sum(np.exp(-d / B) for _, d in an)
        out.append((s[i].specie.Z, int(charge[sym[i]]), s[an[0][0]].specie.Z if False else an[0][0],
                    float(B * np.log(charge[sym[i]] / ssum))))
    return out


def main():
    from pymatgen.core import Element

    df = pd.read_csv("/workspace/data/mp20/train.csv")
    res = Parallel(n_jobs=6, batch_size=64)(delayed(sites)(c) for c in df.cif)
    by = {}
    n_struct = 0
    for r in res:
        n_struct += bool(r)
        for z, v, a, r0 in r:
            by.setdefault(f"{z}|{v}|{Element(a).Z}", []).append(r0)
    table = {k: [float(np.median(v)), len(v), float(np.median(np.abs(np.array(v) - np.median(v))))]
             for k, v in by.items()}
    json.dump({"b": B, "cut": CUT, "r0": table}, open(sys.argv[1], "w"))
    n = np.array([v[1] for v in table.values()])
    mad = np.array([v[2] for v in table.values() if v[1] >= 10])
    print(f"{n_struct} structures, {len(table)} (cation, state, anion) keys, {int((n >= 10).sum())} with >= 10 sites; "
          f"median MAD(R0) {np.median(mad):.3f} A")
    for k in ("22|4|8", "38|2|8", "26|3|8", "57|3|8", "11|1|9", "55|1|17"):
        print(k, table.get(k))


if __name__ == "__main__":
    main()
