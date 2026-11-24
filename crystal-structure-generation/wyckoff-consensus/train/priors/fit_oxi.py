#!/usr/bin/env python3
"""Oxidation-state prior fitted on the MP-20 training formulas only (data/oxi_priors.json, used by
wyckoff3/filters.oxi_score).

For every training formula with an anion former (anion rule of filters.anion_split) all charge-neutral assignments
of ONE positive oxidation state per cation element are enumerated (candidate states: every positive state in
pymatgen's periodic-table data).  P(state | element) is estimated by EM: each formula spreads one count per cation
element over its neutral assignments in proportion to their current probability.  Tables: "all" (every tested
formula) and one per anion class (O, F, X = Cl/Br/I, Q = S/Se/Te, N, H) with the global table as a Dirichlet prior
of strength 2.  No structure, energy or external data enters.

usage: fit_oxi.py TRAIN_FORMULAS_JSON OUT_JSON
"""
import json, sys, warnings
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/research/wyckoff3")
import numpy as np
from pymatgen.core import Composition, Element
import filters as FL


def em(data, symbols, prior=None, strength=0.0, iters=60):
    """data: list of assignment lists; prior: {symbol: {state: p}} used as pseudo-counts of total `strength`."""
    p = {s: {q: 1.0 / len(FL.positive_states(s)) for q in FL.positive_states(s)} for s in symbols}
    for _ in range(iters):
        cnt = {s: defaultdict(float) for s in symbols}
        for a in data:
            w = np.array([np.prod([p[s][q] for s, q in x.items()]) for x in a])
            w = w / w.sum()
            for wi, x in zip(w, a):
                for s, q in x.items():
                    cnt[s][q] += wi
        for s in symbols:
            n = sum(cnt[s].values())
            k = len(p[s])
            if prior is None:
                p[s] = {q: (cnt[s][q] + 0.05) / (n + 0.05 * k) for q in p[s]}  # no state gets exactly 0
            else:
                p[s] = {q: (cnt[s][q] + strength * prior[s][q]) / (n + strength) for q in p[s]}
    return p


def main():
    formulas = sorted(set(json.load(open(sys.argv[1]))))
    data, cls = [], []
    skipped = dict(untested=0, no_neutral=0)
    for f in formulas:
        amount = {e.symbol: int(round(v)) for e, v in Composition(f).reduced_composition.items()}
        a = FL.neutral_assignments(amount)
        if a is None:
            skipped["untested"] += 1
        elif not a:
            skipped["no_neutral"] += 1
        else:
            data.append(a)
            cls.append(FL.anion_split(amount)[2])
    print(f"{len(formulas)} formulas: {len(data)} with a single-state neutral assignment, skipped {skipped}")
    symbols = sorted({s for a in data for s in a[0]})
    glob = em(data, symbols)
    out = {"all": {s: {str(q): round(v, 5) for q, v in glob[s].items()} for s in symbols}}
    for c in sorted(set(cls)):
        sub = [a for a, k in zip(data, cls) if k == c]
        pc = em(sub, symbols, prior=glob, strength=2.0)
        out[c] = {s: {str(q): round(v, 5) for q, v in pc[s].items()} for s in symbols}
        print(f"class {c}: {len(sub)} formulas")
    json.dump({"source": "MP-20 train formulas; geom/fit_oxi.py", "p": out}, open(sys.argv[2], "w"), indent=0)
    if "-v" in sys.argv:
        for s in sorted(symbols, key=lambda s: Element(s).Z):
            if len(FL.positive_states(s)) > 1:
                print(f"{s:3s} all: " + " ".join(f"{q}+:{v:.2f}" for q, v in sorted(glob[s].items()) if v >= 0.03) + "   | O: "
                      + " ".join(f"{q}+:{float(v):.2f}" for q, v in sorted(out["O"][s].items(), key=lambda t: int(t[0])) if float(v) >= 0.03))


if __name__ == "__main__":
    main()
