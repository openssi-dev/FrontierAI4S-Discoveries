"""Fit simple geometry priors on MP-20 train only: per-element atomic volumes (NNLS) and per-pair minimum distances."""
import json, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

def feats(cif):
    from pymatgen.core import Structure
    s = Structure.from_str(cif, fmt="cif")
    z = np.array([sp.Z for sp in s.species])
    dm = s.distance_matrix.copy()
    np.fill_diagonal(dm, np.inf)
    # self-image distance for single-atom sites: shortest lattice vector approx
    pairs = {}
    n = len(s)
    nn = s.get_all_neighbors(r=4.0)
    for i in range(n):
        for nb in nn[i]:
            a, b = sorted((int(z[i]), int(nb.specie.Z)))
            d = float(nb.nn_distance)
            k = f"{a}-{b}"
            if d < pairs.get(k, 99.0):
                pairs[k] = d
    counts = np.bincount(z, minlength=101)
    return counts, s.volume, pairs

def main():
    df = pd.read_csv("/workspace/data/mp20/train.csv")
    res = Parallel(n_jobs=20, batch_size=64)(delayed(feats)(c) for c in df.cif)
    X = np.stack([r[0] for r in res]).astype(float)
    V = np.array([r[1] for r in res])
    from scipy.optimize import nnls
    used = X.sum(0) > 0
    v, _ = nnls(X[:, used], V)
    vol = np.zeros(101); vol[used] = v
    pred = X @ vol
    lr = np.log(V / pred)
    print("volume model: log-ratio std %.3f, q01 %.3f q05 %.3f q95 %.3f q99 %.3f" % (lr.std(), *np.quantile(lr, [.01, .05, .95, .99])))
    pair_all = {}
    for r in res:
        for k, d in r[2].items():
            pair_all.setdefault(k, []).append(d)
    pair_min = {k: float(np.min(v)) for k, v in pair_all.items()}
    pair_q05 = {k: float(np.quantile(v, 0.05)) for k, v in pair_all.items()}
    pair_n = {k: len(v) for k, v in pair_all.items()}
    json.dump({"atomic_volume": vol.tolist(), "pair_min": pair_min, "pair_q05": pair_q05, "pair_n": pair_n,
               "logratio_std": float(lr.std())}, open("/workspace/research/data/geom_priors.json", "w"))
    print(len(pair_min), "pairs")

if __name__ == "__main__":
    main()
