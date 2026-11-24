"""Nearest-neighbour bond-length statistics of MP-20 train: for every ordered element pair (Z_i, Z_j), the
distribution of d(i, nearest neighbour) over training atoms i whose nearest neighbour is of species j."""
import json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")


def nn_pairs(s):
    z = np.array([sp.Z for sp in s.species])
    out = []
    for i, nbrs in enumerate(s.get_all_neighbors(r=5.0)):
        if not nbrs:
            continue
        nb = min(nbrs, key=lambda q: q.nn_distance)
        out.append((int(z[i]), int(nb.specie.Z), float(nb.nn_distance)))
    return out


def feats(cif):
    from pymatgen.core import Structure
    return nn_pairs(Structure.from_str(cif, fmt="cif"))


def main():
    df = pd.read_csv("/workspace/data/mp20/train.csv")
    res = Parallel(n_jobs=20, batch_size=64)(delayed(feats)(c) for c in df.cif)
    by = {}
    for r in res:
        for a, b, d in r:
            by.setdefault(f"{a}-{b}", []).append(np.log(d))
    stats = {k: [float(np.median(v)), float(np.std(v)), len(v), float(np.quantile(v, .05)), float(np.quantile(v, .95))]
             for k, v in by.items()}
    json.dump(stats, open("/workspace/research/data/bond_priors.json", "w"))
    sd = np.array([v[1] for v in stats.values() if v[2] >= 20])
    print(len(stats), "ordered pairs;", (np.array([v[2] for v in stats.values()]) >= 20).sum(), "with >= 20 obs; median std(log d)", np.median(sd).round(4))
    # self-consistency on train: distribution of per-structure max |u|
    mx = []
    for r in res:
        u = [np.log(d) - stats[f"{a}-{b}"][0] for a, b, d in r if stats[f"{a}-{b}"][2] >= 20]
        if u:
            mx.append((max(u), min(u), float(np.mean(np.abs(u)))))
    mx = np.array(mx)
    print("train: q50/q90/q99 of max u %s, of -min u %s, of mean|u| %s" % (
        np.quantile(mx[:, 0], [.5, .9, .99]).round(3), np.quantile(-mx[:, 1], [.5, .9, .99]).round(3),
        np.quantile(mx[:, 2], [.5, .9, .99]).round(3)))


if __name__ == "__main__":
    main()
