import argparse
from pathlib import Path
import glob, re
import numpy as np
parser = argparse.ArgumentParser(description="Fit the affine gap-target map from development equilibria")
parser.add_argument("equilibria", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
# collect unique target rows over all cases/plants
X, Y, C = [], [], []
seen = set()
for f in sorted(glob.glob(str(args.equilibria / "plant_mastu_*.npz"))):
    case = re.search(r"plant_mastu_(.+)_\d+\.npz", f).group(1)
    try:
        P = np.load(f, allow_pickle=True)
    except Exception as e:
        continue
    t = P["tgt"][:, :70]
    y = np.stack([P["gaps_t"][:, 0], P["gaps_t"][:, 1], P["gapz"], P["zcur_t"], P["zx_t"]], 1)
    u, idx = np.unique(np.round(t, 9), axis=0, return_index=True)
    for i in idx:
        key = t[i].tobytes()
        if key in seen: continue
        seen.add(key); X.append(t[i]); Y.append(y[i]); C.append(case)
X = np.array(X); Y = np.array(Y); C = np.array(C)
print(X.shape, {c: int((C == c).sum()) for c in np.unique(C)})
print("flags unique", np.unique(X[:, 68:70], axis=0))
# are targets identical across plants? per case count of distinct final targets was implied by dedupe
A = np.hstack([X[:, :68], np.ones((len(X), 1))])
print("rank", np.linalg.matrix_rank(A, tol=1e-8), np.linalg.svd(A, compute_uv=False)[:8])
W, res, rk, sv = np.linalg.lstsq(A, Y[:, :4], rcond=1e-9)
E = A @ W - Y[:, :4]
print("max abs fit error [Rin_t, Rout_t, gapz, zcur_t]:", np.abs(E).max(0))
print("zx_t - lower X target z:", np.abs(Y[:, 4] - X[:, 65]).max())
print("|W| max", np.abs(W).max(), "norm", np.linalg.norm(W))
# robustness: perturb X by 1e-6 (obs rounding?) effect
print("sens to 1e-6 perturbation:", np.abs(np.random.randn(*A.shape) * 1e-6 @ W).max(0))
np.savez(args.output, W=W, X=X, Y=Y, case=C)
# gap row index along sequence
jrow = np.round((Y[:, 2] + 2.2) / (4.4 / 64)).astype(int)
print("rows used:", np.unique(jrow, return_counts=True))
print("gapz range per case:", {c: (float(Y[C == c, 2].min()), float(Y[C == c, 2].max())) for c in np.unique(C)})
