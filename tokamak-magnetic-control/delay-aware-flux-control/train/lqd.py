"""Model-based vertical compensator (H-lqg): design library and builder.

A design for supply delay d is an observer-based compensator on ONE plant linearisation (specimen) with the 11
coil-current loops closed and the delay line of the 12 supplies in the state:

    measurement  y_k  = Z*Ip deviation from the target (A m)  (= -zip_err of the controller)
    estimate     xh   = xb + L (y_k - C xb)
    command      u6_k = -K xh  (+ ki * integral of -y, kept from the PD law)
    prediction   xb'  = A xh + B u6_applied

K: discrete LQR with weights y^2 + r u^2 (r large = minimum-energy stabilisation), L: Kalman gain for input noise w
[V] on the P6 command and measurement noise sz [A m] (large w/sz = loop-transfer recovery at the plant input).

    python lab/lqd.py --out models/lq_a.npz --d0 FILE:r:w --d1 FILE:r:w --d2 FILE:r:w [--sz 1500]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DT = 5e-4


def aug(p, delay):
    """Plant with the current loops closed and the delay on all 12 supplies; input = P6 command."""
    n = p.n
    N = n + 12 * delay
    A = np.zeros((N, N)); B = np.zeros(N)
    A[:n, :n] = p.Ad
    if delay == 0:
        A[:n, :n] += p.Bd @ p.Kc; B[:n] = p.Bd[:, 11]
    else:
        o = n
        A[:n, o:o + 12] = p.Bd
        for j in range(delay - 1):
            A[o + 12 * j:o + 12 * (j + 1), o + 12 * (j + 1):o + 12 * (j + 2)] = np.eye(12)
        A[o + 12 * (delay - 1):o + 12 * delay, :n] = p.Kc
        B[o + 12 * (delay - 1) + 11] = 1.0
    C = np.zeros(N); C[:n] = p.cz
    return A, B, C


def design(p, delay, r, w, sz=1500.0, wd=0.0, q=None):
    """-> dict(A, B, C, K, L) (float64).  wd > 0: the model is augmented with a random-walk input disturbance d on
    the P6 command (step std wd [V] per step) that the observer estimates and the command cancels (integral
    action that is consistent with the observer; with a clipped command it does not wind up)."""
    A, B, C = aug(p, delay)
    N = A.shape[0]
    Cm = C[None]
    X = sla.solve_discrete_are(A, B[:, None], Cm.T @ Cm + 1e-12 * np.eye(N), np.array([[r]]))
    K = np.linalg.solve(np.array([[r]]) + B[None] @ X @ B[:, None], B[None] @ X @ A)[0]
    if wd > 0:
        Aa = np.zeros((N + 1, N + 1)); Aa[:N, :N] = A; Aa[:N, N] = B; Aa[N, N] = 1.0
        Ba = np.append(B, 0.0); Ca = np.append(C, 0.0); Ka = np.append(K, 1.0)
        Qn = w ** 2 * np.outer(Ba, Ba) + 1e-10 * np.eye(N + 1)
        Qn[N, N] += wd ** 2
        Cm = Ca[None]
        Pk = sla.solve_discrete_are(Aa.T, Cm.T, Qn, np.array([[sz ** 2]]))
        L = (Pk @ Cm.T / (Cm @ Pk @ Cm.T + sz ** 2))[:, 0]
        return {"A": Aa, "B": Ba, "C": Ca, "K": Ka, "L": L}
    Pk = sla.solve_discrete_are(A.T, Cm.T, w ** 2 * np.outer(B, B) + 1e-10 * np.eye(N), np.array([[sz ** 2]]))
    L = (Pk @ Cm.T / (Cm @ Pk @ Cm.T + sz ** 2))[:, 0]
    return {"A": A, "B": B, "C": C, "K": K, "L": L}


def comp(d, ki=0.0):
    """Folded compensator (Ac, Bc, Cc, Dc) of lab/vlin.py for a design dict, with the parallel integrator
    zi' = zi - DT y,  u = -K xh + ki zi'."""
    A, B, C, K, L = d["A"], d["B"], d["C"], d["K"], d["L"]
    N = A.shape[0]
    ImLC = np.eye(N) - np.outer(L, C)
    AK = A - np.outer(B, K)
    Ac = np.zeros((N + 1, N + 1)); Bc = np.zeros((N + 1, 2)); Cc = np.zeros(N + 1); Dc = np.zeros(2)
    Ac[:N, :N] = AK @ ImLC
    Ac[:N, N] = B * ki
    Ac[N, N] = 1.0
    Bc[:N, 0] = AK @ L - B * ki * DT
    Bc[N, 0] = -DT
    Cc[:N] = -K @ ImLC
    Cc[N] = ki
    Dc[0] = -K @ L - ki * DT
    return Ac, Bc, Cc, Dc


def load(path):
    m = np.load(path, allow_pickle=False)
    out = {}
    for d in (0, 1, 2):
        if f"A{d}" in m.files:
            out[d] = {k: np.asarray(m[f"{k}{d}"], float) for k in "ABCKL"}
    return out


def main():
    import vlin
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--d0", default=""); ap.add_argument("--d1", default=""); ap.add_argument("--d2", default="")
    ap.add_argument("--sz", type=float, default=1500.0)
    ap.add_argument("--model", default="models/v3_r64.npz")
    ap.add_argument("--truth", type=int, default=1)
    a = ap.parse_args()
    out = {}
    npar = 0
    for d, spec in ((0, a.d0), (1, a.d1), (2, a.d2)):
        if not spec:
            continue
        f, r, w = spec.rsplit(":", 2)
        p = vlin.Plant(f, truth=bool(a.truth), model=a.model)
        des = design(p, d, float(r), float(w), a.sz)
        ev = np.abs(np.linalg.eigvals(comp(des)[0][:-1, :-1]))
        for k, v in des.items():
            out[f"{k}{d}"] = v
            npar += v.size
        out[f"src{d}"] = np.array(f"{f} r {r} w {w} sz {a.sz} truth {a.truth}")
        print(f"delay {d}: N {des['A'].shape[0]}  |K L| {abs(des['K'] @ des['L']):.4g} V/(A m)  compensator pole max |z| {ev.max():.4f}  ({f})")
    np.savez(a.out, **out)
    print(f"wrote {a.out}: {npar} parameters")


if __name__ == "__main__":
    main()
