"""Flux-map estimator: one linear (Wiener/ridge) map from the 513 magnetic signals to psi on grid nodes.

psi at a node outside the plasma current is a linear functional of the external magnetics for any plasma, so a
single map serves every case; the scored quantities then follow from the estimated node values exactly as the
evaluator computes them (fluxgeo.py). Training data: static equilibria of randomized plants (gen_static.py).

python lab/fluxmap.py fit  --data runs/st1 --seeds 9101-9160 --out models/fm1.npz
python lab/fluxmap.py eval --data runs/st1 --seeds 9001-9020 --model models/fm1.npz [--dead 0.05] [--offset 0.05]
"""
import argparse
import glob
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fluxgeo as G  # noqa: E402

N_PROBE, N_SIG = 500, 513
N_FLOOP = 102
CASES = ["mastu_diverted_hold", "mastu_high_ip_hold", "mastu_p4_shape_hold", "mastu_ip_ramp",
         "mastu_vertical_shift", "mastu_pressure_drop", "mastu_sequence"]
EXTRA = ("zip", "rip", "psi_a", "r_axis", "z_axis")      # direct outputs appended after the 4225 nodes


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load(data, seeds, cases=None, max_rms=0.20, tags=None, verbose=True):
    """Stack the static samples of the given seeds. Returns a dict of arrays plus per-plant tables."""
    t0 = time.time()
    cases = cases or CASES
    cols = {k: [] for k in ("X", "psi", "psi_a", "psi_b", "axis", "xp", "psi_x", "rows", "d", "zcur", "rcur", "ip",
                            "rms", "rin_e", "rout_e", "zx_e", "k", "tag", "pid")}
    plants = []
    for seed in seeds:
        for case in cases:
            f = Path(data) / f"samples_{case}_{seed}.npz"
            if not f.exists():
                continue
            S = np.load(f, allow_pickle=True)
            ok = np.isfinite(S["rms"]) & (S["limiter"] == 0) & (S["rms"] < max_rms) & np.isfinite(S["psi_b"])
            ok &= np.isfinite(S["xp"][:, :2]).all(1)
            if tags is not None:
                ok &= np.isin(S["tag"], tags)
            if not ok.any():
                continue
            n = int(ok.sum())
            X = np.concatenate([S["probes"][ok], S["I"][ok], S["ip"][ok][:, None]], axis=1)
            cols["X"].append(X)
            for k in ("psi", "psi_a", "psi_b", "axis", "xp", "psi_x", "rows", "d", "zcur", "rcur", "ip", "rms",
                      "rin_e", "rout_e", "zx_e", "k", "tag"):
                cols[k].append(S[k][ok])
            cols["pid"].append(np.full(n, len(plants)))
            plants.append({"case": case, "seed": seed, "probe_scale": S["probe_scale"],
                           "plant": str(Path(data) / f"plant_{case}_{seed}.npz")})
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["plants"] = plants
    if verbose:
        print(f"loaded {len(out['k'])} samples of {len(plants)} plants in {time.time() - t0:.0f}s", flush=True)
    return out


def targets_of(D):
    """Per-sample targets from the plant files: pts[n,32,2], xt[n,2,2], flags[n,2], gapz[n], gaps_t[n,2], zx_t[n]."""
    n = len(D["k"])
    pts = np.zeros((n, 32, 2)); xt = np.zeros((n, 2, 2)); fl = np.zeros((n, 2))
    gapz = np.zeros(n); gaps = np.zeros((n, 2)); zx = np.zeros(n)
    for i, p in enumerate(D["plants"]):
        m = D["pid"] == i
        P = np.load(p["plant"], allow_pickle=True)
        k = D["k"][m]
        tg = P["tgt"][k]
        pts[m] = tg[:, :64].reshape(-1, 32, 2); xt[m] = tg[:, 64:68].reshape(-1, 2, 2); fl[m] = tg[:, 68:70]
        gapz[m] = P["gapz"][k]; gaps[m] = P["gaps_t"][k]; zx[m] = P["zx_t"][k]
    return pts, xt, fl, gapz, gaps, zx


def outputs(D):
    """Regression targets: psi on all nodes followed by EXTRA."""
    ip = D["ip"]
    ex = np.stack([D["zcur"] * ip, D["rcur"] * ip, D["psi_a"], D["axis"][:, 0], D["axis"][:, 1]], axis=1)
    return D["psi"], ex


def noise_std(ps_ref, offset=0.05, noise=0.02, cur=40.0, ip=300.0):
    s = np.empty(N_SIG)
    s[:N_PROBE] = np.hypot(offset, noise) * ps_ref
    s[N_PROBE:N_PROBE + 12] = cur
    s[-1] = ip
    return s


def fit(D, offset=0.05, noise=0.02, cur=40.0, ip_noise=300.0):
    """Moments of the whitened signals and outputs; the map itself is solved for the live channels (solve())."""
    X = D["X"]
    psi, ex = outputs(D)
    ps_ref = np.mean([p["probe_scale"] for p in D["plants"]], axis=0)
    sn = noise_std(ps_ref, offset, noise, cur, ip_noise)
    mu_x = X.mean(0)
    Xw = (X - mu_x) / sn
    n = len(X)
    Gxx = Xw.T @ Xw / n
    mu_p = psi.mean(0, dtype=np.float64); mu_e = ex.mean(0)
    Cp = (Xw.T @ (psi - mu_p.astype(np.float32))) / n
    Ce = Xw.T @ (ex - mu_e) / n
    return {"mu_x": mu_x, "sn": sn, "Gxx": Gxx, "Cxy": np.hstack([Cp, Ce]).astype(np.float64),
            "mu_y": np.concatenate([mu_p, mu_e]), "ps_ref": ps_ref, "n": n}


def solve(M, keep=None, lam=1.0, cols=None):
    """W [n_keep, n_out] for whitened live signals: y = mu_y + ((x - mu_x) / sn)[keep] @ W."""
    keep = np.ones(N_SIG, bool) if keep is None else keep
    Gk = M["Gxx"][np.ix_(keep, keep)] + lam * np.eye(int(keep.sum()))
    C = M["Cxy"][keep] if cols is None else M["Cxy"][np.ix_(keep, cols)]
    return np.linalg.solve(Gk, C)


def noisy(D, M, rng, offset=0.05, noise=0.02, drift=0.05, cur_rel=0.004, dead=0.0):
    """Signals as the env would present them (per-plant offsets/drift/dead channels, per-sample noise)."""
    X = D["X"].copy()
    keep = np.ones((len(D["plants"]), N_SIG), bool)
    for i, p in enumerate(D["plants"]):
        m = D["pid"] == i
        nm = int(m.sum())
        ps = p["probe_scale"]
        off = rng.normal(0, 1, N_PROBE) * offset * ps
        dr = np.zeros(N_PROBE); dr[:N_FLOOP] = rng.uniform(-1, 1, N_FLOOP) * drift * ps[:N_FLOOP]
        t = D["k"][m] * 5e-4
        X[m, :N_PROBE] += off + dr[None, :] * t[:, None] + rng.normal(0, 1, (nm, N_PROBE)) * noise * ps
        cmax = np.abs(X[m, N_PROBE:N_PROBE + 12]).max(1)
        X[m, N_PROBE:N_PROBE + 12] += rng.normal(0, 1, (nm, 12)) * cur_rel * cmax[:, None]
        if dead > 0:
            dd = rng.random(N_PROBE) < dead
            keep[i, :N_PROBE] = ~dd
            X[np.ix_(m, np.flatnonzero(dd))] = 0.0
    return X, keep


def estimate(D, M, X, keep, lam=1.0):
    """Estimated outputs [n, 4225 + len(EXTRA)] (per plant, with its own live-channel solve)."""
    n = len(X)
    Y = np.zeros((n, M["Cxy"].shape[1]), np.float32)
    Wall = None
    for i in range(len(D["plants"])):
        m = D["pid"] == i
        kp = keep[i]
        if kp.all():
            if Wall is None:
                Wall = solve(M, None, lam)
            W = Wall
        else:
            W = solve(M, kp, lam)
        xw = ((X[m] - M["mu_x"]) / M["sn"])[:, kp]
        Y[m] = M["mu_y"] + xw @ W
    return Y


def derived(D, psi, psi_a, r_axis, T):
    """Scored quantities from node values: dict of Rin, Rout, Zx, Rx, psi_b, d[n,32] and the X-point status."""
    pts, xt, fl, gapz, gaps_t, zx_t = T
    n = len(psi)
    p3 = psi.reshape(n, G.NR, G.NZ).astype(float)
    xr = np.full((n, 2, 3), np.nan)
    key = np.round(np.concatenate([xt.reshape(n, 4), fl], axis=1), 4)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    for u in np.unique(inv):
        m = inv == u
        j = np.flatnonzero(m)[0]
        for i in range(2):
            if fl[j, i] > 0.5:
                r, z, px, _ = G.xpoint_window(p3[m], xt[j, i])
                xr[m, i, 0], xr[m, i, 1], xr[m, i, 2] = r, z, px
    gap = np.abs(xr[:, :, 2] - psi_a[:, None]); gap[~np.isfinite(gap)] = np.inf
    pb = xr[np.arange(n), np.argmin(gap, 1), 2]
    rin = np.full(n, np.nan); rout = np.full(n, np.nan)
    jrow = np.argmin(np.abs(G.ZG[None, :] - gapz[:, None]), axis=1)
    for j in np.unique(jrow):
        m = jrow == j
        rin[m], rout[m] = G.row_gaps(p3[m][:, :, j], psi_a[m], pb[m], r_axis[m])
    d = np.full((n, 32), np.nan)
    key = np.round(pts.reshape(n, 64), 5)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    for u in np.unique(inv):
        m = inv == u
        j = np.flatnonzero(m)[0]
        d[m] = G.point_distances(psi[m].astype(float), pts[j], psi_a[m], pb[m])
    return {"rin": rin, "rout": rout, "rx": xr[:, 0, 0], "zx": xr[:, 0, 1], "psi_b": pb, "d": d,
            "psi_xl": xr[:, 0, 2], "psi_xu": xr[:, 1, 2]}


def report(D, T, est, tru, label=""):
    """Estimation error statistics in mm (all samples / near-target samples; per-plant bias spread)."""
    near = (D["rms"] < 0.02)
    pid = D["pid"]

    def stats(e, name):
        e = np.asarray(e, float)
        ok = np.isfinite(e)
        out = []
        for msk, tag in ((ok, "all"), (ok & near, "near")):
            if not msk.any():
                continue
            ee = e[msk]
            bias = np.array([ee[pid[msk] == i].mean() for i in np.unique(pid[msk])])
            out.append(f"{tag}: rms {1e3 * np.sqrt(np.mean(ee ** 2)):5.2f} med|e| {1e3 * np.median(np.abs(ee)):5.2f} "
                       f"p90 {1e3 * np.percentile(np.abs(ee), 90):5.2f} plant-bias rms {1e3 * np.sqrt(np.mean(bias ** 2)):5.2f}")
        print(f"  {name:8s} miss {100 * np.mean(~ok):4.1f}% | " + " | ".join(out))

    print(f"== {label}  n={len(pid)} near={int(near.sum())}")
    stats(est["rin"] - tru["rin"], "Rin")
    stats(est["rout"] - tru["rout"], "Rout")
    stats(est["zx"] - tru["zx"], "Zx")
    stats(est["rx"] - tru["rx"], "Rx")
    de = est["d"] - tru["d"]
    stats(np.sqrt(np.nanmean(de ** 2, 1)), "d(rms32)")
    stats(np.sqrt(np.nanmean(est["d"] ** 2, 1)) - np.sqrt(np.nanmean(tru["d"] ** 2, 1)), "RMS")
    return de


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--data", default="runs/st1")
    ap.add_argument("--seeds", default="9101-9160")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--offset", type=float, default=0.05)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--dead", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "fit":
        D = load(a.data, parse_seeds(a.seeds))
        t0 = time.time()
        M = fit(D, a.offset, a.noise)
        print(f"fit on {M['n']} samples in {time.time() - t0:.0f}s")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, **M)
    else:
        M = dict(np.load(a.model))
        D = load(a.data, parse_seeds(a.seeds))
        T = targets_of(D)
        tru = derived(D, D["psi"], D["psi_a"], D["axis"][:, 0], T)
        rng = np.random.default_rng(1)
        X, keep = noisy(D, M, rng, a.offset, a.noise, dead=a.dead)
        Y = estimate(D, M, X, keep, a.lam)
        est = derived(D, Y[:, :4225], Y[:, 4225 + 2], Y[:, 4225 + 3], T)
        report(D, T, est, tru, f"offset {a.offset} noise {a.noise} dead {a.dead}")
        X0, keep0 = noisy(D, M, rng, 0.0, 0.0, drift=0.0, cur_rel=0.0)
        Y0 = estimate(D, M, X0, keep0, a.lam)
        est0 = derived(D, Y0[:, :4225], Y0[:, 4225 + 2], Y0[:, 4225 + 3], T)
        report(D, T, est0, tru, "clean signals")
        ip = D["ip"]
        print("  zcur err mm: noisy rms %.2f clean rms %.2f" % (
            1e3 * np.sqrt(np.mean((Y[:, 4225] / ip - D["zcur"]) ** 2)), 1e3 * np.sqrt(np.mean((Y0[:, 4225] / ip - D["zcur"]) ** 2))))


if __name__ == "__main__":
    main()
