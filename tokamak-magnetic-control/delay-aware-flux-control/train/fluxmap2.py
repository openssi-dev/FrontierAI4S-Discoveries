"""Flux-map estimator with handover calibration (stacked Wiener map).

The magnetic probes carry a per-episode constant offset (5 % of the probe scale in my sealed guess) that dominates
the estimation error of fluxmap.py.  The first observation of an episode is a static handover equilibrium on a
low-dimensional manifold (coil currents, Ip, a few profile directions: rank ~12 residual 0.1 % of the probe scale),
so the offset is largely identifiable from x_0.  Instead of an explicit two-stage calibration, the regression is
done on the stacked, noise-decorrelated features

    a  = (x_k - x_0) / sqrt(2)    probes; noise: white only (sigma_n), no offset
    c  = (x_k + x_0) / sqrt(2)    probes; noise: sqrt(2 sigma_o^2 + sigma_n^2)
    i  = coil currents and Ip at step k,   i0 = the same at step 0

with independent noise per feature, so that the factor form (compress) keeps its exact dead-channel handling
(a dead channel removes its a and c rows).  Per step the latent is  s = P_x x_k - c0  with a per-episode constant
c0 (it holds the x_0 part): the per-step cost is that of the uncalibrated map.

python lab/fluxmap2.py fit  --seeds 9101-9160 --out models/fm2_raw.npz
python lab/fluxmap2.py eval --model models/fm2_raw.npz --seeds 9001-9020 --rank 48 [--offset 0.05 --noise 0.02 ...]
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fluxmap as FM  # noqa: E402

N_PROBE, N_SIG, N_FLOOP = 500, 513, 102
N_F = 2 * N_PROBE + 26
SQ2 = np.sqrt(2.0)


def initial_signals(D):
    """[n_plants, 513] clean signals of the handover state of each plant."""
    X0 = np.zeros((len(D["plants"]), N_SIG))
    for i, p in enumerate(D["plants"]):
        P = np.load(p["plant"], allow_pickle=True)
        X0[i, :N_PROBE] = P["p0"]; X0[i, N_PROBE:N_PROBE + 12] = P["I0"]
        X0[i, -1] = float(P["x0"][-1] * P["norm"])
    return X0


def features(X, X0):
    """Stacked features [a, c, i, i0] of signals X [n, 513] with their episode's first signals X0 [n, 513]."""
    return np.hstack([(X[:, :N_PROBE] - X0[:, :N_PROBE]) / SQ2, (X[:, :N_PROBE] + X0[:, :N_PROBE]) / SQ2,
                      X[:, N_PROBE:], X0[:, N_PROBE:]])


def noise_std(ps_ref, offset=0.05, noise=0.02, drift=0.01, cur=40.0, cur0=150.0, ip=300.0):
    """Noise scale of the stacked features (drift: rms flux-loop integrator drift accumulated at a typical time)."""
    s = np.empty(N_F)
    dr = np.zeros(N_PROBE); dr[:N_FLOOP] = drift
    s[:N_PROBE] = np.sqrt(noise ** 2 + 0.5 * dr ** 2) * ps_ref
    s[N_PROBE:2 * N_PROBE] = np.sqrt(2 * offset ** 2 + noise ** 2 + 0.5 * dr ** 2) * ps_ref
    s[2 * N_PROBE:2 * N_PROBE + 12] = cur; s[2 * N_PROBE + 12] = ip
    s[2 * N_PROBE + 13:2 * N_PROBE + 25] = cur0; s[2 * N_PROBE + 25] = ip
    return s


def fit_raw(D):
    """Raw (unwhitened, centred) moments of the stacked features and the outputs."""
    X0 = initial_signals(D)
    Z = features(D["X"], X0[D["pid"]])
    psi, ex = FM.outputs(D)
    mu_x = Z.mean(0)
    Zc = Z - mu_x
    n = len(Z)
    Gxx = Zc.T @ Zc / n
    mu_p = psi.mean(0, dtype=np.float64); mu_e = ex.mean(0)
    Cp = (Zc.T @ (psi - mu_p.astype(np.float32))) / n
    Ce = Zc.T @ (ex - mu_e) / n
    ps_ref = np.mean([p["probe_scale"] for p in D["plants"]], axis=0)
    return {"mu_x": mu_x, "Gxx": Gxx, "Cxy": np.hstack([Cp, Ce]).astype(np.float64),
            "mu_y": np.concatenate([mu_p, mu_e]), "ps_ref": ps_ref, "n": n}


def whiten(R, **kw):
    """Moment set in the form fluxmap.compress expects, for a given noise model."""
    sn = noise_std(R["ps_ref"], **kw)
    return {"mu_x": R["mu_x"], "sn": sn, "Gxx": R["Gxx"] / np.outer(sn, sn), "Cxy": R["Cxy"] / sn[:, None],
            "mu_y": R["mu_y"], "ps_ref": R["ps_ref"]}


def keep_of(live):
    """Feature mask of a live-probe mask [500]."""
    k = np.ones(N_F, bool)
    k[:N_PROBE] = live; k[N_PROBE:2 * N_PROBE] = live
    return k


def noisy_pairs(D, rng, offset=0.05, noise=0.02, drift=0.05, cur_rel=0.004, dead=0.0):
    """(X, X0, live): signals as the env presents them, with the episode's first observation, per plant."""
    X = D["X"].copy()
    X0c = initial_signals(D)
    X0 = np.zeros_like(X0c)
    live = np.ones((len(D["plants"]), N_PROBE), bool)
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
        x0 = X0c[i].copy()
        x0[:N_PROBE] += off + rng.normal(0, 1, N_PROBE) * noise * ps
        x0[N_PROBE:N_PROBE + 12] += rng.normal(0, 1, 12) * cur_rel * np.abs(x0[N_PROBE:N_PROBE + 12]).max()
        if dead > 0:
            dd = rng.random(N_PROBE) < dead
            live[i] = ~dd
            X[np.ix_(m, np.flatnonzero(dd))] = 0.0
            x0[:N_PROBE][dd] = 0.0
        X0[i] = x0
    return X, X0, live


def estimate(D, C, X, X0, live, lam=1.0):
    n = len(X)
    Y = np.zeros((n, len(C["mu_y"])), np.float32)
    for i in range(len(D["plants"])):
        m = D["pid"] == i
        kp = keep_of(live[i])
        P = FM.latent_op(C, kp, lam)
        zw = ((features(X[m], np.repeat(X0[i][None], int(m.sum()), 0)) - C["mu_x"]) / C["sn"])[:, kp]
        Y[m] = C["mu_y"] + (zw @ P.T) @ C["V"].T
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--data", default="runs/st1")
    ap.add_argument("--seeds", default="9101-9160")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default="models/fm2_raw.npz")
    ap.add_argument("--rank", default="48")
    ap.add_argument("--lam", type=float, default=1.0)
    # noise model of the fit
    ap.add_argument("--f-offset", type=float, default=0.05)
    ap.add_argument("--f-noise", type=float, default=0.02)
    ap.add_argument("--f-drift", type=float, default=0.01)
    ap.add_argument("--f-cur", type=float, default=40.0)
    ap.add_argument("--f-cur0", type=float, default=150.0)
    # simulated sensor errors of the evaluation
    ap.add_argument("--offset", type=float, default=0.05)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--drift", type=float, default=0.05)
    ap.add_argument("--dead", type=float, default=0.05)
    a = ap.parse_args()
    if a.cmd == "fit":
        D = FM.load(a.data, FM.parse_seeds(a.seeds))
        t0 = time.time()
        R = fit_raw(D)
        print(f"raw moments of {R['n']} samples in {time.time() - t0:.0f}s")
        np.savez(a.out, **R)
        return
    R = dict(np.load(a.model))
    D = FM.load(a.data, FM.parse_seeds(a.seeds))
    T = FM.targets_of(D)
    tru = FM.derived(D, D["psi"], D["psi_a"], D["axis"][:, 0], T)
    rng = np.random.default_rng(1)
    X, X0, live = noisy_pairs(D, rng, a.offset, a.noise, a.drift, dead=a.dead)
    M = whiten(R, offset=a.f_offset, noise=a.f_noise, drift=a.f_drift, cur=a.f_cur, cur0=a.f_cur0)
    ip = D["ip"]
    for rank in [int(v) for v in a.rank.split(",")]:
        C = FM.compress(M, rank)
        Y = estimate(D, C, X, X0, live, a.lam)
        est = FM.derived(D, Y[:, :4225], Y[:, 4225 + 2], Y[:, 4225 + 3], T)
        FM.report(D, T, est, tru, f"stacked rank {rank} | eval offset {a.offset} noise {a.noise} drift {a.drift} dead {a.dead}"
                  f" | fit offset {a.f_offset} noise {a.f_noise} drift {a.f_drift}")
        print("  zcur err mm: rms %.2f" % (1e3 * np.sqrt(np.mean((Y[:, 4225] / ip - D["zcur"]) ** 2))))


if __name__ == "__main__":
    main()
