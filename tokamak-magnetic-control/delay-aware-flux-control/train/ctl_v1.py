"""Development controller v1: the shape_vc control law with switchable handover/saturation fixes.

Used through roll.py:  --ctl 'mod:/workspace/research/lab/ctl_v1.py:Ctl:{"leff":1,"sat":1,"ip_rate":2e6}'
New switches (all default to the reference behaviour):
  leff     1: plasma/vessel-shielded effective inductance (models/leff_h3.npz) in the voltage law
  sat      1: saturation-consistent voltage allocation (saturated coils held at the limit, the others re-solved)
  ip_rate  >0: rate limit [A/s] of the internal Ip reference, which starts at the measured Ip
  ip_ff    feed-forward gain of the Ip reference rate into the solenoid (through g_ps = dIp/dIsol)
  pf_ff    scale the shaping-coil references with the Ip reference (similarity feed-forward)
"""
import json
from pathlib import Path
import sys

import numpy as np

DT = 5e-4
N_PROBE, N_COIL = 500, 12
N_RT = N_PROBE + N_COIL + 1
NA = 64
CENTER = np.array([0.95, 0.0])
N_CTRL = 11
BASE = Path("/workspace/baseline/shape_vc/package")
MODELS = Path("/workspace/research/models")

DEFAULTS = {"leff": 0, "sat": 0, "ip_rate": 0.0, "ip_ff": 0.0, "g_ps": -10.0, "pf_ff": 0.0, "leff_file": "leff_h3.npz",
            "est_file": None, "model_file": None}


def polar(points):
    d = np.asarray(points, float) - CENTER
    return np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])


def load_estimator_class():
    import importlib.util
    sp = importlib.util.spec_from_file_location("basepol", str(BASE / "policy.py"))
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    return mod.Estimator


class Ctl:
    def __init__(self, env=None, **params):
        p = json.loads((BASE / "params.json").read_text())
        p.update(DEFAULTS)
        p.update(params)
        self.p = p
        m = np.load(p["model_file"] or BASE / "model.npz")
        self.R, self.L, self.lim, self.vmax = m["R"], m["L"], m["lim"], m["vmax"]
        self.refs = [{"pts": m[f"pts{i}"], "ip": float(m["ip"][i]), "J": m[f"J{i}"], "zcur": float(m["zcur"][i])}
                     for i in range(int(m["n_refs"]))]
        self.est = load_estimator_class()(p["est_file"] or BASE / "estimator.npz")
        self.iscale = np.max(np.abs(self.lim), axis=1)
        span = self.lim[:N_CTRL, 1] - self.lim[:N_CTRL, 0]
        self.lo = self.lim[:N_CTRL, 0] + p["margin"] * span
        self.hi = self.lim[:N_CTRL, 1] - p["margin"] * span
        self.Lc = self.L[:N_CTRL, :N_CTRL].copy()
        if p["leff"]:
            self.Lc = np.load(MODELS / p["leff_file"])["Leff"].copy()
        self.Yc = np.linalg.inv(self.Lc)
        self.Rc = self.R[:N_CTRL].copy()
        self.ncol = min(N_COIL, self.refs[0]["J"].shape[1]) - 1
        self.lam_eye = p["lam"] * np.eye(self.ncol)
        self.S = self.iscale[1:1 + self.ncol]
        self.w_pts = np.full(32, 1.0 / 32)
        self.w_pts[[0, 16]] *= p["w_mid"]
        self.out = np.empty(N_COIL)
        self.c = self
        self.dbg = {}

    def reset(self, env_or_low=None, info_or_high=None):
        if hasattr(env_or_low, "vmax"):
            self.low, self.high = -np.asarray(env_or_low.vmax, float), np.asarray(env_or_low.vmax, float)
        else:
            self.low, self.high = np.asarray(env_or_low, float), np.asarray(info_or_high, float)
        self.est.reset()
        self.k = 0
        self.I_ref = None
        self.ip_int = 0.0
        self.z_prev = None
        self.z_int = 0.0
        self.ref = None
        self.tkey = None
        self.z_t = None
        self.ipr = None

    def _targets(self, obs, t):
        pts = t[:64].reshape(32, 2)
        xp = t[64:68].reshape(2, 2)
        flags = t[68:70]
        if self.ref is None:
            ip_t = float(t[70])
            def dist(r):
                return float(np.sqrt(((pts - r["pts"]) ** 2).sum(1).mean())) + 0.5 * abs(ip_t - r["ip"]) / r["ip"]
            self.ref = min(self.refs, key=dist)
        est = self.est
        if est.keep is None:
            keep = np.ones(N_RT, bool)
            keep[:N_PROBE] = obs[:N_PROBE] != 0.0
            est.keep = keep
        gi = est.group(obs)
        g = est.groups[gi]
        if est.W[gi] is None:
            est.W[gi] = g["W_all"] if est.keep.all() else est._solve(g, est.keep)
        W = est.W[gi]
        th, r_t = polar(pts)
        x = (th + np.pi) / (2 * np.pi) * NA
        f = np.floor(x)
        i0 = f.astype(int) % NA
        i1 = (i0 + 1) % NA
        w = x - f
        mu_y = g["mu_y"]
        self.Wb = np.hstack([(1 - w) * W[:, i0] + w * W[:, i1], W[:, NA:NA + 4], W[:, -1:]])
        self.mub = np.concatenate([(1 - w) * mu_y[i0] + w * mu_y[i1], mu_y[NA:NA + 4], mu_y[-1:]])
        self.mu_x = g["mu_x"][est.keep]
        self.isx = 1.0 / est.sx[est.keep]
        self.keep_idx = np.flatnonzero(est.keep)
        J = self.ref["J"]
        Jk = (1 - w)[:, None] * J[i0] + w[:, None] * J[i1]
        self.r_t = r_t
        xs = xp[flags > 0.5]
        order = np.argsort(xs[:, 1]) if len(xs) else []
        self.nx = min(len(xs), 2)
        self.xt = np.zeros(4)
        if self.nx >= 1:
            self.xt[:2] = xs[order[0]]
        if self.nx == 2:
            self.xt[2:] = xs[order[-1]]
        self.A_all = np.vstack([Jk, J[NA:NA + 4]])[:, 1:1 + self.ncol] * self.S
        self.dz_dI6 = float(J[NA + 6, N_CTRL]) if self.ncol == N_CTRL else 0.0
        self.K = {}
        if self.z_t is None:
            self.z_t = self.ref["zcur"] + float(np.median(pts[:, 1]) - np.median(self.ref["pts"][:, 1]))

    def _operator(self, okl, oku):
        key = (okl, oku)
        K = self.K.get(key)
        if K is None:
            p = self.p
            wv = np.concatenate([self.w_pts, np.full(2, p["w_x"] / 32 if okl else 0.0),
                                 np.full(2, p["w_x"] / 32 if oku else 0.0)])
            A = self.A_all
            H = A.T @ (wv[:, None] * A) + self.lam_eye
            K = np.linalg.solve(H, A.T * wv) * self.S[:, None]
            self.K[key] = K
        return K

    def _alloc(self, d, I):
        """Voltages for the desired current rates d; saturated coils sit at their limit and the others are
        re-solved for their own rates. Returns (V, achieved rates, saturated mask)."""
        RI = self.Rc * I
        lo, hi = self.low[:N_CTRL], self.high[:N_CTRL]
        V = RI + self.Lc @ d
        sat = np.zeros(N_CTRL, bool)
        if not self.p["sat"]:
            return V, d, sat
        over = (V < lo) | (V > hi)
        if not over.any():
            return V, d, sat
        Y = self.Yc
        Vs = np.zeros(N_CTRL)
        for _ in range(4):
            sat |= over
            Vs[over] = np.clip(V[over], lo[over], hi[over])
            F = ~sat
            if not F.any():
                break
            rhs = d[F] - Y[np.ix_(F, sat)] @ (Vs[sat] - RI[sat])
            V = Vs.copy()
            V[F] = RI[F] + np.linalg.solve(Y[np.ix_(F, F)], rhs)
            over = F & ((V < lo) | (V > hi))
            if not over.any():
                break
        V = np.clip(np.where(sat, Vs, V), lo, hi)
        return V, Y @ (V - RI), sat

    def act(self, obs, env=None):
        p = self.p
        obs = np.asarray(obs, float)
        t = obs[N_RT: N_RT + 71]
        if self.tkey is None or not np.array_equal(t, self.tkey):
            self._targets(obs, t)
            self.tkey = t.copy()
        xs = (obs[self.keep_idx] - self.mu_x) * self.isx
        y = self.mub + xs @ self.Wb
        e = np.clip(self.r_t - y[:32], -p["e_clip"], p["e_clip"])
        b = np.empty(36)
        b[:32] = e
        okl = oku = False
        if self.nx >= 1:
            ex = self.xt[:2] - y[32:34]
            okl = abs(ex[0]) < p["x_gate"] and abs(ex[1]) < p["x_gate"]
            b[32:34] = ex if okl else 0.0
        else:
            b[32:34] = 0.0
        if self.nx == 2:
            ex = self.xt[2:] - y[34:36]
            oku = abs(ex[0]) < p["x_gate"] and abs(ex[1]) < p["x_gate"]
            b[34:36] = ex if oku else 0.0
        else:
            b[34:36] = 0.0
        x = self._operator(okl, oku) @ b
        z = float(y[36])
        I = obs[N_PROBE:N_PROBE + N_CTRL]
        ip = float(obs[N_PROBE + N_COIL])
        ip_t = float(t[70])
        if self.I_ref is None:
            self.I_ref = I.copy()
            self.ipr = ip if p["ip_rate"] > 0 else ip_t
        ramp = min(1.0, (self.k + 1) / max(1, p["ramp"]))
        g = p["k_shape"] * ramp
        dIdt = np.empty(N_CTRL)
        dIdt[1:] = g * x[:N_CTRL - 1]
        if self.ncol == N_CTRL:
            self.z_t += p.get("k_zt", 0.0) * ramp * self.dz_dI6 * x[N_CTRL - 1] * DT
        # Ip loop on a rate-limited internal reference
        if p["ip_rate"] > 0:
            r = p["ip_rate"] * DT
            dref = min(max(ip_t - self.ipr, -r), r)
        else:
            dref = ip_t - self.ipr
        self.ipr += dref
        ip_err = self.ipr - ip
        self.ip_int += ip_err * DT
        dIdt[0] = p["k_ip"] * ip_err + p["ki_ip"] * self.ip_int
        if p["ip_rate"] > 0:
            dIdt[0] += p["ip_ff"] * (dref / DT) / p["g_ps"]
            if p["pf_ff"]:
                dIdt[1:] += p["pf_ff"] * self.I_ref[1:] * (dref / DT) / max(self.ipr, 1.0)
        I_new = np.clip(self.I_ref + dIdt * DT, self.lo, self.hi)
        I_new = np.clip(I_new, I - p["dmax"], I + p["dmax"])
        dIdt_eff = (I_new - self.I_ref) / DT
        d = dIdt_eff + (I_new - I) / p["tau_c"]
        V, d_ach, sat = self._alloc(d, I)
        if sat.any():
            # anti-windup: a saturated coil's reference advances only as far as the achieved rate supports
            adv = np.clip(d_ach - (I_new - I) / p["tau_c"], np.minimum(dIdt_eff, 0.0), np.maximum(dIdt_eff, 0.0))
            I_new = np.where(sat, self.I_ref + adv * DT, I_new)
        self.I_ref = I_new
        out = self.out
        out[:N_CTRL] = V
        zipv = 0.0 if self.z_prev is None else (z - self.z_prev) / DT * ip
        self.z_prev = z
        zip_err = (self.z_t - z) * ip
        self.z_int += zip_err * DT
        out[N_CTRL] = p["kz_p"] * zip_err + p["kz_d"] * zipv + p["kz_i"] * self.z_int
        self.k += 1
        self.dbg = {"y": y, "I_ref": I_new, "ipr": self.ipr, "z_t": self.z_t, "sat": sat.astype(float)}
        res = np.where(np.isfinite(out), out, 0.0)
        return np.clip(res, self.low, self.high)
