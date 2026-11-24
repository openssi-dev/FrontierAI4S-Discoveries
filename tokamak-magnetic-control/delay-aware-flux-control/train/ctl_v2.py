"""Controller v2: flux-map shape controller (NumPy only; this file is the deployed policy core).

Signals (513) --low-rank ridge map--> latent s --per-target linear map--> psi at the 32 target points, at two 5 x 5
node blocks around the X-points, on the grid row of the gaps, plus Zcur*Ip and psi_axis.  From these the scored
geometry is computed the way the evaluator does it (X-points by the 3 x 3 stencil at the node of smallest
|grad psi|^2, psi_b of the primary X-point, Rin/Rout by linear interpolation of psi_N = 1 on the gap row, distances
of the target points to psi_N = 0.995).  An integral weighted least-squares law on [32 distances, Rin, Rout,
X-points] moves the coil-current references through the (target-blended, Ip-scaled) static Jacobian; the current
references are tracked by the R/L voltage law; Ip by a PI on the solenoid; Zcur by a PID on P6.

Used through roll.py / linroll.py:  --ctl 'mod:/workspace/research/lab/ctl_v2.py:Ctl:{"model":"models/v2_r48.npz"}'
"""
import json
from pathlib import Path

import numpy as np

DT = 5e-4
N_PROBE, N_COIL = 500, 12
N_RT = N_PROBE + N_COIL + 1
N_CTRL = 11
NR = NZ = 65
R0, R1, Z0, Z1 = 0.1, 2.0, -2.2, 2.2
DR = (R1 - R0) / (NR - 1)
DZ = (Z1 - Z0) / (NZ - 1)
HR, HZ = 0.5 / DR, 0.5 / DZ
IRR, IZZ, IRZ = 1.0 / DR ** 2, 1.0 / DZ ** 2, 0.5 / (DR * DZ)
LVL = 0.995
O5 = np.array([a * NZ + c for a in range(-2, 3) for c in range(-2, 3)])
INNER9 = [(a, c) for a in (1, 2, 3) for c in (1, 2, 3)]
N_IN, N_OUT = 9, 11
O_L, O_U, O_IN = 32, 57, 82
O_OUT = O_IN + N_IN
O_Z = O_OUT + N_OUT
O_A = O_Z + 1
NL = O_A + 1
N_E = 38
HERE = Path(__file__).resolve().parent

DEFAULTS = {
    "model": "model.npz", "f32": 1, "est_lam": 1.0,
    "k_shape": 300.0, "lam": 0.003, "w_gap": 20.0, "w_xr": 4.0, "w_zx": 32.0, "w_xu": 4.0,
    "e_clip": 0.05, "x_gate": 0.1, "ramp": 60, "k_zt": 150.0, "n_grad": 16, "n_reb": 4,
    "k_ip": -8.0, "ki_ip": -50.0, "ip_rate": 1.5e6, "ip_ff": 0.0, "g_ps": -10.0,
    "dec_sol": 1.0, "pf_m": 0.8, "ip_tau": 0.004, "ip_gain": 1.0,
    "kz_p": 0.003, "kz_d": -7.5e-6, "kz_i": 0.05,
    "tau_c": 0.015, "margin": 0.06, "dmax": 400.0, "grp_pow": 1.0,
}


def crit5(b):
    """Critical point of a 5 x 5 node block (flat, index a * 5 + c): (move, dR, dZ, psi, det)."""
    best = 1e300
    kb = 4
    k = 0
    for a, c in INNER9:
        gr = (b[a * 5 + 5 + c] - b[a * 5 - 5 + c]) * HR
        gz = (b[a * 5 + c + 1] - b[a * 5 + c - 1]) * HZ
        g2 = gr * gr + gz * gz
        if g2 < best:
            best = g2
            kb = k
        k += 1
    if kb != 4:
        return (kb // 3 - 1, kb % 3 - 1), 0.0, 0.0, 0.0, 0.0
    fR = (b[17] - b[7]) * HR
    fZ = (b[13] - b[11]) * HZ
    fRR = (b[17] - 2.0 * b[12] + b[7]) * IRR
    fZZ = (b[13] - 2.0 * b[12] + b[11]) * IZZ
    fRZ = (b[18] + b[6] - b[8] - b[16]) * IRZ
    det = fRR * fZZ - 0.25 * fRZ * fRZ
    if det == 0.0:
        return None, 0.0, 0.0, b[12], 0.0
    dR = -(fR * fZZ - 0.5 * fRZ * fZ) / det
    dZ = -(fZ * fRR - 0.5 * fRZ * fR) / det
    return None, dR, dZ, b[12] + 0.5 * (fR * dR + fZ * dZ), det


class Ctl:
    def __init__(self, env=None, **params):
        p = dict(DEFAULTS)
        p.update(params)
        self.p = p
        path = Path(p["model"])
        if not path.is_absolute():
            path = (HERE / path) if (HERE / path).exists() else (HERE.parent / path)
        m = np.load(path)
        self.ft = np.float32 if p["f32"] else np.float64
        self.F = np.asarray(m["F"], float)
        self.V = np.ascontiguousarray(m["V"], dtype=self.ft)
        self.mu_x, self.sn = np.asarray(m["mu_x"], float), np.asarray(m["sn"], float)
        self.mu_y = np.asarray(m["mu_y"], self.ft)
        self.r = self.F.shape[1]
        self.G_J, self.G_pts, self.ip_ref = m["G_J"], m["G_pts"], float(m["ip_ref"])
        self.TW = m["TW"]
        self.R, self.L, self.lim, self.vmax = m["R"], m["L"], m["lim"], m["vmax"]
        # blend coordinates of a target in the span of the group targets (affine least squares)
        D = self.G_pts[1:] - self.G_pts[0]
        self.Dpinv = np.linalg.pinv(D)
        iscale = np.max(np.abs(self.lim), axis=1)
        self.S = iscale[1:1 + N_CTRL]
        span = self.lim[:N_CTRL, 1] - self.lim[:N_CTRL, 0]
        self.lo = self.lim[:N_CTRL, 0] + p["margin"] * span
        self.hi = self.lim[:N_CTRL, 1] - p["margin"] * span
        self.lo0, self.hi0 = float(self.lo[0]), float(self.hi[0])
        self.Lc12 = np.zeros((N_COIL, N_CTRL)); self.Lc12[:N_CTRL] = self.L[:N_CTRL, :N_CTRL]
        self.Rc12 = np.zeros(N_COIL); self.Rc12[:N_CTRL] = self.R[:N_CTRL]
        self.lam_eye = p["lam"] * np.eye(N_CTRL)
        self.Vn = np.zeros((NL, self.r), self.ft)
        self.mun = np.zeros(NL, self.ft)
        self.Vn[O_Z] = self.V[NR * NZ + 0]; self.mun[O_Z] = self.mu_y[NR * NZ + 0]
        self.Vn[O_A] = self.V[NR * NZ + 2]; self.mun[O_A] = self.mu_y[NR * NZ + 2]
        self.Vg = np.zeros((64, self.r), self.ft)
        self.mug = np.zeros(64, self.ft)
        self.lin = np.zeros(NL, self.ft)
        self.lin32 = self.lin[:32]
        self.s = np.zeros(self.r, self.ft)
        self.bf = np.zeros(N_E)
        self.bf32 = self.bf[:32]
        self.debug = env is not None or bool(p.get("debug"))
        self.c = self
        self.dbg = {}

    # ------------------------------------------------------------------ episode state
    def reset(self, env_or_low=None, info_or_high=None):
        if hasattr(env_or_low, "vmax"):
            self.low, self.high = -np.asarray(env_or_low.vmax, float), np.asarray(env_or_low.vmax, float)
        else:
            self.low, self.high = np.asarray(env_or_low, float), np.asarray(info_or_high, float)
        self.k = 0
        self.P = None
        self.I_ref = None
        self.ip_int = 0.0
        self.z_prev = None
        self.z_int = 0.0
        self.z_off = 0.0
        self.ipr = None
        self.ip_f = None
        self.tkey = None
        self.t70 = None
        self.dirty = False
        self.k_reb = None
        self.cen = [None, None]
        self.psi_b = None
        self.inv_g = None
        self.k_grad = -10 ** 9
        self.Kp = {}

    def _estimator(self, x):
        """Latent operator for the live channel set (dead magnetic channels read exactly 0)."""
        keep = np.ones(N_RT, bool)
        keep[:N_PROBE] = x[:N_PROBE] != 0.0
        Fk = self.F[keep]
        Pk = np.linalg.solve(Fk.T @ Fk + self.p["est_lam"] * np.eye(self.r), Fk.T)
        P = np.zeros((self.r, N_RT))
        P[:, keep] = Pk / self.sn[keep]
        self.c0 = (P @ self.mu_x).astype(self.ft)
        self.P = np.ascontiguousarray(P, dtype=self.ft)

    # ------------------------------------------------------------------ target-dependent maps
    def _scalars(self, tl):
        """Cheap per-change part: scalar targets from the observed descriptor (exact affine map)."""
        t = np.array(tl[:68])
        g = t.dot(self.TW[:68]) + self.TW[68]
        self.rin_t, self.rout_t, self.gapz, self.zc_t = g.tolist()
        self.have = (tl[68] > 0.5, tl[69] > 0.5)
        self.xt = tl[64:68]
        self.t68 = t

    def _rebuild(self):
        t = self.t68
        V, mu = self.V, self.mu_y
        pts = t[:64].reshape(32, 2)
        u = (pts[:, 0] - R0) / DR; v = (pts[:, 1] - Z0) / DZ
        i = np.clip(np.floor(u).astype(int), 0, NR - 2); j = np.clip(np.floor(v).astype(int), 0, NZ - 2)
        a = u - i; b = v - j
        idx = np.stack([i * NZ + j, (i + 1) * NZ + j, i * NZ + j + 1, (i + 1) * NZ + j + 1], axis=1)
        w = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1)
        wr = np.stack([-(1 - b), (1 - b), -b, b], axis=1) / DR
        wz = np.stack([-(1 - a), -a, (1 - a), a], axis=1) / DZ
        Vp = V[idx]; mp = mu[idx]
        self.Vn[0:32] = np.einsum("kj,kjr->kr", w, Vp); self.mun[0:32] = (mp * w).sum(1)
        self.Vg[0:32] = np.einsum("kj,kjr->kr", wr, Vp); self.mug[0:32] = (mp * wr).sum(1)
        self.Vg[32:64] = np.einsum("kj,kjr->kr", wz, Vp); self.mug[32:64] = (mp * wz).sum(1)
        tc = [None, None]
        for q in range(2):
            if self.have[q]:
                tc[q] = (int(round((self.xt[2 * q] - R0) / DR)), int(round((self.xt[2 * q + 1] - Z0) / DZ)))
                c = self.cen[q]
                if c is None or abs(c[0] - tc[q][0]) > 3 or abs(c[1] - tc[q][1]) > 2:
                    self._set_block(q, tc[q])
            else:
                self.cen[q] = None
        self.tgt_cen = tc
        jrow = int(np.argmin(np.abs(Z0 + DZ * np.arange(NZ) - self.gapz)))
        ic = int(round((self.rin_t - R0) / DR))
        self.in_i0 = max(0, ic - N_IN // 2)
        ic = int(round((self.rout_t - R0) / DR))
        self.out_i0 = min(NR - N_OUT, ic - N_OUT // 2)
        nd = (self.in_i0 + np.arange(N_IN)) * NZ + jrow
        self.Vn[O_IN:O_OUT] = V[nd]; self.mun[O_IN:O_OUT] = mu[nd]
        nd = (self.out_i0 + np.arange(N_OUT)) * NZ + jrow
        self.Vn[O_OUT:O_Z] = V[nd]; self.mun[O_OUT:O_Z] = mu[nd]
        # Jacobian: blend of the group Jacobians by the target's coordinates in the span of the group targets
        wg = np.empty(len(self.G_pts))
        wg[1:] = np.clip((t[:64] - self.G_pts[0]) @ self.Dpinv, 0.0, 1.0)
        wg[0] = max(0.0, 1.0 - wg[1:].sum())
        wg /= wg.sum()
        J = np.tensordot(wg, self.G_J, axes=1)
        self.A_all = J[:N_E, 1:1 + N_CTRL] * self.S
        self.a_sol = J[:N_E, 0].copy()
        self.dz_dI6 = float(J[40, N_CTRL])
        self.wg = wg
        self.Kp = {}
        self.k_reb = self.k
        self.dirty = False
        self.k_grad = -10 ** 9

    def _set_block(self, q, c):
        self.cen[q] = c
        nd = c[0] * NZ + c[1] + O5
        o = O_L + 25 * q
        self.Vn[o:o + 25] = self.V[nd]; self.mun[o:o + 25] = self.mu_y[nd]

    def _kp(self, okl, oku):
        """Operators: rows [P6 | 10 shaping coils] x 38 error entries; solenoid decoupling vector."""
        p = self.p
        wv = np.full(N_E, 1.0 / 32)
        wv[32:34] = p["w_gap"] / 32
        wv[34] = p["w_xr"] / 32 if okl else 0.0
        wv[35] = p["w_zx"] / 32 if okl else 0.0
        wv[36] = p["w_xr"] / 32 if oku else 0.0
        wv[37] = p["w_xu"] / 32 if oku else 0.0
        A = self.A_all
        H = A.T @ (wv[:, None] * A) + self.lam_eye
        Kop = np.linalg.solve(H, A.T * wv) * self.S[:, None]
        Kp = np.empty((N_CTRL, N_E))
        Kp[0] = Kop[N_CTRL - 1]
        Kp[1:] = Kop[:N_CTRL - 1]
        ka = np.zeros(N_CTRL)
        ka[1:] = (Kop @ self.a_sol)[:N_CTRL - 1]
        r = self.Kp[(okl, oku)] = (Kp, ka)
        return r

    # ------------------------------------------------------------------ geometry
    def _crit(self, q, v):
        o = O_L + 25 * q
        b = v[o:o + 25]
        for _ in range(4):
            mv, dR, dZ, psi, det = crit5(b)
            if mv is None:
                break
            c = self.cen[q]
            c = (min(max(c[0] + mv[0], 3), NR - 4), min(max(c[1] + mv[1], 3), NZ - 4))
            t = self.tgt_cen[q]
            if abs(c[0] - t[0]) > 3 or abs(c[1] - t[1]) > 2:
                return None
            self._set_block(q, c)
            b = (self.Vn[o:o + 25].dot(self.s) + self.mun[o:o + 25]).tolist()
        else:
            return None
        if det >= 0.0 or abs(dR) >= 1.5 * DR or abs(dZ) >= 1.5 * DZ:
            return None
        c = self.cen[q]
        return R0 + DR * c[0] + dR, Z0 + DZ * c[1] + dZ, psi

    # ------------------------------------------------------------------ control step
    def act(self, obs, env=None):
        p = self.p
        if type(obs) is list:
            tl = obs[N_RT:N_RT + 71]
            cur = obs[N_PROBE:N_RT]
            x = np.array(obs[:N_RT], dtype=self.ft)
        else:
            obs = np.asarray(obs, float)
            tl = obs[N_RT:N_RT + 71].tolist()
            cur = obs[N_PROBE:N_RT].tolist()
            x = obs[:N_RT].astype(self.ft)
        if self.P is None:
            self._estimator(x)
        if tl != self.tkey:
            self.tkey = tl
            self.ip_t = tl[70]
            t70 = tl[:70]
            if t70 != self.t70:
                self.t70 = t70
                self._scalars(tl)
                self.dirty = True
        if self.dirty and (self.k_reb is None or self.k - self.k_reb >= p["n_reb"]):
            self._rebuild()
        s = self.s
        np.dot(self.P, x, out=s)
        s -= self.c0
        lin = self.lin
        np.dot(self.Vn, s, out=lin)
        lin += self.mun
        v = lin.tolist()
        ip = cur[N_COIL]
        psi_a = v[O_A]
        z = v[O_Z] / ip if ip > 1.0 else 0.0
        # ---- scored geometry from the estimated flux
        xl = self._crit(0, v) if self.cen[0] is not None else None
        xu = self._crit(1, v) if self.cen[1] is not None else None
        if xl is not None and xu is not None:
            pb = xl[2] if abs(xl[2] - psi_a) <= abs(xu[2] - psi_a) else xu[2]
        elif xl is not None:
            pb = xl[2]
        elif xu is not None:
            pb = xu[2]
        else:
            pb = self.psi_b
        b = self.bf
        okl = oku = False
        if pb is None or pb == psi_a:
            b[:] = 0.0
        else:
            self.psi_b = pb
            dpsi = pb - psi_a
            inv = 1.0 / dpsi
            ec = p["e_clip"]
            # inner gap: largest-R node of the window with psi_N > 1, interpolated with the next node
            i = O_OUT - 1
            while i >= O_IN and (v[i] - psi_a) * inv <= 1.0:
                i -= 1
            if i < O_IN:
                e_in = -ec          # boundary inside the window's inner edge: Rin far too small
            elif i == O_OUT - 1:
                e_in = ec
            else:
                a_ = (v[i] - psi_a) * inv; b_ = (v[i + 1] - psi_a) * inv
                ri = R0 + DR * (self.in_i0 + i - O_IN)
                e_in = (ri * (1.0 - b_) + (ri + DR) * (a_ - 1.0)) / (a_ - b_) - self.rin_t
                e_in = min(max(e_in, -ec), ec)
            # outer gap: first node of the window with psi_N > 1, interpolated with the previous node
            i = O_OUT
            while i < O_Z and (v[i] - psi_a) * inv <= 1.0:
                i += 1
            if i == O_OUT:
                e_out = -ec
            elif i == O_Z:
                e_out = ec
            else:
                a_ = (v[i] - psi_a) * inv; b_ = (v[i - 1] - psi_a) * inv
                ri = R0 + DR * (self.out_i0 + i - O_OUT)
                e_out = (ri * (1.0 - b_) + (ri - DR) * (a_ - 1.0)) / (a_ - b_) - self.rout_t
                e_out = min(max(e_out, -ec), ec)
            if self.k - self.k_grad >= p["n_grad"]:
                g = self.Vg.dot(s)
                g += self.mug
                g *= g
                self.inv_g = 1.0 / np.sqrt(g[:32] + g[32:]).astype(float)
                self.k_grad = self.k
            b32 = self.bf32
            np.subtract(self.lin32, psi_a + LVL * dpsi, out=b32)
            b32 *= self.inv_g
            if dpsi < 0.0:
                np.negative(b32, out=b32)
            np.maximum(b32, -ec, out=b32); np.minimum(b32, ec, out=b32)
            b[32] = -e_in
            b[33] = -e_out
            gate = p["x_gate"]
            xt = self.xt
            if xl is not None:
                e0 = xt[0] - xl[0]; e1 = xt[1] - xl[1]
                okl = abs(e0) < gate and abs(e1) < gate
            if okl:
                b[34] = e0; b[35] = e1
            else:
                b[34] = 0.0; b[35] = 0.0
            if xu is not None:
                e2 = xt[2] - xu[0]; e3 = xt[3] - xu[1]
                oku = abs(e2) < gate and abs(e3) < gate
            if oku:
                b[36] = e2; b[37] = e3
            else:
                b[36] = 0.0; b[37] = 0.0
        kk = self.Kp.get((okl, oku))
        if kk is None:
            kk = self._kp(okl, oku)
        xp = kk[0].dot(b)
        # ---- current references
        I12 = np.array(cur[:N_COIL])
        I = I12[:N_CTRL]
        i0 = cur[0]
        ip_t = self.ip_t
        if self.I_ref is None:
            self.I_ref = I.copy()
            self.ipr = ip if p["ip_rate"] > 0 else ip_t
        I_ref = self.I_ref
        ramp = min(1.0, (self.k + 1) / max(1, p["ramp"]))
        gs = p["k_shape"] * ramp
        if p["ip_gain"]:
            gs *= min(max(self.ipr / self.ip_ref, 0.5), 1.5)        # responses scale as 1 / Ip
        dIdt = gs * xp
        self.z_off += p["k_zt"] * ramp * self.dz_dI6 * float(xp[0]) * DT
        if p["ip_rate"] > 0:
            r = p["ip_rate"] * DT
            dref = min(max(ip_t - self.ipr, -r), r)
        else:
            dref = ip_t - self.ipr
        self.ipr += dref
        ip_err = self.ipr - ip
        self.ip_int += ip_err * DT
        d0 = p["k_ip"] * ip_err + p["ki_ip"] * self.ip_int
        if p["ip_rate"] > 0:
            d0 += p["ip_ff"] * (dref / DT) / p["g_ps"]
        if p["pf_m"]:
            if self.ip_f is None:
                self.ip_f = ip
            dipf = (ip - self.ip_f) * (DT / p["ip_tau"])
            self.ip_f += dipf
            dIdt += (p["pf_m"] * (dipf / DT) / max(self.ip_f, 1.0)) * I_ref
        if p["dec_sol"]:
            ir0 = float(I_ref[0])
            lo0 = max(self.lo0, i0 - p["dmax"]); hi0 = min(self.hi0, i0 + p["dmax"])
            ds = min(max(ir0 + d0 * DT, lo0), hi0) - ir0
            dIdt -= (p["dec_sol"] * ds / DT) * kk[1]
        dIdt[0] = d0
        dIdt *= DT
        I_new = I_ref + dIdt
        np.maximum(I_new, self.lo, out=I_new); np.minimum(I_new, self.hi, out=I_new)
        np.maximum(I_new, I - p["dmax"], out=I_new); np.minimum(I_new, I + p["dmax"], out=I_new)
        d = I_new - I_ref
        d /= DT
        e = I_new - I
        e /= p["tau_c"]
        d += e
        self.I_ref = I_new
        out = self.Lc12.dot(d)
        out += self.Rc12 * I12
        # ---- vertical loop on P6
        zipv = 0.0 if self.z_prev is None else (z - self.z_prev) / DT * ip
        self.z_prev = z
        zip_err = (self.zc_t + self.z_off - z) * ip
        self.z_int += zip_err * DT
        out[N_CTRL] = p["kz_p"] * zip_err + p["kz_d"] * zipv + p["kz_i"] * self.z_int
        self.k += 1
        np.maximum(out, self.low, out=out); np.minimum(out, self.high, out=out)
        sm = float(out.sum())
        if sm != sm:
            out = np.where(np.isfinite(out), out, 0.0)
        if self.debug:
            self.dbg = {"d": b[:32].copy(), "eg": np.array([b[32], b[33]]), "xl": np.array(xl or (np.nan,) * 3),
                        "xu": np.array(xu or (np.nan,) * 3), "z": z, "z_t": self.zc_t + self.z_off, "I_ref": I_new,
                        "ipr": self.ipr, "psi": np.array([psi_a, pb if pb is not None else np.nan])}
        return out
