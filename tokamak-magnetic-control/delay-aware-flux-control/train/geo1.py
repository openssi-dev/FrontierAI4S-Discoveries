"""Lean single-sample scored geometry on a sparse set of grid nodes.

The same code runs in the deployed controller (node values from the flux-map estimate), in the linear surrogate
(node values from the plant's linearised flux) and in the Jacobian extraction, so "truth" and "estimate" share one
definition, which is the evaluator's (see fluxgeo.py):
  X-point   tracked 5 x 5 node block; the centre is kept on the node of locally minimal |grad psi|^2 (central
            differences), the 3 x 3 quadratic stencil there gives the saddle position and flux
  psi_b     flux of the primary X-point (closest to psi_axis)
  Rin/Rout  linear interpolation of psi_N = 1 on the grid row nearest the gap height
  d[32]     first-order signed distance of each target point to psi_N = 0.995 (+ outside), bilinear psi and gradient
All inputs are linear in psi at nodes: `assemble` maps node fields to the vector of linear outputs
[val 32 | dpsi/dR 32 | dpsi/dZ 32 | lower block 25 | upper block 25 | axis block 25 | inner row | outer row].
"""
import numpy as np

NR = NZ = 65
R0, R1, Z0, Z1 = 0.1, 2.0, -2.2, 2.2
DR = (R1 - R0) / (NR - 1)
DZ = (Z1 - Z0) / (NZ - 1)
HR, HZ = 0.5 / DR, 0.5 / DZ
IRR, IZZ, IRZ = 1.0 / DR ** 2, 1.0 / DZ ** 2, 0.5 / (DR * DZ)
LVL = 0.995
O5 = np.array([a * NZ + c for a in range(-2, 3) for c in range(-2, 3)])     # 5 x 5 block offsets (R first)
INNER9 = [(a, c) for a in (1, 2, 3) for c in (1, 2, 3)]


def crit5(b):
    """Critical point of a 5 x 5 node block b (flat list, index a * 5 + c).

    Returns (move, dR, dZ, psi, det): move = (da, dc) != (0, 0) when the smallest |grad psi|^2 of the inner
    3 x 3 nodes is not at the centre (the caller recentres the block); otherwise the stencil solution.
    """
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


class Geo:
    N_PT = 32

    def __init__(self, hw_in=4, hw_out=5, track_axis=False, axis0=(0.95, 0.0)):
        self.hw_in, self.hw_out = hw_in, hw_out
        self.track_axis = track_axis
        self.axis0 = axis0
        self.cen = [None, None, None]        # block centres (iR, iZ): lower X, upper X, axis
        self.tgt_cen = [None, None, None]
        self.psi_b = None
        self.key = None

    # ------------------------------------------------------------------ target set
    def set_targets(self, pts, xt, flags, gapz, keep_centres=True):
        """pts[32, 2]; xt[2, 2] lower / upper target X-point; flags[2]; gap height."""
        pts = np.asarray(pts, float)
        u = (pts[:, 0] - R0) / DR; v = (pts[:, 1] - Z0) / DZ
        i = np.clip(np.floor(u).astype(int), 0, NR - 2); j = np.clip(np.floor(v).astype(int), 0, NZ - 2)
        a = u - i; b = v - j
        self.p_idx = np.stack([i * NZ + j, (i + 1) * NZ + j, i * NZ + j + 1, (i + 1) * NZ + j + 1], axis=1)
        self.p_w = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1)
        self.p_wr = np.stack([-(1 - b), (1 - b), -b, b], axis=1) / DR
        self.p_wz = np.stack([-(1 - a), -a, (1 - a), a], axis=1) / DZ
        self.jrow = int(np.argmin(np.abs(Z0 + DZ * np.arange(NZ) - gapz)))
        self.xt = np.asarray(xt, float).reshape(2, 2)
        self.have = [bool(flags[0] > 0.5), bool(flags[1] > 0.5), self.track_axis]
        tc = [None, None, None]
        for q in range(2):
            if self.have[q]:
                tc[q] = (int(round((self.xt[q, 0] - R0) / DR)), int(round((self.xt[q, 1] - Z0) / DZ)))
        if self.track_axis:
            tc[2] = (int(round((self.axis0[0] - R0) / DR)), int(round((self.axis0[1] - Z0) / DZ)))
        for q in range(3):
            far = (self.cen[q] is None or tc[q] is None or abs(self.cen[q][0] - tc[q][0]) > 3
                   or abs(self.cen[q][1] - tc[q][1]) > 2)
            if not keep_centres or far or q == 2 and self.cen[q] is None:
                self.cen[q] = tc[q]
        self.tgt_cen = tc

    def set_rows(self, rin_t, rout_t):
        ic = int(round((rin_t - R0) / DR))
        self.in_i0 = max(0, ic - self.hw_in); self.n_in = 2 * self.hw_in + 1
        ic = int(round((rout_t - R0) / DR))
        self.out_i0 = min(NR - (2 * self.hw_out + 1), ic - self.hw_out); self.n_out = 2 * self.hw_out + 1
        self.in_nodes = (self.in_i0 + np.arange(self.n_in)) * NZ + self.jrow
        self.out_nodes = (self.out_i0 + np.arange(self.n_out)) * NZ + self.jrow
        self.o_in = 171
        self.o_out = 171 + self.n_in
        self.L = 171 + self.n_in + self.n_out

    def block_nodes(self, q):
        c = self.cen[q]
        if c is None:
            return None
        return c[0] * NZ + c[1] + O5

    def assemble(self, V):
        """Linear outputs of a node field V[4225] or V[4225, r]."""
        out = np.zeros((self.L,) + V.shape[1:])
        Vp = V[self.p_idx]
        if V.ndim == 1:
            out[0:32] = (Vp * self.p_w).sum(1); out[32:64] = (Vp * self.p_wr).sum(1); out[64:96] = (Vp * self.p_wz).sum(1)
        else:
            out[0:32] = np.einsum("kj,kjr->kr", self.p_w, Vp); out[32:64] = np.einsum("kj,kjr->kr", self.p_wr, Vp)
            out[64:96] = np.einsum("kj,kjr->kr", self.p_wz, Vp)
        for q in range(3):
            nd = self.block_nodes(q)
            if nd is not None:
                out[96 + 25 * q:121 + 25 * q] = V[nd]
        out[self.o_in:self.o_out] = V[self.in_nodes]
        out[self.o_out:] = V[self.out_nodes]
        return out

    # ------------------------------------------------------------------ evaluation
    def _crit(self, q, v, refresh, want_x):
        """Tracked critical point q from its block; returns (R, Z, psi, ok)."""
        o = 96 + 25 * q
        b = v[o:o + 25]
        for _ in range(3):
            mv, dR, dZ, psi, det = crit5(b)
            if mv is None:
                break
            c = self.cen[q]
            c = (min(max(c[0] + mv[0], 3), NR - 4), min(max(c[1] + mv[1], 3), NZ - 4))
            t = self.tgt_cen[q]
            if t is not None and (abs(c[0] - t[0]) > 3 or abs(c[1] - t[1]) > 2):
                c = t if c != t and self.cen[q] != t else self.cen[q]
                if c == self.cen[q]:
                    return 0.0, 0.0, 0.0, False
            self.cen[q] = c
            if refresh is None:
                return 0.0, 0.0, 0.0, False
            b = refresh(q, c[0] * NZ + c[1] + O5)
            v[o:o + 25] = b
        else:
            return 0.0, 0.0, 0.0, False
        if (det < 0.0) != want_x or det == 0.0 or abs(dR) >= 1.5 * DR or abs(dZ) >= 1.5 * DZ:
            return 0.0, 0.0, 0.0, False
        c = self.cen[q]
        return R0 + DR * c[0] + dR, Z0 + DZ * c[1] + dZ, psi, True

    def eval(self, lin, psi_a=None, refresh=None):
        """lin: the L linear outputs (ndarray). Returns dict with d[32], rin, rout, xl, xu, psi_a, psi_b, ok flags.

        refresh(q, nodes) -> list of the 25 node values of a recentred block (None: no recentring this call).
        """
        v = lin[96:].tolist()
        v = [0.0] * 96 + v
        ax = None
        if self.track_axis:
            ax = self._crit(2, v, refresh, False)
            if ax[3]:
                psi_a = ax[2]
        xl = self._crit(0, v, refresh, True) if self.have[0] else (0.0, 0.0, 0.0, False)
        xu = self._crit(1, v, refresh, True) if self.have[1] else (0.0, 0.0, 0.0, False)
        pb = None
        if xl[3] and xu[3]:
            pb = xl[2] if abs(xl[2] - psi_a) <= abs(xu[2] - psi_a) else xu[2]
        elif xl[3]:
            pb = xl[2]
        elif xu[3]:
            pb = xu[2]
        ok_b = pb is not None
        if not ok_b:
            pb = self.psi_b
            if pb is None:
                return {"ok": False, "xl": xl, "xu": xu, "psi_a": psi_a, "psi_b": None, "axis": ax}
        self.psi_b = pb
        dpsi = pb - psi_a
        inv = 1.0 / dpsi if dpsi != 0.0 else 1e300
        # inner gap: largest-R node with psi_N > 1, interpolated with the next node
        o = self.o_in
        n = self.n_in
        i = n - 1
        while i >= 0 and (v[o + i] - psi_a) * inv <= 1.0:
            i -= 1
        sat_in = 0
        if i < 0:
            rin = R0 + DR * self.in_i0; sat_in = -1
        elif i == n - 1:
            rin = R0 + DR * (self.in_i0 + n - 1); sat_in = 1
        else:
            a = (v[o + i] - psi_a) * inv; b = (v[o + i + 1] - psi_a) * inv
            ri = R0 + DR * (self.in_i0 + i)
            rin = (ri * (1.0 - b) + (ri + DR) * (a - 1.0)) / (a - b)
        # outer gap: first node with psi_N > 1, interpolated with the previous node
        o = self.o_out
        n = self.n_out
        i = 0
        while i < n and (v[o + i] - psi_a) * inv <= 1.0:
            i += 1
        sat_out = 0
        if i == 0:
            rout = R0 + DR * self.out_i0; sat_out = -1
        elif i == n:
            rout = R0 + DR * (self.out_i0 + n - 1); sat_out = 1
        else:
            a = (v[o + i] - psi_a) * inv; b = (v[o + i - 1] - psi_a) * inv
            ri = R0 + DR * (self.out_i0 + i)
            rout = (ri * (1.0 - b) + (ri - DR) * (a - 1.0)) / (a - b)
        gr = lin[32:64]; gz = lin[64:96]
        g = np.sqrt(gr * gr + gz * gz)
        d = (lin[0:32] - (psi_a + LVL * dpsi)) / g
        if dpsi < 0.0:
            d = -d
        return {"ok": True, "ok_b": ok_b, "d": d, "rin": rin, "rout": rout, "xl": xl, "xu": xu, "psi_a": psi_a,
                "psi_b": pb, "sat_in": sat_in, "sat_out": sat_out, "axis": ax}


class GridGeo:
    """Geo evaluated on a full node field psi[4225] (truth side: surrogate plant, Jacobians, checks)."""
    def __init__(self, axis0=(0.95, 0.0), **kw):
        self.g = Geo(track_axis=True, axis0=axis0, **kw)
        self.key = None

    def set_targets(self, pts, xt, flags, gapz, gaps_t):
        key = (np.asarray(pts).tobytes(), np.asarray(xt).tobytes(), np.asarray(flags).tobytes(), float(gapz),
               float(gaps_t[0]), float(gaps_t[1]))
        if key != self.key:
            self.g.set_targets(pts, xt, flags, gapz)
            self.g.set_rows(gaps_t[0], gaps_t[1])
            self.key = key

    def eval(self, psi):
        g = self.g
        lin = g.assemble(psi)
        return g.eval(lin, None, lambda q, nodes: psi[nodes].tolist())
