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
N_OBS = 585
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
N_E = 39          # 32 distances, Rin, Rout, lower X (R, Z), upper X (R, Z), delta_l guard
SQ2 = 2.0 ** 0.5
HERE = Path(__file__).resolve().parent
try:
    _clip = np._core.umath.clip
except AttributeError:                      # numpy < 2
    _clip = np.core.umath.clip

DEFAULTS = {
    "model": "model.npz", "f32": 1, "est_lam": 1.0,
    "k_shape": 300.0, "lam": 0.003, "w_gap": 20.0, "w_xr": 4.0, "w_zx": 32.0, "w_xu": 4.0,
    "e_clip": 0.05, "x_gate": 0.1, "ramp": 60, "k_zt": 150.0, "n_grad": 16, "n_reb": 4,
    "k_ip": -8.0, "ki_ip": -50.0, "ip_rate": 1.5e6, "ip_ff": 0.0, "g_ps": -10.0,
    "dec_sol": 1.0, "pf_m": 0.8, "ip_tau": 0.004, "ip_gain": 1.0,
    "kz_p": 0.003, "kz_d": -7.5e-6, "kz_i": 0.05,
    "tau_c": 0.015, "margin": 0.06, "dmax": 400.0, "grp_pow": 1.0,
    "tau_i": 0.03, "v_int": 40.0, "act_set": 1, "margin_sol": 0.06,
    "w_dl": 0.0, "dl_set": 0.088, "dl_clip": 0.006, "rate_max": 0.0,
    "ff_fix": 0, "sat_fix": 0, "v0_slew": 0.0, "mix_gate": 0.5, "n_shape": 1, "x_avg": 1, "kz_p_p4": 0.0, "kz_d_p4": 0.0, "hold_v": 0,
    "kz_a": 0.0, "kz_a_p4": -1.0,
    # model-based vertical compensator (lab/lqd.py): design file with one observer-based design per supply delay;
    # lq_d: the delay whose design is used (-1: PD law only), lq_k0: first step at which it drives P6 (the observer
    # runs from step 0 on the applied commands)
    "lq": "", "lq_d": -1, "lq_k0": 0,
    # g25: oscillation-triggered escalation (osc = 1, lq_d = -1, no probe).  The PD law drives P6; the observers of
    # all designs in the file follow the plant on the applied command.  A detector on the controller's own
    # vertical-position error (high-passed, mean square over ~20 steps) and the innovation powers J_d of the
    # observers (mean over osc_win steps) switch the P6 law ONCE to the design of delay osc_d when, for osc_hold
    # consecutive steps from step osc_kmin on, the oscillation amplitude exceeds osc_thr [m] and
    # J_osc_d < osc_m^2 * min(J_other): a sustained vertical oscillation on a plant whose response matches the
    # delay-osc_d model clearly better than the other delay models.  Never met: bit-identical to the PD law.
    "osc": 0, "osc_thr": 0.008, "osc_win": 60.0, "osc_m": 0.85, "osc_hold": 5, "osc_kmin": 45, "osc_d": 2,
    # g26: outboard widening of the tracked target by `wide` [m] (outer-gap target and the
    # outboard boundary points, weight cos^2 of the poloidal angle about the gap row).  wide_sw = 0: from the reset,
    # 1: only once the oscillation rule has switched the vertical law.  wide = 0: bit-identical to g25.
    "wide": 0.0, "wide_sw": 0,
    # g27: inboard counterpart `wide_in` [m] (inner-gap target and the inboard boundary points move inward
    # by wide_in, same weighting); the plasma width grows by wide + wide_in.  wide_in = 0: bit-identical to g26.
    "wide_in": 0.0,
    # supply-delay identification (H-lqg): a small zero-mean pseudo-random voltage pattern on some tracked coils
    # (pr_amp: 11 amplitudes in V, "" = off) from step pr_k0; a bank of coil-current predictors, one per delay
    # hypothesis 0..3, compares the measured currents (design file key B12 = instant current response); when the
    # log-likelihood ratio of the best hypothesis exceeds pr_thr (after pr_kmin probe steps) the probe stops and
    # the P6 law switches to the compensator of that delay (lq_d = -2).  Undecided at pr_kmax: PD law, probe off.
    # g24: every delay hypothesis is paired with a family of supply slew limits (pr_slew, fraction of the voltage
    # limit per step, 0 = none); the applied voltage of each family member is simulated from the issued commands.
    # The delay is decided on the best member per delay; the compensator is used only if the best member's slew is
    # none or >= pr_smild (the probe then reaches the coils undistorted), otherwise the PD law stays.
    "pr_amp": "", "pr_k0": 2, "pr_kmax": 240, "pr_kmin": 12, "pr_thr": 30.0, "pr_al": 0.1, "pr_be": 0.005,
    "pr_coils": "0,1,2,3,4,5,6,7,8,9", "pr_seed": 7, "pr_slew": "0,0.35,0.25,0.18,0.12,0.08,0.05", "pr_smild": 0.3,
    # time-scheduled Ip gains: (k_ip, ki_ip) until step ip_sw, linear blend to (k_ip2, ki_ip2) over ip_sw_n steps
    # (fast Ip capture at handover, damped loop afterwards); k_ip2 = 0 disables (bit-identical to g3)
    "k_ip2": 0.0, "ki_ip2": 0.0, "ip_sw": 60, "ip_sw_n": 60,
    # Ip target-rate feedforward (g7): once the internal Ip reference has caught the target after the handover,
    # its rate limit becomes ip_rate2 (0: keep ip_rate) and the reference motion is fed forward to the solenoid
    # reference rate with gain ip_ff2 = 1 / (dIp/dIsol) (about -0.045); both 0: bit-identical to g6
    "ip_ff2": 0.0, "ip_rate2": 0.0,
    # regime head (g10): learned linear refinement of the estimated lower X-point height in the sequence-end regime,
    # dZ = hx_gain * g * (b + h . s) with s the estimator latent and g = (P4-shape share) x (vertical-shift share)
    # of the observed target descriptor; "" = off (bit-identical to g7), "model" = arrays hx_h / hx_b of the
    # model file, else the path of an npz with h, b
    "hx": "", "hx_gain": 1.0,
    # second form of the regime head (2 learned scalars): dZ = g * (hx_c0 + hx_c1 * (clip(dl, hx_lo, hx_hi) - hx_dl0))
    # with dl = psi_N - 1 of the estimated lower X-point; fitted on closed-loop records (est - true height in the
    # scored window of the sequence case); hx_c1 = hx_c0 = 0: off
    "hx_c0": 0.0, "hx_c1": 0.0, "hx_dl0": 0.075, "hx_lo": 0.045, "hx_hi": 0.10,
    # capture gate of the gap weights: with the (unclipped, linearised) boundary RMS error E of the estimated
    # flux map, the two gap rows get the weight w_gap * clip((gg_e1 - E) / (gg_e1 - gg_e0), 0, 1); gg_e1 = 0: off
    "gg_e0": 0.0, "gg_e1": 0.0,
    # second gate (saturation of the gap estimates): weight factor clip((e_clip - max(|e_in|, |e_out|)) /
    # (e_clip - gg_g0), 0, 1): a gap error at the clip (= outside the estimator's gap window, magnitude unknown)
    # gets no extra weight; gg_g0 = 0: off.  Both gates on: the smaller factor counts.
    "gg_g0": 0.0,
    # anti-windup clamp of the shaping-coil references (g13): |I_ref - I| <= dmax_s for coils 1..10 (the Solenoid keeps
    # dmax).  A reference that leads its coil stores a shape error (the outer gap moves 31 cm per kA of P5): after a
    # far handover the stored lead becomes a 3-5 cm overshoot of the outer gap on arrival.  0: dmax for all coils.
    "dmax_s": 0.0,
    # g14: the narrow clamp only around a far approach.  dmax_n > 0: dmax_s applies while the gap gate is active
    # (a gap error above gg_g0) and for dmax_n steps after it, then the clamp reopens linearly to dmax over dmax_n
    # more steps.  Elsewhere a lead above dmax_s is real tracking error (induced voltages during Ip ramps and the
    # sequence morph) and must stay.  dmax_n = 0: dmax_s always (g13).
    "dmax_n": 0,
}


def crit5(b):
    """Critical point of a 5 x 5 node block (flat, index a * 5 + c): (move, dR, dZ, psi, det).

    Squared gradient at the 9 inner nodes (first minimum wins), unrolled."""
    b6 = b[6]; b7 = b[7]; b8 = b[8]; b11 = b[11]; b12 = b[12]; b13 = b[13]; b16 = b[16]; b17 = b[17]; b18 = b[18]
    fR = (b17 - b7) * HR
    fZ = (b13 - b11) * HZ
    g4 = fR * fR + fZ * fZ
    d = (b11 - b[1]) * HR; e = (b7 - b[5]) * HZ; g0 = d * d + e * e
    d = (b12 - b[2]) * HR; e = (b8 - b6) * HZ; g1 = d * d + e * e
    d = (b13 - b[3]) * HR; e = (b[9] - b7) * HZ; g2 = d * d + e * e
    d = (b16 - b6) * HR; e = (b12 - b[10]) * HZ; g3 = d * d + e * e
    d = (b18 - b8) * HR; e = (b[14] - b12) * HZ; g5 = d * d + e * e
    d = (b[21] - b11) * HR; e = (b17 - b[15]) * HZ; g6 = d * d + e * e
    d = (b[22] - b12) * HR; e = (b18 - b16) * HZ; g7 = d * d + e * e
    d = (b[23] - b13) * HR; e = (b[19] - b17) * HZ; g8 = d * d + e * e
    if not (g4 < g0 and g4 < g1 and g4 < g2 and g4 < g3 and g4 <= g5 and g4 <= g6 and g4 <= g7 and g4 <= g8):
        best = 1e300
        kb = 4
        k = 0
        for g in (g0, g1, g2, g3, g4, g5, g6, g7, g8):
            if g < best:
                best = g
                kb = k
            k += 1
        if kb != 4:
            return (kb // 3 - 1, kb % 3 - 1), 0.0, 0.0, 0.0, 0.0
    fRR = (b17 - 2.0 * b12 + b7) * IRR
    fZZ = (b13 - 2.0 * b12 + b11) * IZZ
    fRZ = (b18 + b6 - b8 - b16) * IRZ
    det = fRR * fZZ - 0.25 * fRZ * fRZ
    if det == 0.0:
        return None, 0.0, 0.0, b12, 0.0
    dR = -(fR * fZZ - 0.5 * fRZ * fZ) / det
    dZ = -(fZ * fRR - 0.5 * fRZ * fR) / det
    return None, dR, dZ, b12 + 0.5 * (fR * dR + fZ * dZ), det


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
        self.stk = self.F.shape[0] == 2 * N_PROBE + 26      # handover-calibrated (stacked) flux map
        # mixture of flux maps gated by the target: component 0 is fitted on all states, component 1 on the
        # states of the P4-shape targets (their prior differs: the plasma is far from its handover state)
        self.comp = [(self.F, self.V, self.mu_x, self.sn, self.mu_y)]
        if "F_b" in m.files and p["mix_gate"] < 1.0:
            self.comp.append((np.asarray(m["F_b"], float), np.ascontiguousarray(m["V_b"], dtype=self.ft),
                              np.asarray(m["mu_x_b"], float), np.asarray(m["sn_b"], float),
                              np.asarray(m["mu_y_b"], self.ft)))
        self.ic = 0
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
        self.lo[0] = self.lim[0, 0] + p["margin_sol"] * span[0]      # the solenoid swing is the flux budget
        self.hi[0] = self.lim[0, 1] - p["margin_sol"] * span[0]
        self.lo0, self.hi0 = float(self.lo[0]), float(self.hi[0])
        self.rmax = None
        if p["rate_max"] > 0:                                # cap on the reference rates of the shaping coils
            self.rmax = np.full(N_CTRL, np.inf)
            self.rmax[1:] = p["rate_max"] * iscale[1:N_CTRL] * DT
        self.Lc12 = np.zeros((N_COIL, N_CTRL)); self.Lc12[:N_CTRL] = self.L[:N_CTRL, :N_CTRL]
        self.Rc12 = np.zeros(N_COIL); self.Rc12[:N_CTRL] = self.R[:N_CTRL]
        self.lam_eye = p["lam"] * np.eye(N_CTRL)
        self.dmv = np.full(N_CTRL, float(p["dmax"]))
        if p["dmax_s"] > 0:
            self.dmv[1:] = p["dmax_s"]
        self.kint = (np.diag(self.L)[:N_CTRL] * DT / (p["tau_c"] * p["tau_i"])) if p["tau_i"] > 0 else None
        self.Vn = np.zeros((NL, self.r), self.ft)
        self.mun = np.zeros(NL, self.ft)
        self._fixed_rows()
        self.Vg = np.zeros((64, self.r), self.ft)
        self.mug = np.zeros(64, self.ft)
        self.lin = np.zeros(NL, self.ft)
        self.lin32 = self.lin[:32]
        self.s = np.zeros(self.r, self.ft)
        self.bf = np.zeros(N_E)
        self.bf32 = self.bf[:32]
        self.debug = env is not None or bool(p.get("debug"))
        self.n_shape = max(1, int(p["n_shape"]))
        self.avg = self.n_shape > 1 and bool(p["x_avg"])
        self.hold = self.n_shape > 1 and bool(p["hold_v"])
        self.nh = self.n_shape if self.hold else 1
        self.dt_h = DT * self.nh
        self.kint_h = None if self.kint is None else self.kint * self.nh
        self.c = self
        self.dbg = {}
        self.lq = {}
        self.pr_B = None
        if p["lq"]:
            lp = Path(p["lq"])
            if not lp.is_absolute():
                lp = (HERE / lp) if (HERE / lp).exists() else (HERE.parent / lp)
            lm = np.load(lp)
            for d in (0, 1, 2):
                if f"A{d}" in lm.files:
                    self.lq[d] = tuple(np.ascontiguousarray(lm[f"{k}{d}"], dtype=float) for k in "ABCKL")
            self.pr_B = np.ascontiguousarray(lm["B12"], dtype=float) if "B12" in lm.files else None
        self.pr_amp = None
        if p["pr_amp"]:
            amp = np.zeros(12)
            a_ = np.array([float(x) for x in str(p["pr_amp"]).split(",")], float)
            amp[:len(a_)] = a_
            amp[N_CTRL] = 0.0
            self.pr_amp = amp
            rng = np.random.default_rng(int(p["pr_seed"]))
            nb = int(p["pr_kmax"]) // 2 + 2
            bits = rng.integers(0, 2, (nb, 12)) * 2.0 - 1.0
            pat = np.empty((2 * nb, 12))
            pat[0::2] = bits; pat[1::2] = -bits                # Manchester code: every coil's current bump stays bounded
            self.pr_pat = pat * amp
            self.pr_sel = np.array([int(x) for x in str(p["pr_coils"]).split(",")], int)
            self.pr_sl = np.array([float(x) for x in str(p["pr_slew"]).split(",")], float)
        self.hx_h = None
        self.hx_b = 0.0
        self.hx_g = 0.0
        self.hx_dl = bool(p["hx_c0"] != 0.0 or p["hx_c1"] != 0.0)
        self.hx_dz = 0.0
        if p["hx"]:
            if p["hx"] == "model":
                hh, hb = m["hx_h"], m["hx_b"]
            else:
                hp = Path(p["hx"])
                if not hp.is_absolute():
                    hp = (HERE / hp) if (HERE / hp).exists() else (HERE.parent / hp)
                hm = np.load(hp)
                hh, hb = hm["h"], hm["b"]
            self.hx_h = np.ascontiguousarray(hh, dtype=self.ft)
            self.hx_b = float(hb)

    # ------------------------------------------------------------------ episode state
    def reset(self, env_or_low=None, info_or_high=None):
        if hasattr(env_or_low, "vmax"):
            self.low, self.high = -np.asarray(env_or_low.vmax, float), np.asarray(env_or_low.vmax, float)
        else:
            self.low, self.high = np.asarray(env_or_low, float), np.asarray(info_or_high, float)
        self.k = 0
        self.P = None
        self.x0 = None
        self.ops = [None] * len(self.comp)
        if self.ic != 0:
            self.ic = 0
            self.F, self.V, self.mu_x, self.sn, self.mu_y = self.comp[0]
            self._fixed_rows()
        self.I_ref = None
        self.ip_int = 0.0
        self.ip_cap = False
        self.ip_cap_k = 0
        self.z_prev = None
        self.zv_prev = 0.0
        self.v0_last = None
        self.z_int = 0.0
        self.z_off = 0.0
        self.lq_cur = self.lq.get(int(self.p["lq_d"]))
        self.lq_x = None if self.lq_cur is None else np.zeros(self.lq_cur[0].shape[0])
        self.lq_bank = None
        self.osc_on = bool(self.p["osc"]) and self.lq_cur is None and int(self.p["osc_d"]) in self.lq and len(self.lq) > 1
        self.osc_s = None; self.osc_q = 0.0; self.osc_c = 0; self.osc_k = -1
        self.wide_on = bool(self.p["wide"] or self.p["wide_in"]) and not self.p["wide_sw"]
        self.osc_J = {d: 0.0 for d in self.lq}
        if self.osc_on:
            self.lq_bank = {d: [v, np.zeros(v[0].shape[0])] for d, v in self.lq.items()}
        self.pr_d = -1                                  # identified delay (-1: undecided)
        self.pr_k = -1                                  # step of the decision
        self.pr_llr = 0.0
        self.pr_s = -1                                  # index of the identified slew member
        self.pr_act = self.pr_amp is not None and self.pr_B is not None
        if self.pr_act:
            ns = len(self.pr_sl)
            self.pr_xf = np.zeros((4, ns, 12)); self.pr_c = np.zeros((4, ns, 12)); self.pr_w = np.zeros((4, ns, 12))
            self.pr_sse = np.zeros((4, ns)); self.pr_n = 0
            self.pr_a = None                            # simulated applied voltages per slew hypothesis [ns, 12]
            self.pr_step = np.where(self.pr_sl[:, None] > 0, self.pr_sl[:, None] * np.abs(self.high)[None, :], np.inf)
            if int(self.p["lq_d"]) == -2:
                self.lq_bank = {d: [v, np.zeros(v[0].shape[0])] for d, v in self.lq.items()}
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
        self.mask = 0
        self.mdir = [0.0] * N_CTRL
        self.vint = np.zeros(N_CTRL)
        self.xp = None
        self.kk = None
        self.gg = 1.0
        self.aw_c = 1 << 30
        if self.p["dmax_s"] > 0 and self.p["dmax_n"] > 0:
            self.dmv[1:] = self.p["dmax"]
        self.kzp = self.p["kz_p"]
        self.kzd = self.p["kz_d"]
        self.kza = self.p["kz_a"]
        self.nacc = 0
        self.acc = None
        self.geo = (None, None, None, 0.0)

    def _fixed_rows(self):
        self.Vn[O_Z] = self.V[NR * NZ + 0]; self.mun[O_Z] = self.mu_y[NR * NZ + 0]
        self.Vn[O_A] = self.V[NR * NZ + 2]; self.mun[O_A] = self.mu_y[NR * NZ + 2]

    def _select(self, ic):
        """Make mixture component ic the active flux map (its latent operator is built on first use)."""
        self.ic = ic
        self.F, self.V, self.mu_x, self.sn, self.mu_y = self.comp[ic]
        if self.ops[ic] is None:
            self._estimator(self.x0)
            self.ops[ic] = (self.P, self.c0)
        else:
            self.P, self.c0 = self.ops[ic]
        self._fixed_rows()
        vz = self.Vn[O_Z].astype(float)
        self.zrow = vz @ self.P.astype(float)
        self.zc = float(self.mun[O_Z]) - float(vz @ self.c0.astype(float))
        for q in range(2):
            if self.cen[q] is not None:
                self._set_block(q, self.cen[q])

    def _estimator(self, x):
        """Latent operator for the live channel set (dead magnetic channels read exactly 0).

        Stacked model: features [(x_k - x_0) / sqrt2, (x_k + x_0) / sqrt2, currents_k, currents_0]; the first
        observation x_0 of the episode enters the constant c0, so that per step  s = P x_k - c0  as before."""
        lam = self.p["est_lam"] * np.eye(self.r)
        live = x[:N_PROBE] != 0.0
        if not self.stk:
            keep = np.ones(N_RT, bool)
            keep[:N_PROBE] = live
            Fk = self.F[keep]
            Pk = np.linalg.solve(Fk.T @ Fk + lam, Fk.T)
            P = np.zeros((self.r, N_RT))
            P[:, keep] = Pk / self.sn[keep]
            self.c0 = (P @ self.mu_x).astype(self.ft)
            self.P = np.ascontiguousarray(P, dtype=self.ft)
            return
        n2 = 2 * N_PROBE
        keep = np.ones(n2 + 26, bool)
        keep[:N_PROBE] = live; keep[N_PROBE:n2] = live
        Fk = self.F[keep]
        Pk = np.linalg.solve(Fk.T @ Fk + lam, Fk.T)
        P = np.zeros((self.r, n2 + 26))
        P[:, keep] = Pk / self.sn[keep]
        Pa, Pc = P[:, :N_PROBE], P[:, N_PROBE:n2]
        Px = np.empty((self.r, N_RT))
        Px[:, :N_PROBE] = (Pa + Pc) / SQ2
        Px[:, N_PROBE:] = P[:, n2:n2 + 13]
        x0 = np.asarray(x, float)
        c0 = P @ self.mu_x - ((Pc - Pa) / SQ2) @ x0[:N_PROBE] - P[:, n2 + 13:] @ x0[N_PROBE:]
        self.c0 = c0.astype(self.ft)
        self.P = np.ascontiguousarray(Px, dtype=self.ft)

    # ------------------------------------------------------------------ target-dependent maps
    def _scalars(self, tl):
        """Cheap per-change part: scalar targets from the observed descriptor (exact affine map)."""
        t = np.array(tl[:68])
        g = t.dot(self.TW[:68]) + self.TW[68]
        self.rin_t, self.rout_t, self.gapz, self.zc_t = g.tolist()
        if self.wide_on:
            self.rout_t += self.p["wide"]
            self.rin_t -= self.p["wide_in"]
        self.have = (tl[68] > 0.5, tl[69] > 0.5)
        self.xt = tl[64:68]
        self.t68 = t

    def _rebuild(self):
        t = self.t68
        # Jacobian: blend of the group Jacobians by the target's coordinates in the span of the group targets
        wg = np.empty(len(self.G_pts))
        cg = (t[:64] - self.G_pts[0]) @ self.Dpinv
        wg[1:] = np.clip(cg, 0.0, 1.0)
        wg[0] = max(0.0, 1.0 - wg[1:].sum())
        wg /= wg.sum()
        # share of the P4 shape in the target (unclipped coordinates: a vertical shift alone gives -1 + 1 = 0)
        ic = 1 if len(self.comp) > 1 and cg[0] + cg[2] >= self.p["mix_gate"] else 0
        if ic != self.ic or self.P is None:
            self._select(ic)
        # vertical gains follow the P4-shape share of the target (that family needs a higher loop gain)
        sh = min(max(float(cg[0] + cg[2]), 0.0), 1.0)
        p = self.p
        self.kzp = p["kz_p"] + ((p["kz_p_p4"] - p["kz_p"]) * sh if p["kz_p_p4"] else 0.0)
        self.kzd = p["kz_d"] + ((p["kz_d_p4"] - p["kz_d"]) * sh if p["kz_d_p4"] else 0.0)
        # two-tap smoothing of the Zcur rate, (d_k + a d_k-1) / (1 + a): gain (1 - a) / (1 + a) at the Nyquist
        # frequency (the period-2 mode of plants without supply delay), a / (1 + a) steps of delay below it
        self.kza = p["kz_a"] + ((p["kz_a_p4"] - p["kz_a"]) * sh if p["kz_a_p4"] >= 0.0 else 0.0)
        V, mu = self.V, self.mu_y
        pts = t[:64].reshape(32, 2)
        if self.wide_on:
            pts = pts.copy()
            rc = 0.5 * (self.rin_t + self.rout_t)
            dr = pts[:, 0] - rc; dz = pts[:, 1] - self.gapz
            cth = np.maximum(dr, 0.0) / np.sqrt(dr * dr + dz * dz + 1e-12)
            pts[:, 0] += p["wide"] * cth * cth
            if p["wide_in"]:
                cti = np.maximum(-dr, 0.0) / np.sqrt(dr * dr + dz * dz + 1e-12)
                pts[:, 0] -= p["wide_in"] * cti * cti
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
        J = np.tensordot(wg, self.G_J, axes=1)
        self.A_all = J[:N_E, 1:1 + N_CTRL] * self.S
        self.a_sol = J[:N_E, 0].copy()
        self.dz_dI6 = float(J[40, N_CTRL])
        self.wg = wg
        # sequence-end regime = P4-shape share x vertical-shift share of the observed target (both continuous)
        self.hx_g = sh * min(max(float(cg[2]), 0.0), 1.0) * p["hx_gain"] if (self.hx_h is not None or self.hx_dl) else 0.0
        self.Kp = {}
        self.k_reb = self.k
        self.dirty = False
        self.k_grad = -10 ** 9

    def _set_block(self, q, c):
        self.cen[q] = c
        nd = c[0] * NZ + c[1] + O5
        o = O_L + 25 * q
        self.Vn[o:o + 25] = self.V[nd]; self.mun[o:o + 25] = self.mu_y[nd]

    def _kp(self, okl, oku, mask=0, gd=0, ng=0):
        """Operators: rows [P6 | 10 shaping coils] x 38 error entries; solenoid decoupling vector.

        ``mask``: bit c set = shaping coil c (index in the controlled set, 1..10) sits at a current bound and is
        left out of the least squares, so that the remaining coils take over."""
        p = self.p
        wv = np.full(N_E, 1.0 / 32)
        wv[32:34] = 0.0 if ng else p["w_gap"] / 32
        wv[34] = p["w_xr"] / 32 if okl else 0.0
        wv[35] = p["w_zx"] / 32 if okl else 0.0
        wv[36] = p["w_xr"] / 32 if oku else 0.0
        wv[37] = p["w_xu"] / 32 if oku else 0.0
        wv[38] = p["w_dl"] / 32 if gd else 0.0
        A = self.A_all
        if mask:
            A = A.copy()
            for c in range(1, N_CTRL):
                if (mask >> c) & 1:
                    A[:, c - 1] = 0.0
        H = A.T @ (wv[:, None] * A) + self.lam_eye
        Kop = np.linalg.solve(H, A.T * wv) * self.S[:, None]
        Kp = np.empty((N_CTRL, N_E))
        Kp[0] = Kop[N_CTRL - 1]
        Kp[1:] = Kop[:N_CTRL - 1]
        ka = np.zeros(N_CTRL)
        ka[1:] = (Kop @ self.a_sol)[:N_CTRL - 1]
        r = self.Kp[(okl, oku, mask, gd, 1) if ng else (okl, oku, mask, gd)] = (Kp, ka)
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

    def _pr_update(self, im):
        """Bank of coil-current predictors: hypothesis d sees the command issued at step k-1-d."""
        p = self.p
        self.pr_im = im
        if self.k == 0:
            self.pr_xf[:] = im
            return
        if self.pr_d >= 0:
            return
        xp = self.pr_xf + self.pr_w + self.pr_c
        e = im - xp
        self.pr_xf = xp + p["pr_al"] * e
        self.pr_c += p["pr_be"] * e
        kp_ = self.k - p["pr_k0"]
        if kp_ >= 3:
            es = e[:, :, self.pr_sel]
            sse = self.pr_sse
            sse += (es * es).sum(axis=2)
            self.pr_n += es.shape[2]
            if kp_ >= p["pr_kmin"]:
                dm = sse.min(axis=1)                    # best slew member of every delay
                o = np.argsort(dm)
                b = int(o[0])
                llr = 0.5 * (dm[o[1]] - dm[b]) * self.pr_n / max(float(dm[b]), 1e-9)
                self.pr_llr = llr
                if llr > p["pr_thr"]:
                    self.pr_d = b
                    self.pr_k = self.k
                    js = int(np.argmin(sse[b]))
                    self.pr_s = js
                    sl = float(self.pr_sl[js])
                    bank = self.lq_bank
                    if bank is not None and b in bank and (sl == 0.0 or sl >= p["pr_smild"]):
                        self.lq_cur, self.lq_x = bank[b]
                    self.lq_bank = None
                    self.pr_act = False

    # ------------------------------------------------------------------ control step
    def act(self, obs, env=None):
        p = self.p
        if type(obs) is list:
            xa = np.fromiter(obs, float, N_OBS)
            tl = obs[N_RT:N_RT + 71]
            ip = obs[N_RT - 1]
            i0 = obs[N_PROBE]
        else:
            xa = np.asarray(obs, float)
            tl = xa[N_RT:N_RT + 71].tolist()
            ip = float(xa[N_RT - 1])
            i0 = float(xa[N_PROBE])
        if self.x0 is None:
            self.x0 = xa[:N_RT].copy()
        if self.pr_act:
            self._pr_update(xa[N_PROBE:N_PROBE + 12])
        if tl != self.tkey:
            self.tkey = tl
            self.ip_t = tl[70]
            t70 = tl[:70]
            if t70 != self.t70:
                self.t70 = t70
                self._scalars(tl)
                self.dirty = True
        avg = self.avg
        if avg:
            # multi-rate: the shape loop works on the mean of the observations since its last step
            if self.nacc:
                self.acc += xa[:N_RT]
            else:
                self.acc = xa[:N_RT].copy()
            self.nacc += 1
        slow = self.xp is None or self.k % self.n_shape == 0
        xs = xa                                    # signals of the slow loops (mean since their last step)
        ips = ip
        if slow:
            # ================= shape loop (every n_shape steps): estimator, scored geometry, least squares
            if self.dirty and (self.k_reb is None or self.k - self.k_reb >= p["n_reb"]):
                self._rebuild()
            if avg and self.nacc > 1:
                xm = self.acc
                xm /= self.nacc
                x = xm.astype(self.ft)
                if self.hold:
                    xs = xm
                    ips = float(xm[N_RT - 1])
                    i0 = float(xm[N_PROBE])
            else:
                x = xa[:N_RT].astype(self.ft)
            self.nacc = 0
            s = self.s
            np.dot(self.P, x, out=s)
            s -= self.c0
            lin = self.lin
            np.dot(self.Vn, s, out=lin)
            lin += self.mun
            v = lin.tolist()
            psi_a = v[O_A]
            if avg:
                z = (float(self.zrow.dot(xa[:N_RT])) + self.zc) / ip if ip > 1.0 else 0.0
            else:
                z = v[O_Z] / ip if ip > 1.0 else 0.0
            # ---- scored geometry from the estimated flux
            xl = self._crit(0, v) if self.cen[0] is not None else None
            xu = self._crit(1, v) if self.cen[1] is not None else None
            if xl is not None and self.hx_g > 0.0:
                hz = 0.0
                if self.hx_h is not None:
                    hz = float(self.hx_h.dot(s)) + self.hx_b
                if self.hx_dl and xu is not None and abs(xu[2] - psi_a) < abs(xl[2] - psi_a) and xu[2] != psi_a:
                    # lower X-point is the secondary one: dl = (psi_xl - psi_b) / (psi_b - psi_a) > 0
                    hd = (xl[2] - xu[2]) / (xu[2] - psi_a)
                    hd = min(max(hd, p["hx_lo"]), p["hx_hi"])
                    hz += p["hx_c0"] + p["hx_c1"] * (hd - p["hx_dl0"])
                self.hx_dz = self.hx_g * hz
                xl = (xl[0], xl[1] - self.hx_dz, xl[2])
            else:
                self.hx_dz = 0.0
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
            gd = 0
            dl = 0.0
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
                if p["gg_e1"] > 0.0:
                    e_b = (float(b32.dot(b32)) / 32.0) ** 0.5
                    self.gg = min(max((p["gg_e1"] - e_b) / (p["gg_e1"] - p["gg_e0"]), 0.0), 1.0)
                if p["gg_g0"] > 0.0:
                    e_g = max(abs(e_in), abs(e_out))
                    g2 = min(max((ec - e_g) / (ec - p["gg_g0"]), 0.0), 1.0)
                    self.gg = min(self.gg, g2) if p["gg_e1"] > 0.0 else g2
                _clip(b32, -ec, ec, out=b32)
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
                # delta_l guard: the lower X-point is scored only while its psi_N is within 0.1 of the boundary
                b[38] = 0.0
                if xl is not None and xu is not None:
                    dl = (xl[2] - pb) * inv
                    if dl > p["dl_set"] and p["w_dl"] > 0.0:
                        b[38] = max(p["dl_set"] - dl, -p["dl_clip"])
                        gd = 1
            mask = self.mask
            kk = self.Kp.get((okl, oku, mask, gd))
            if kk is None:
                kk = self._kp(okl, oku, mask, gd)
            xp = kk[0].dot(b)
            if self.gg < 1.0:
                # far-from-target capture: fade the gap rows out (blend with the operator without them)
                kn = self.Kp.get((okl, oku, mask, gd, 1))
                if kn is None:
                    kn = self._kp(okl, oku, mask, gd, 1)
                gg = self.gg
                xp = gg * xp + (1.0 - gg) * kn[0].dot(b)
                kk = (kk[0], gg * kk[1] + (1.0 - gg) * kn[1])
            if mask:
                # release a coil from its bound when the unconstrained solution moves it back inside
                kf = self.Kp.get((okl, oku, 0, gd))
                if kf is None:
                    kf = self._kp(okl, oku, 0, gd)
                k0 = kf[0]
                md = self.mdir
                for c in range(1, N_CTRL):
                    if (mask >> c) & 1 and float(k0[c].dot(b)) * md[c] < 0.0:
                        mask &= ~(1 << c)
                self.mask = mask
            self.xp = xp
            self.kk = kk
            if self.debug:
                self.geo = (xl, xu, (psi_a, pb), dl)
        else:
            # ================= fast step: Zcur from its direct row, shape-loop rates held
            z = (float(self.zrow.dot(xa[:N_RT])) + self.zc) / ip if ip > 1.0 else 0.0
            xp = self.xp
            kk = self.kk
            mask = self.mask
        if slow or not self.hold:
            dt = self.dt_h
            # ---- current references
            I12 = xs[N_PROBE:N_PROBE + N_COIL]
            ipz = ip
            ip = ips
            I = I12[:N_CTRL]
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
            self.z_off += p["k_zt"] * ramp * self.dz_dI6 * float(xp[0]) * dt
            if p["ip_rate"] > 0:
                r = p["ip_rate"] * dt
                if self.ip_cap:
                    if p["ip_rate2"]:
                        r = p["ip_rate2"] * dt
                elif abs(ip_t - self.ipr) <= r and (p["ip_rate2"] or p["ip_ff2"]):
                    self.ip_cap = True                      # handover offset captured: from the next step on
                    self.ip_cap_k = self.k
                dref = min(max(ip_t - self.ipr, -r), r)
            else:
                dref = ip_t - self.ipr
            self.ipr += dref
            ip_err = self.ipr - ip
            if p["k_ip2"]:
                w = min(1.0, max(0.0, (self.k - p["ip_sw"]) / float(p["ip_sw_n"])))
                kp_ = p["k_ip"] + (p["k_ip2"] - p["k_ip"]) * w
                ki_ = p["ki_ip"] + (p["ki_ip2"] - p["ki_ip"]) * w
                self.ip_int += ki_ * ip_err * dt            # integral of ki e: bumpless under gain changes
                d0 = kp_ * ip_err + self.ip_int
            else:
                self.ip_int += ip_err * dt
                d0 = p["k_ip"] * ip_err + p["ki_ip"] * self.ip_int
            if p["ip_rate"] > 0:
                d0 += p["ip_ff"] * (dref / dt) / p["g_ps"]
                if p["ip_ff2"] and self.ip_cap and self.k > self.ip_cap_k:
                    d0 += p["ip_ff2"] * (dref / dt)
            if p["pf_m"]:
                if self.ip_f is None:
                    self.ip_f = ip
                dipf = (ip - self.ip_f) * (dt / p["ip_tau"])
                self.ip_f += dipf
                dIdt += (p["pf_m"] * (dipf / dt) / max(self.ip_f, 1.0)) * I_ref
            if p["dec_sol"]:
                ir0 = float(I_ref[0])
                lo0 = max(self.lo0, i0 - p["dmax"]); hi0 = min(self.hi0, i0 + p["dmax"])
                ds = min(max(ir0 + d0 * dt, lo0), hi0) - ir0
                dIdt -= (p["dec_sol"] * ds / dt) * kk[1]
            dIdt[0] = d0
            dIdt *= dt
            if self.rmax is not None:
                np.maximum(dIdt, -self.rmax * self.nh, out=dIdt); np.minimum(dIdt, self.rmax * self.nh, out=dIdt)
            I_new = I_ref + dIdt
            lo = self.lo; hi = self.hi
            if p["ff_fix"]:
                # feed forward only the intended reference motion: the anti-windup clamp drags the reference along
                # with a current that runs away, and its rate must not be turned into a voltage that sustains it
                ffd = _clip(I_new, lo, hi)
                ffd -= I_ref
            if p["dmax_n"] > 0 and p["dmax_s"] > 0:
                if self.gg < 1.0:
                    self.aw_c = 0
                    self.dmv[1:] = p["dmax_s"]
                elif self.aw_c <= 2 * p["dmax_n"]:
                    self.aw_c += 1
                    f_aw = min(max((self.aw_c - p["dmax_n"]) / p["dmax_n"], 0.0), 1.0)
                    self.dmv[1:] = p["dmax_s"] + (p["dmax"] - p["dmax_s"]) * f_aw
            _clip(I_new, I - self.dmv, I + self.dmv, out=I_new)
            I_cl = _clip(I_new, lo, hi)
            if p["act_set"] and I_cl.tobytes() != I_new.tobytes():
                over = I_new > hi
                under = I_new < lo
                if over.any() or under.any():
                    md = self.mdir
                    for c in range(1, N_CTRL):
                        if over[c]:
                            mask |= 1 << c; md[c] = 1.0
                        elif under[c]:
                            mask |= 1 << c; md[c] = -1.0
                    self.mask = mask
            I_new = I_cl
            d = ffd if p["ff_fix"] else I_new - I_ref
            d /= dt
            e = I_new - I
            if self.kint is not None:
                vi = self.vint
                vi += self.kint_h * e
                _clip(vi, -p["v_int"], p["v_int"], out=vi)
            e /= p["tau_c"]
            d += e
            self.I_ref = I_new
            out = self.Lc12.dot(d)
            out += self.Rc12 * I12
            if self.kint is not None:
                out[:N_CTRL] += vi
            if p["sat_fix"]:
                # a coil that cannot deliver its demanded rate (voltage limit, own slew limit of the solenoid) must
                # not be decoupled from the others as if it did: take the undelivered rate out of every coil
                Lc = self.Lc12
                v0 = float(out[0])
                lim0 = float(self.high[0])
                v0c = min(max(v0, -lim0), lim0)
                if p["v0_slew"] > 0 and self.v0_last is not None:
                    v0c = min(max(v0c, self.v0_last - p["v0_slew"]), self.v0_last + p["v0_slew"])
                if v0c != v0:
                    out += Lc[:, 0] * ((v0c - v0) / Lc[0, 0])
                self.v0_last = v0c
                if p["sat_fix"] > 1:
                    for c in range(1, N_CTRL):
                        vc = float(out[c]); lc = float(self.high[c])
                        if vc > lc:
                            out += Lc[:, c] * ((lc - vc) / Lc[c, c])
                        elif vc < -lc:
                            out += Lc[:, c] * ((-lc - vc) / Lc[c, c])
            if self.hold:
                self.vout = out.copy()
            ip = ipz
        else:
            # fast step of the multi-rate law: the 11 tracked coils keep their voltages
            out = self.vout.copy()
        # ---- vertical loop on P6
        zipv = 0.0 if self.z_prev is None else (z - self.z_prev) / DT * ip
        self.z_prev = z
        ka = self.kza
        if ka:
            zv = (zipv + ka * self.zv_prev) / (1.0 + ka)
            self.zv_prev = zipv
            zipv = zv
        zip_err = (self.zc_t + self.z_off - z) * ip
        self.z_int += zip_err * DT
        u6 = self.kzp * zip_err + self.kzd * zipv + p["kz_i"] * self.z_int
        lq = self.lq_cur
        lim6 = float(self.high[N_CTRL])
        if lq is not None:
            # observer on the Z*Ip error (deviation from the target), driven by the command that is applied
            A_, B_, C_, K_, L_ = lq
            xb = self.lq_x
            xh = xb + L_ * (-zip_err - float(C_.dot(xb)))
            if self.k >= p["lq_k0"]:
                u6 = -float(K_.dot(xh))
            self.lq_x = A_.dot(xh) + B_ * min(max(u6, -lim6), lim6)
        elif self.lq_bank is not None:
            # delay not identified yet: the PD law drives P6, the observers of all designs follow the plant
            u6c = min(max(u6, -lim6), lim6)
            osc = self.osc_on
            J = self.osc_J
            wi = 1.0 / p["osc_win"]
            for d_, bk in self.lq_bank.items():
                A_, B_, C_, K_, L_ = bk[0]
                xb = bk[1]
                inn = -zip_err - float(C_.dot(xb))
                xh = xb + L_ * inn
                bk[1] = A_.dot(xh) + B_ * u6c
                if osc:
                    J[d_] += (inn * inn - J[d_]) * wi
            if osc:
                ze = z - self.zc_t - self.z_off
                s_ = self.osc_s
                s_ = ze if s_ is None else s_ + 0.1 * (ze - s_)
                self.osc_s = s_
                hp = ze - s_
                self.osc_q += 0.05 * (hp * hp - self.osc_q)
                D = int(p["osc_d"])
                if (self.k >= p["osc_kmin"] and self.osc_q > p["osc_thr"] ** 2
                        and J[D] < p["osc_m"] ** 2 * min(v_ for d_, v_ in J.items() if d_ != D)):
                    self.osc_c += 1
                    if self.osc_c >= p["osc_hold"]:
                        self.lq_cur, self.lq_x = self.lq_bank[D]       # the design takes over from the next step
                        self.lq_bank = None
                        self.osc_k = self.k
                        if (p["wide"] or p["wide_in"]) and p["wide_sw"]:
                            self.wide_on = True
                            self.tkey = None; self.t70 = None      # targets are rebuilt on the next step
                else:
                    self.osc_c = 0
        out[N_CTRL] = u6
        if self.pr_act:
            kp_ = self.k - p["pr_k0"]
            if kp_ >= 0 and self.pr_d < 0:
                out += self.pr_pat[kp_]
        self.k += 1
        _clip(out, self.low, self.high, out=out)
        if self.pr_act:
            hold = self.Rc12 * self.pr_im
            a_ = self.pr_a
            if a_ is None:
                a_ = np.repeat(hold[None], len(self.pr_sl), 0)       # the supplies start from the hold voltage R I
            a_ = a_ + np.clip(out[None] - a_, -self.pr_step, self.pr_step)
            self.pr_a = a_
            w = self.pr_w
            w[1:] = w[:-1]
            w[0] = (a_ - hold).dot(self.pr_B.T)
            if self.k > p["pr_kmax"] + p["pr_k0"] and self.pr_d < 0:
                self.pr_act = False                     # undecided: PD law for the rest of the episode
                self.lq_bank = None
        sm = float(out.dot(out))
        if sm != sm:
            out = np.where(np.isfinite(out), out, 0.0)
        if self.debug:
            xl, xu, ps, dl = self.geo
            b = self.bf
            self.dbg = {"d": b[:32].copy(), "eg": np.array([b[32], b[33]]), "xl": np.array(xl or (np.nan,) * 3),
                        "xu": np.array(xu or (np.nan,) * 3), "z": z, "z_t": self.zc_t + self.z_off, "I_ref": self.I_ref,
                        "ipr": self.ipr, "psi": np.array([ps[0], ps[1] if ps[1] is not None else np.nan]), "dl": dl, "hx": self.hx_dz, "gg": self.gg,
                        "pr_d": self.pr_d, "pr_k": self.pr_k, "pr_llr": self.pr_llr, "pr_s": self.pr_s,
                        "osc_k": self.osc_k, "osc_a": self.osc_q ** 0.5}
        return out
