"""Per-plant static-equilibrium data: corrected linearisations (central FD) and labelled equilibria.

python gen_static.py --out DIR --rz sg1 [--over JSON] [--cases ...] --seeds 9101-9140 [--workers 100]
                     [--ctl SPEC] [--n-traj 120] [--n-rand 150] [--no-samples]

For every (case, seed), after env.reset(seed):
 1. central-difference Jacobians at the post-handover state x0  -> DIR/plant_CASE_SEED.npz (LinEnv file)
 2. a closed-loop rollout on that linear plant (controller SPEC) supplies realistic states (eddy currents,
    profile drift, transients); a subsample of them, perturbed, is re-solved with the static GS solver
 3. a quasi-Newton polish with true outputs finds x*, the best static state for the final target
    (feasibility: what an ideal estimator + exact integral action could reach)
 4. central-difference Jacobians at x* -> DIR/plantT_CASE_SEED.npz (dynamics of x0, outputs of x*)
 5. random perturbations around x*, re-solved
Samples -> DIR/samples_CASE_SEED.npz: clean probes, coil currents, Ip, psi on the grid (float32),
psi_axis, psi_bndry, X-points, axis, rho rays, gaps on grid rows, Zcur/Rcur, metric errors, tags.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/baseline/shape_vc")
sys.path.insert(0, str(HERE))

GAP_DZ = (-0.1, 0.0, 0.1)
GAP_ROWS = (-0.06875, 0.0, 0.06875, 0.1375)     # grid rows around the gap heights of all cases
SCALE_ACT, SCALE_VES, SCALE_IP, SCALE_TH = 12.0, 2.0, 12.0, 8.0
DEFAULT_CTL = 'mod:/workspace/research/lab/ctl_v1.py:Ctl:{"k_ip":-8,"ki_ip":-50,"kz_d":-7.5e-6,"w_mid":20}'


def descr(env, eq, gz):
    import numpy as np
    import common as lab
    tr = lab.truth(env, eq)
    g = []
    for dz in GAP_DZ:
        g += list(env._gaps(eq, gz + dz))
    try:
        ax = np.asarray(eq.magneticAxis(), float)[:2]
    except Exception:  # noqa: BLE001
        ax = np.full(2, np.nan)
    return np.concatenate([tr["rho"], tr["xlow"], tr["xup"], g, [tr["zcur"], tr["rcur"]], ax]).astype(float)


def probes_of(env, eq):
    import numpy as np
    pr = env.tokamak.probes
    return np.concatenate([np.asarray(pr.calculate_fluxloop_value(eq), float),
                           np.asarray(pr.calculate_pickup_value(eq), float)])


class Static:
    """Static GS solves on the stepper's auxiliary equilibrium (eq2/profiles2) for any state and profile."""

    def __init__(self, env):
        import numpy as np
        self.np = np
        self.env = env
        self.st = env.stepping
        self.pname = self.st.profiles_param
        self.names = ("alpha_m", "alpha_n", self.pname)
        self.n_solves = 0

    def theta_of(self, prof):
        return self.np.array([getattr(prof, k) for k in self.names], float)

    def solve(self, x, th, guess=None, rtol=1e-8):
        """Returns eq2 after the solve (raises on failure). ``guess``: plasma_psi warm start."""
        st, np = self.st, self.np
        if guess is not None:
            st.eq2.plasma_psi = np.copy(guess)
        for k, v in zip(self.names, th):
            setattr(st.profiles2, k, float(v))
        st.assign_currents_solve_GS(np.asarray(x, float), rtol)
        self.n_solves += 1
        eq = st.eq2
        if np.asarray(eq.opt).size == 0 or not np.all(np.isfinite(eq.plasma_psi)):
            raise RuntimeError("no plasma")
        return eq

    def restore(self):
        st = self.st
        st._reset_linearization_solve_state()
        st.assign_currents(st.currents_vec, profiles=st.profiles1, eq=st.eq1)


def fd_steps(st, n):
    import numpy as np
    dI = np.asarray(st.final_dI_record, float).copy()
    sc = np.full(n, SCALE_VES); sc[:12] = SCALE_ACT; sc[-1] = SCALE_IP
    return dI * sc, np.asarray(st.final_dtheta_record, float) * SCALE_TH


def linearise(S, xc, thc, gz, psi_c, with_psi=True):
    """Central-difference output maps about (xc, thc): descriptors, probes, psi grid."""
    np = S.np
    env, st = S.env, S.st
    n = len(xc)
    dI, dth = fd_steps(st, n)
    eq = S.solve(xc, thc, psi_c)
    psi_c = np.copy(eq.plasma_psi)
    y0, p0 = descr(env, eq, gz), probes_of(env, eq)
    g0 = np.asarray(eq.psi(), float).ravel()
    Cx = np.zeros((len(y0), n)); Hx = np.zeros((len(p0), n))
    Gx = np.zeros((len(g0), n), np.float32) if with_psi else None
    Cth = np.zeros((len(y0), 3)); Hth = np.zeros((len(p0), 3))
    Gth = np.zeros((len(g0), 3), np.float32) if with_psi else None
    bad = 0

    def pair(xa, tha, xb, thb, h):
        out = []
        for x_, th_ in ((xa, tha), (xb, thb)):
            e = S.solve(x_, th_, psi_c)
            out.append((descr(env, e, gz), probes_of(env, e), np.asarray(e.psi(), float).ravel()))
        return [(a - b) / (2 * h) for a, b in zip(out[0], out[1])]

    for j in range(n):
        xa, xb = xc.copy(), xc.copy()
        xa[j] += dI[j]; xb[j] -= dI[j]
        try:
            c, h_, g_ = pair(xa, thc, xb, thc, dI[j])
            Cx[:, j], Hx[:, j] = c, h_
            if with_psi:
                Gx[:, j] = g_
        except Exception:  # noqa: BLE001
            bad += 1
    for j in range(3):
        ta, tb = thc.copy(), thc.copy()
        ta[j] += dth[j]; tb[j] -= dth[j]
        try:
            c, h_, g_ = pair(xc, ta, xc, tb, dth[j])
            Cth[:, j], Hth[:, j] = c, h_
            if with_psi:
                Gth[:, j] = g_
        except Exception:  # noqa: BLE001
            bad += 1
    Cx = np.where(np.isfinite(Cx), Cx, 0.0); Cth = np.where(np.isfinite(Cth), Cth, 0.0)
    return dict(y0=y0, p0=p0, g0=g0.astype(np.float32), Cx=Cx, Hx=Hx, Gx=Gx, Cth=Cth, Hth=Hth, Gth=Gth,
                dI=dI, dth=dth, bad=bad, psi_c=psi_c)


def signed_distances(sep, pts):
    """Signed distance of each target point to the closed contour: + when the point is outside it."""
    import numpy as np
    from matplotlib.path import Path as MplPath
    from tokagym import metrics as M
    d = M.point_polyline_distance(pts, sep)
    inside = MplPath(sep).contains_points(pts)
    return np.where(inside, -d, d)


def record(S, eq, k, tag):
    """Everything worth knowing about a solved static equilibrium, against the targets of step k."""
    import numpy as np
    import common as lab
    from tokagym import cases as C
    env = S.env
    t = k * C.DT
    pts, xpts_t, ip_t = env.targets_at(t)
    gaps_t, zx_t = env.gap_targets_at(t)
    gz = env.gap_height_at(t)
    sep = C.boundary_contour(eq)
    ok = len(sep) > 2
    rho = lab.ray_radii(sep) if ok else np.full(64, np.nan)
    d = signed_distances(sep, pts) if ok else np.full(32, np.nan)
    xr = xpts_t if len(xpts_t) else np.zeros((0, 2))
    xp = lab.xpoints_near(eq, xr) if len(xr) else np.full((2, 2), np.nan)
    if len(xp) < 2:
        xp = np.vstack([xp, np.full((2 - len(xp), 2), np.nan)])
    psi_x = np.full(2, np.nan)
    xall = np.asarray(eq.xpt)
    for i in range(2):
        if xall.size and np.all(np.isfinite(xp[i])):
            j = int(np.argmin(np.linalg.norm(xall[:, :2] - xp[i], axis=1)))
            psi_x[i] = xall[j, 2]
    rows = []
    for z in GAP_ROWS:
        rows += list(env._gaps(eq, z))
    rin, rout = env._gaps(eq, gz)
    opt = np.asarray(eq.opt)[0, :3]
    return dict(
        probes=probes_of(env, eq), I=np.asarray(S.st.vessel_currents_vec[:12], float).copy(),
        ip=float(eq._current), psi=np.asarray(eq.psi(), np.float32).ravel(),
        psi_a=float(opt[2]), psi_b=float(eq._profiles.psi_bndry), axis=opt[:2].astype(float),
        xp=xp.ravel().astype(float), psi_x=psi_x, rho=rho, d=d, rows=np.asarray(rows, float),
        zcur=float(eq.Zcurrent()), rcur=float(eq.Rcurrent()), k=k, tag=tag,
        rms=float(np.sqrt(np.mean(d ** 2))) if ok else np.nan,
        rin_e=float(rin - gaps_t[0]), rout_e=float(rout - gaps_t[1]),
        zx_e=float(xp[0, 1] - zx_t) if zx_t is not None else 0.0,
        limiter=float(bool(eq._profiles.flag_limiter)))


def l0_rollout(plant_file, spec, over=None):
    """Closed loop on the linear plant: states, profile parameters and descriptors per step."""
    import numpy as np
    import linenv
    import linroll
    env = linenv.LinEnv(plant_file, over=over)
    ctl = linroll.make_ctl(spec)
    ctl.reset(-env.vmax, env.vmax)
    obs = env.reset()
    X, TH, ok = [env.x.copy()], [env.th.copy()], [True]
    done = False
    while not done:
        obs, done, d = env.step(ctl.act(obs))
        X.append(env.x.copy()); TH.append(env.th.copy())
        ok.append(d["shape_rms"] < 0.08 and abs(d["Zcur"] - env.zcur_t[min(env.k, env.T_full)]) < 0.06)
    return np.array(X), np.array(TH), np.array(ok), env.summary()


def save_plant(f, env, info, obs, st, lin, x0, th0, rz, t_reset, t0, extra=None):
    import numpy as np
    from tokagym import cases as C
    ls = st.linearised_sol
    n = ls.Mmatrix.shape[0]
    B = np.zeros((n, 12)); B[:-1] = ls.Pm1Rm1[:, :12]
    T = env.horizon
    tgt = np.zeros((T + 1, 72)); gaps_t = np.zeros((T + 1, 2)); zx_t = np.full(T + 1, np.nan)
    gapz = np.zeros(T + 1); zcur_t = np.zeros(T + 1)
    for k in range(T + 1):
        t = k * C.DT
        pts, xpts, ip_t = env.targets_at(t)
        xp = np.zeros((2, 2)); flags = np.zeros(2)
        xp[: len(xpts)] = xpts; flags[: len(xpts)] = 1.0
        tgt[k] = np.concatenate([pts.ravel(), xp.ravel(), flags, [ip_t], [t / (T * C.DT)]])
        g, zx = env.gap_targets_at(t)
        gaps_t[k] = g; zx_t[k] = np.nan if zx is None else zx
        gapz[k] = env.gap_height_at(t); zcur_t[k] = env.vertical_target_at(t)
    d = env.case.disturbance
    meta = {k: info[k] for k in ("profile_constraint", "handover_steps", "supply_delay_steps", "growth_rate",
                                 "dead_channels", "plasma_resistivity", "passive_scale", "drift", "crashes",
                                 "profile_params", "controllability_redraws") if k in info}
    meta.update(case=env.case.name, seed=int(info.get("_seed", -1)), horizon=T, steady_start=int(env.steady_state_start()),
                dist_time=d.time, dist_paxis_scale=d.paxis_scale, dist_alpha_scale=getattr(d, "alpha_scale", 1.0),
                rz={k: v for k, v in rz.items() if not isinstance(v, dict)} if isinstance(rz, dict) else str(rz),
                profile_param=st.profiles_param, fd_failures=int(lin["bad"]), t_reset=t_reset,
                t_total=time.monotonic() - t0, reference_axis=[float(v) for v in env.reference_axis],
                tau=np.real(np.atleast_1d(ls.instability_timescale)).tolist(), fd="central")
    if extra:
        meta.update(extra)
    np.savez(f, M=ls.Mmatrix, B=B, Fth=np.asarray(ls.forcing_pars_matrix), x0=x0, y0=lin["y0"], p0=lin["p0"],
             I0=x0[:12], Cx=lin["Cx"], Hx=lin["Hx"], Cth=lin["Cth"], Hth=lin["Hth"], th0=th0, dI=lin["dI"],
             dth=lin["dth"], norm=float(st.plasma_norm_factor), obs0=obs, tgt=tgt, gaps_t=gaps_t, zx_t=zx_t,
             gapz=gapz, zcur_t=zcur_t, probe_scale=env.probe_scale, probe_offset=env._probe_offset, dead=env._dead,
             flux_drift=env._flux_drift, probe_noise=env._probe_noise, supply_offset=env._supply_offset,
             vmax=env.vmax, ilim=np.asarray(env.ilim, float),
             L=np.asarray(env.tokamak.coil_self_ind[:12, :12]), R=np.asarray(env.tokamak.coil_resist[:12]),
             meta=json.dumps(meta, default=float))
    return tgt, gaps_t, zx_t, gapz, zcur_t


def polish(S, lin, x, th, k, psi_guess, iters=8, log=None):
    """Quasi-Newton on the shaping coils and P6 with true outputs: min RMS^2 + Rin^2 + Rout^2 + Zx^2 (+ Zcur)."""
    import numpy as np
    from tokagym import cases as C
    env = S.env
    t = k * C.DT
    pts, xpts_t, _ = env.targets_at(t)
    zc_t = env.vertical_target_at(t)
    gz = env.gap_height_at(t)
    # Jacobian rows from the x0 linearisation: rho at the target angles (normal component), gaps, lower X height, Zcur
    dd = pts - np.array([0.95, 0.0])
    ang = np.arctan2(dd[:, 1], dd[:, 0])
    xx = (ang + np.pi) / (2 * np.pi) * 64
    f = np.floor(xx); i0 = f.astype(int) % 64; i1 = (i0 + 1) % 64; w = xx - f
    import linenv
    cos = linenv.ray_cos(pts)
    Cx = lin["Cx"]
    cols = list(range(1, 12))
    Jd = -((1 - w)[:, None] * Cx[i0] + w[:, None] * Cx[i1])[:, cols] * cos[:, None]   # d = target - boundary
    Jg = Cx[70:72][:, cols]
    Jz = Cx[65:66][:, cols]
    Jc = Cx[74:75][:, cols]
    has_x = len(xpts_t) > 0
    W = np.concatenate([np.full(32, 1 / 32), [1.0, 1.0], [1.0 if has_x else 0.0], [4.0]])
    J = np.vstack([Jd, Jg, Jz, Jc])
    sc = np.abs(np.asarray(env.ilim, float)).max(1)[cols]
    A = J * sc
    H = A.T @ (W[:, None] * A)
    K = np.linalg.solve(H + 1e-6 * np.trace(H) / len(cols) * np.eye(len(cols)), A.T * W) * sc[:, None]
    best = None
    hist = []
    recs = []
    for it in range(iters + 1):
        try:
            eq = S.solve(x, th, psi_guess)
        except Exception:  # noqa: BLE001
            break
        psi_guess = np.copy(eq.plasma_psi)
        r = record(S, eq, k, 3)
        recs.append((r, x.copy(), th.copy()))
        res = np.concatenate([r["d"], [r["rin_e"], r["rout_e"]], [r["zx_e"] if has_x else 0.0], [r["zcur"] - zc_t]])
        if not np.all(np.isfinite(res)):
            break
        cost = float(res @ (W * res))
        hist.append([r["rms"], r["rin_e"], r["rout_e"], r["zx_e"], r["zcur"] - zc_t, cost])
        if best is None or cost < best[0]:
            best = (cost, x.copy(), psi_guess.copy(), r)
        elif cost > 1.5 * best[0]:
            break
        if it == iters:
            break
        x = x.copy()
        x[cols] -= 0.8 * (K @ res)
    return best, hist, recs


def _gen(a):
    import numpy as np
    import common as lab
    import roll
    from tokagym import cases as C
    case, seed, rz_name, over, out, spec, n_traj, n_rand, samples = a
    out = Path(out)
    fs = out / f"samples_{case}_{seed}.npz"
    fp = out / f"plant_{case}_{seed}.npz"
    if (fs.exists() or not samples) and fp.exists():
        return case, seed, "cached"
    t0 = time.monotonic()
    try:
        rz = roll.load_rz(rz_name, over)
        env = lab.TokamakMagneticEnv(case, randomization=rz, solver="nonlinear")
        obs, info = env.reset(seed=seed)
        info["_seed"] = seed
        t_reset = time.monotonic() - t0
        st = env.stepping
        S = Static(env)
        rng = np.random.default_rng([seed, 31337])
        x0 = np.asarray(st.currents_vec, float).copy()
        th0 = S.theta_of(st.profiles1)
        gz0 = env.gap_height_at(0.0)
        psi0 = np.copy(st.eq1.plasma_psi)
        d0 = env._descriptors()
        desc0 = {k: float(d0[k]) for k in ("shape_rms", "rin_error", "rout_error", "zx_error", "ip_error_rel")}
        lin0 = linearise(S, x0, th0, gz0, psi0, with_psi=False)
        save_plant(fp, env, info, obs, st, lin0, x0, th0, rz, t_reset, t0, {"desc0": desc0})
        t_lin0 = time.monotonic() - t0
        if not samples:
            S.restore()
            return case, seed, f"ok plant only reset={t_reset:.0f}s total={time.monotonic() - t0:.0f}s bad={lin0['bad']}"
        # ---- closed loop on the linear plant
        X, TH, okk, summ = l0_rollout(fp, spec)
        T = env.horizon
        s0 = int(env.steady_state_start())
        recs, xs, ths = [], [], []
        n_fail = 0

        def add(x, th, k, tag, guess):
            nonlocal n_fail
            try:
                eq = S.solve(x, th, guess)
                r = record(S, eq, k, tag)
                recs.append(r); xs.append(x.copy()); ths.append(th.copy())
                return np.copy(eq.plasma_psi)
            except Exception:  # noqa: BLE001
                n_fail += 1
                return guess

        imax = np.abs(np.asarray(env.ilim, float)).max(1)
        sig_act = 0.02 * imax
        sig_act[0] = 0.01 * imax[0]; sig_act[11] = 0.012 * imax[11]

        def perturb(x, th, s=1.0):
            x = x.copy(); th = th.copy()
            x[:12] += rng.normal(0, 1, 12) * sig_act * s
            x[12:-1] *= 1.0 + 0.5 * s * rng.normal(0, 1, len(x) - 13)
            x[-1] *= 1.0 + 0.015 * s * rng.normal()
            th[2] *= float(np.exp(0.12 * s * rng.normal()))
            th[0] += 0.05 * s * rng.normal(); th[1] = max(0.2, th[1] + 0.07 * s * rng.normal())
            return x, th

        # ---- trajectory samples in time order (warm starts follow the motion)
        valid = np.flatnonzero(okk[: len(X)])
        last_ok = int(valid[-1]) if len(valid) else 0
        ks = np.unique(np.round(np.linspace(0, min(last_ok, len(X) - 1), n_traj)).astype(int))
        guess = psi0
        for i, k in enumerate(ks):
            if not okk[k]:
                continue
            guess = add(X[k], TH[k], int(k), 0, guess)          # the linear plant's own state
            if i % 2 == 1:
                xp_, thp_ = perturb(X[k], TH[k])
                add(xp_, thp_, int(k), 1, guess)
        t_traj = time.monotonic() - t0
        # ---- polish: best static state for the final target at the mid-steady profile
        kT = T
        k_mid = (s0 + T) // 2
        if summ["kept"] and okk[s0:].all():
            xs_ = X[s0:].mean(0)
        else:
            xs_ = X[min(last_ok, len(X) - 1)].copy()
        th_mid = TH[min(k_mid, len(TH) - 1)].copy()
        # profile at mid-steady without the transient crash dips: drift (and the case disturbance) only
        import linenv
        le = linenv.LinEnv(fp)
        le.meta["crashes"] = []
        th_star, _ = le._profile_target(k_mid * C.DT)
        ip_t = env.targets_at(kT * C.DT)[2]
        xs_[-1] = ip_t / st.plasma_norm_factor
        best, hist, precs = polish(S, lin0, xs_, th_star, kT, guess)
        for r, x_, th_ in precs:
            recs.append(r); xs.append(x_); ths.append(th_)
        feas = None
        linT = None
        if best is not None:
            _, x_star, psi_star, r_star = best
            feas = {"rms": r_star["rms"], "rin": r_star["rin_e"], "rout": r_star["rout_e"], "zx": r_star["zx_e"],
                    "iters": len(hist), "hist": hist, "I": x_star[:12].tolist(),
                    "margin": float(np.min(np.minimum(x_star[:12] - env.ilim[:, 0], env.ilim[:, 1] - x_star[:12]) / imax))}
            gzT = env.gap_height_at(kT * C.DT)
            linT = linearise(S, x_star, th_star, gzT, psi_star, with_psi=True)
            np.savez(out / f"plantT_{case}_{seed}.npz", xs=x_star, ths=th_star, y0=linT["y0"], p0=linT["p0"], g0=linT["g0"],
                     Cx=linT["Cx"], Hx=linT["Hx"], Gx=linT["Gx"], Cth=linT["Cth"], Hth=linT["Hth"], Gth=linT["Gth"],
                     gz=gzT, bad=linT["bad"], feas=json.dumps(feas, default=float))
            # ---- random states around x*
            for i in range(n_rand):
                s = 1.0 if i % 3 else 2.0
                xp_, thp_ = perturb(x_star, th_star, s)
                if i % 4 == 0:      # other profile states of the episode (crash dips, drift range)
                    j = int(rng.integers(0, len(TH)))
                    thp_ = TH[j].copy()
                add(xp_, thp_, kT, 2, psi_star)
        S.restore()
        if not recs:
            return case, seed, "ERROR no samples"
        keys = [k for k in recs[0] if k not in ("k", "tag")]
        arr = {k: np.array([r[k] for r in recs]) for k in keys}
        arr["psi"] = arr["psi"].astype(np.float32)
        meta = {"case": case, "seed": seed, "feas": feas, "l0": {k: summ[k] for k in ("kept", "success", "shape_rms", "rin_error", "rout_error", "zx_error", "termination")},
                "n_fail": n_fail, "n_solves": S.n_solves, "t_reset": t_reset, "t_lin0": t_lin0, "t_traj": t_traj,
                "t_total": time.monotonic() - t0, "desc0": desc0, "profile_constraint": info["profile_constraint"],
                "pname": S.pname, "norm": float(st.plasma_norm_factor)}
        np.savez(fs, k=np.array([r["k"] for r in recs]), tag=np.array([r["tag"] for r in recs]),
                 x=np.array(xs), th=np.array(ths), probe_scale=env.probe_scale, meta=json.dumps(meta, default=float), **arr)
        fz = "-" if feas is None else f"rms={100 * feas['rms']:.2f} in={100 * feas['rin']:+.2f} out={100 * feas['rout']:+.2f} zx={100 * feas['zx']:+.2f} it={feas['iters']}"
        return case, seed, (f"ok n={len(recs)} fail={n_fail} l0={'S' if summ['success'] else ('k' if summ['kept'] else 'L')} "
                            f"feas[{fz}] reset={t_reset:.0f}s lin0={t_lin0:.0f}s traj={t_traj:.0f}s total={time.monotonic() - t0:.0f}s")
    except Exception as e:  # noqa: BLE001
        import traceback
        return case, seed, "ERROR " + repr(e)[:200] + traceback.format_exc()[-1200:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rz", default="sg1")
    ap.add_argument("--over", default=None)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--seeds", default="9101-9120")
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--ctl", default=DEFAULT_CTL)
    ap.add_argument("--n-traj", type=int, default=120)
    ap.add_argument("--n-rand", type=int, default=150)
    ap.add_argument("--no-samples", action="store_true")
    a = ap.parse_args()
    import roll
    cases = a.cases or roll.ALL_CASES
    lo, hi = map(int, a.seeds.split("-"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    over = json.loads(a.over) if a.over else None
    jobs = [(c, s, a.rz, over, a.out, a.ctl, a.n_traj, a.n_rand, not a.no_samples) for s in range(lo, hi + 1) for c in cases]
    with mp.get_context("fork").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_gen, jobs):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
