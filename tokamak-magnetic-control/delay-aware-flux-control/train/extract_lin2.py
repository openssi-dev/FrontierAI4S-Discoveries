"""Per-plant linear surrogate extraction: FreeGSNKE's linearised circuit model plus finite-difference output maps.

python extract_lin2.py --out DIR --rz sg1 [--over JSON] [--cases ...] --seeds 9101-9140 [--workers 100]

After env.reset(seed) (randomized plant, post-handover state x0) one perturbed static GS solve per state
direction (12 active currents, vessel modes, Ip) and per profile parameter (alpha_m, alpha_n, paxis|betap)
gives d(descriptors)/dx, d(probes)/dx and the same with respect to the profile parameters.
Saved plant_CASE_SEED.npz (see keys below) is everything linenv.LinEnv needs.

Descriptor vector (78): rho[0:64] on the rays from CENTER, lower X (R,Z) 64:66, upper X 66:68,
gaps (Rin, Rout) at heights gz-0.1, gz, gz+0.1 -> 68:74, Zcur 74, Rcur 75, axis (R, Z) 76:78.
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


def _extract(a):
    import numpy as np
    import common as lab
    import roll
    from tokagym import cases as C
    case, seed, rz_name, over, out = a
    f = Path(out) / f"plant_{case}_{seed}.npz"
    if f.exists():
        return case, seed, "cached"
    t0 = time.monotonic()
    try:
        rz = roll.load_rz(rz_name, over)
        env = lab.TokamakMagneticEnv(case, randomization=rz, solver="nonlinear")
        obs, info = env.reset(seed=seed)
        t_reset = time.monotonic() - t0
        st = env.stepping
        ls = st.linearised_sol
        n = ls.Mmatrix.shape[0]
        B = np.zeros((n, 12))
        B[:-1] = ls.Pm1Rm1[:, :12]
        x0 = np.asarray(st.currents_vec, float).copy()
        gz = env.gap_height_at(0.0)
        y0 = descr(env, st.eq1, gz)
        p0 = probes_of(env, st.eq1)
        I0 = env._coil_currents().copy()
        d0 = env._descriptors()
        desc0 = {k: float(d0[k]) for k in ("shape_rms", "rin_error", "rout_error", "zx_error", "ip_error_rel",
                                           "xpoint_error", "Rin", "Rout", "Zx", "Zcur", "R_axis", "Z_axis")}
        # --- finite differences around the post-handover state
        dI = np.asarray(st.final_dI_record, float).copy()
        Cx = np.zeros((len(y0), n)); Hx = np.zeros((len(p0), n))
        bad = 0
        for j in range(n):
            st._reset_linearization_solve_state()
            xj = x0.copy(); xj[j] += dI[j]
            try:
                st.assign_currents_solve_GS(xj, 1e-8)
                Cx[:, j] = (descr(env, st.eq2, gz) - y0) / dI[j]
                Hx[:, j] = (probes_of(env, st.eq2) - p0) / dI[j]
            except Exception:  # noqa: BLE001
                bad += 1
        pname = st.profiles_param
        th0 = np.array([st.profiles1.alpha_m, st.profiles1.alpha_n, getattr(st.profiles1, pname)], float)
        dth = np.asarray(st.final_dtheta_record, float).copy()
        Cth = np.zeros((len(y0), 3)); Hth = np.zeros((len(p0), 3))
        for j, par in enumerate(("alpha_m", "alpha_n", pname)):
            st._reset_linearization_solve_state()
            setattr(st.profiles2, par, th0[j] + dth[j])
            try:
                st.assign_currents_solve_GS(x0, 1e-8)
                Cth[:, j] = (descr(env, st.eq2, gz) - y0) / dth[j]
                Hth[:, j] = (probes_of(env, st.eq2) - p0) / dth[j]
            except Exception:  # noqa: BLE001
                bad += 1
        st._reset_linearization_solve_state()
        st.assign_currents(x0, profiles=st.profiles1, eq=st.eq1)
        Cx = np.where(np.isfinite(Cx), Cx, 0.0); Cth = np.where(np.isfinite(Cth), Cth, 0.0)
        # --- episode schedule (targets as the observation presents them)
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
        meta.update(case=case, seed=seed, horizon=T, steady_start=int(env.steady_state_start()),
                    dist_time=d.time, dist_paxis_scale=d.paxis_scale, dist_alpha_scale=getattr(d, "alpha_scale", 1.0),
                    rz={k: v for k, v in rz.items() if not isinstance(v, dict)} if isinstance(rz, dict) else str(rz),
                    profile_param=pname, fd_failures=bad, desc0=desc0, t_reset=t_reset, t_total=time.monotonic() - t0,
                    reference_axis=[float(v) for v in env.reference_axis],
                    tau=np.real(np.atleast_1d(ls.instability_timescale)).tolist())
        np.savez(f, M=ls.Mmatrix, B=B, Fth=np.asarray(ls.forcing_pars_matrix), x0=x0, y0=y0, p0=p0, I0=I0,
                 Cx=Cx, Hx=Hx, Cth=Cth, Hth=Hth, th0=th0, dI=dI, dth=dth, norm=float(st.plasma_norm_factor),
                 obs0=obs, tgt=tgt, gaps_t=gaps_t, zx_t=zx_t, gapz=gapz, zcur_t=zcur_t,
                 probe_scale=env.probe_scale, probe_offset=env._probe_offset, dead=env._dead,
                 flux_drift=env._flux_drift, probe_noise=env._probe_noise, supply_offset=env._supply_offset,
                 vmax=env.vmax, ilim=np.asarray(env.ilim, float),
                 L=np.asarray(env.tokamak.coil_self_ind[:12, :12]), R=np.asarray(env.tokamak.coil_resist[:12]),
                 meta=json.dumps(meta, default=float))
        return case, seed, f"ok n={n} bad={bad} reset={t_reset:.0f}s total={time.monotonic() - t0:.0f}s"
    except Exception as e:  # noqa: BLE001
        import traceback
        return case, seed, "ERROR " + repr(e)[:200] + traceback.format_exc()[-800:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rz", default="sg1")
    ap.add_argument("--over", default=None)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--seeds", default="9101-9120")
    ap.add_argument("--workers", type=int, default=60)
    a = ap.parse_args()
    import roll
    cases = a.cases or roll.ALL_CASES
    lo, hi = map(int, a.seeds.split("-"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    over = json.loads(a.over) if a.over else None
    jobs = [(c, s, a.rz, over, a.out) for s in range(lo, hi + 1) for c in cases]
    with mp.get_context("fork").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_extract, jobs):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
