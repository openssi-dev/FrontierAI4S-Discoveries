"""Reset the plant for many (case, seed) draws and save FreeGSNKE's linearised circuit model plus setup draws.

python extract_lin.py --out DIR --rz sg1 --cases mastu_diverted_hold ... --seeds 9101-9140 [--workers 60]
Saves lin_CASE_SEED.npz: M, B (M x' + x = B V; x = 12 active currents, vessel modes, Ip/norm), dRZdI (2 x n),
tau (instability time scale), all_timescales, delay, ip, L (12x12), R (12), obs0, clean0, truth0, info json.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/baseline/shape_vc")
sys.path.insert(0, str(HERE))


def _extract(a):
    import numpy as np
    import common as lab
    import roll
    case, seed, rz, over, out = a
    f = Path(out) / f"lin_{case}_{seed}.npz"
    if f.exists():
        return case, seed, "cached"
    try:
        env = lab.TokamakMagneticEnv(case, randomization=roll.load_rz(rz, over), solver="nonlinear")
        obs, info = env.reset(seed=seed)
        st = env.stepping
        ls = st.linearised_sol
        B = np.zeros((ls.Mmatrix.shape[0], 12))
        B[:-1] = ls.Pm1Rm1[:, :12]
        lh = st.limiter_handler
        eq = st.eq1
        one = lh.Iy_from_jtor(np.ones_like(eq.Z))
        zy = lh.Iy_from_jtor(eq.Z) / one
        ry = lh.Iy_from_jtor(eq.R) / one
        Iy = st.Iy
        ipy = Iy.sum()
        z0 = (Iy * zy).sum() / ipy
        r0 = (Iy * ry).sum() / ipy
        Cz = ((zy - z0) @ st.dIydI) / ipy
        Cr = ((ry - r0) @ st.dIydI) / ipy
        tr = lab.truth(env)
        inf = {k: info[k] for k in ("profile_constraint", "handover_steps", "supply_delay_steps", "growth_rate",
                                    "dead_channels", "plasma_resistivity", "passive_scale", "drift", "crashes",
                                    "profile_params") if k in info}
        np.savez(f, M=ls.Mmatrix, B=B, dRZdI=np.vstack([Cr, Cz]), tau=np.real(ls.instability_timescale),
                 all_timescales=np.asarray(ls.all_timescales), delay=info["supply_delay_steps"],
                 ip=env._plasma_current(), probe_scale=env.probe_scale,
                 L=np.asarray(env.tokamak.coil_self_ind[:12, :12]), R=np.asarray(env.tokamak.coil_resist[:12]),
                 obs0=obs, clean0=lab.clean_probes(env), rho0=tr["rho"], xlow0=tr["xlow"], xup0=tr["xup"],
                 zcur0=tr["zcur"], rcur0=tr["rcur"], I0=env._coil_currents(), x0=np.asarray(st.currents_vec),
                 norm=float(st.plasma_norm_factor), info=json.dumps(inf, default=float))
        return case, seed, f"tau={float(np.real(ls.instability_timescale)):.4f} delay={info['supply_delay_steps']} gr={info['growth_rate']}"
    except Exception as e:  # noqa: BLE001
        import traceback
        return case, seed, "ERROR " + repr(e)[:200] + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rz", default="sg1")
    ap.add_argument("--over", default=None)
    ap.add_argument("--cases", nargs="*", default=["mastu_diverted_hold", "mastu_high_ip_hold", "mastu_p4_shape_hold"])
    ap.add_argument("--seeds", default="9101-9120")
    ap.add_argument("--workers", type=int, default=60)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    over = json.loads(a.over) if a.over else None
    jobs = [(c, s, a.rz, over, a.out) for s in range(lo, hi + 1) for c in a.cases]
    with mp.get_context("fork").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_extract, jobs):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
