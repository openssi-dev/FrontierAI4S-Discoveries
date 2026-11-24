"""Mid-episode linearisation of an L1 episode.

Replays a recorded L1 episode with the recorded commanded voltages (same case / seed / randomization), logs the
open-loop growth rate of the solver's current linearisation whenever it changes (piecewise-linear mode re-linearises
when jtor moves by 5 %), and at each requested step K extracts the linear plant the solver is using
(M, B) plus finite-difference output maps (descriptors Cx, probes Hx) around the current state.

    python scratch/midlin.py REC.npz OUTDIR K [K ...]

Output OUTDIR/plant_CASE_SEED_kK.npz (keys as lab/extract_lin2.py, usable by lab/vlin.Plant(mt=False)) and
OUTDIR/growth_CASE_SEED.json ([step, growth 1/s, unstable-mode frequency]).
"""
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/baseline/shape_vc")
sys.path.insert(0, "/workspace/research/lab")
import numpy as np

DT = 5e-4


def growth(M):
    ev = np.linalg.eigvals(np.linalg.solve(M + DT * np.eye(M.shape[0]), M))
    i = int(np.argmax(np.abs(ev)))
    return float(np.log(abs(ev[i])) / DT), float(abs(np.angle(ev[i])) / (2 * np.pi * DT))


def main():
    import common as lab
    import roll
    import extract_lin2 as X
    rec = Path(sys.argv[1]); out = Path(sys.argv[2]); KS = sorted(int(k) for k in sys.argv[3:])
    out.mkdir(parents=True, exist_ok=True)
    name = rec.stem[4:]
    case, seed = name.rsplit("_", 1); seed = int(seed)
    cfg = json.loads((rec.parent / "config.json").read_text())
    d = np.load(rec, allow_pickle=True)
    V, OBS = d["v"], d["obs"]
    t0 = time.monotonic()
    env = lab.TokamakMagneticEnv(case, randomization=roll.load_rz(cfg["rz"], cfg.get("over")), solver="linear")
    obs, info = env.reset(seed=seed)
    st = env.stepping
    tr = []
    last = None
    for k in range(max(KS) + 1):
        ls = st.linearised_sol
        M = ls.Mmatrix
        key = (id(M), float(M[-1, -1]), float(M[0, -1]))
        if key != last:
            last = key
            g, f = growth(np.asarray(M, float))
            tr.append([k, g, f])
            print(f"step {k}: linearisation changed, open-loop growth {g:.0f} /s (f {f:.0f} Hz), obs mismatch "
                  f"{np.abs(obs - OBS[k]).max():.2e}, wall {time.monotonic() - t0:.0f}s", flush=True)
        if k in KS:
            n = M.shape[0]
            B = np.zeros((n, 12)); B[:-1] = ls.Pm1Rm1[:, :12]
            x0 = np.asarray(st.currents_vec, float).copy()
            gz = env.gap_height_at(env.t)
            y0 = X.descr(env, st.eq1, gz); p0 = X.probes_of(env, st.eq1)
            dI = np.asarray(st.final_dI_record, float).copy()
            Cx = np.zeros((len(y0), n)); Hx = np.zeros((len(p0), n)); bad = 0
            for j in range(n):
                st._reset_linearization_solve_state()
                xj = x0.copy(); xj[j] += dI[j]
                try:
                    st.assign_currents_solve_GS(xj, 1e-8)
                    Cx[:, j] = (X.descr(env, st.eq2, gz) - y0) / dI[j]
                    Hx[:, j] = (X.probes_of(env, st.eq2) - p0) / dI[j]
                except Exception:  # noqa: BLE001
                    bad += 1
            st._reset_linearization_solve_state()
            st.assign_currents(x0, profiles=st.profiles1, eq=st.eq1)
            Cx = np.where(np.isfinite(Cx), Cx, 0.0)
            g, f = growth(np.asarray(M, float))
            meta = {"case": case, "seed": seed, "step": k, "supply_delay_steps": int(info["supply_delay_steps"]),
                    "handover_steps": int(info["handover_steps"]), "growth": g, "fd_failures": bad,
                    "obs_mismatch": float(np.abs(obs - OBS[k]).max())}
            np.savez(out / f"plant_{case}_{seed}_k{k}.npz", M=np.asarray(M, float), B=B, x0=x0, y0=y0, p0=p0, Cx=Cx,
                     Hx=Hx, dI=dI, norm=float(st.plasma_norm_factor), dead=env._dead, obs=obs,
                     meta=json.dumps(meta, default=float))
            print(f"step {k}: plant saved (n {n}, fd failures {bad}, growth {g:.0f} /s), wall {time.monotonic() - t0:.0f}s",
                  flush=True)
        if k >= len(V):
            break
        obs, r, term, trunc, inf = env.step(np.clip(V[k], -env.vmax, env.vmax))
        if term or trunc:
            print("episode ended at", k, flush=True)
            break
    (out / f"growth_{case}_{seed}.json").write_text(json.dumps(tr))


if __name__ == "__main__":
    main()
