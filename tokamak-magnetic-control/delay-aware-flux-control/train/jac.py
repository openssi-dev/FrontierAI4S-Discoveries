"""Static response of the scored geometry to the coil currents and Ip, per plant, from the flux linearisation
at the polished state (plantT_*.npz of gen_static.py), through the evaluator's geometry (geo1.py).

Rows (N_ROW = 41): q[32] boundary displacement along the outward normal at the target points (= -d),
Rin, Rout, Rx_l, Zx_l, Rx_u, Zx_u, dl = psi_N(lower X) - 1, du = psi_N(upper X) - 1, Zcur.
Columns (13): 12 coil currents [per A], Ip [per A].

python lab/jac.py --data runs/st1 --out models/jac_st1.npz
"""
import argparse
import glob
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo1  # noqa: E402

N_ROW = 41
H_COIL, H_IP = 2.0, 500.0


def rows_of(r):
    """Row vector of the controlled quantities from a geo1 result (NaN where an X-point is missing)."""
    out = np.full(N_ROW - 1, np.nan)
    if not r["ok"]:
        return out
    out[:32] = -r["d"]
    out[32], out[33] = r["rin"], r["rout"]
    dpsi = r["psi_b"] - r["psi_a"]
    if r["xl"][3]:
        out[34], out[35] = r["xl"][0], r["xl"][1]
        out[38] = (r["xl"][2] - r["psi_b"]) / dpsi
    if r["xu"][3]:
        out[36], out[37] = r["xu"][0], r["xu"][1]
        out[39] = (r["xu"][2] - r["psi_b"]) / dpsi
    return out


def plant_jac(fT):
    T = np.load(fT, allow_pickle=True)
    P = np.load(fT.replace("plantT_", "plant_"), allow_pickle=True)
    feas = json.loads(str(T["feas"]))
    tg = P["tgt"][-1]
    norm = float(P["norm"])
    gg = geo1.GridGeo()
    gg.set_targets(tg[:64].reshape(32, 2), tg[64:68].reshape(2, 2), tg[68:70], P["gapz"][-1], P["gaps_t"][-1])
    g0 = T["g0"].astype(float)
    Gx = T["Gx"].astype(float)
    base = rows_of(gg.eval(g0))
    J = np.full((N_ROW, 13), np.nan)
    cols = list(range(12)) + [Gx.shape[1] - 1]
    for c, j in enumerate(cols):
        h = H_COIL if c < 12 else H_IP / norm
        a = rows_of(gg.eval(g0 + h * Gx[:, j])); b = rows_of(gg.eval(g0 - h * Gx[:, j]))
        J[:N_ROW - 1, c] = (a - b) / (2 * (H_COIL if c < 12 else H_IP))
        J[N_ROW - 1, c] = T["Cx"][74, j] / (1.0 if c < 12 else norm)
    gg.eval(g0)
    m = re.search(r"plantT_(.+)_(\d+)\.npz", fT)
    return {"case": m.group(1), "seed": int(m.group(2)), "J": J, "base": base, "feas": feas, "tgt": tg,
            "xs": T["xs"], "ip": float(T["xs"][-1] * norm), "gaps_t": P["gaps_t"][-1], "zx_t": float(P["zx_t"][-1]),
            "zcur": float(T["y0"][74]), "gapz": float(P["gapz"][-1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/st1")
    ap.add_argument("--out", default="models/jac_st1.npz")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/plantT_*.npz"))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(plant_jac, files, chunksize=4)
    np.savez(a.out, case=np.array([r["case"] for r in res]), seed=np.array([r["seed"] for r in res]),
             J=np.array([r["J"] for r in res]), base=np.array([r["base"] for r in res]),
             tgt=np.array([r["tgt"] for r in res]), xs=np.array([r["xs"][:12] for r in res]),
             ip=np.array([r["ip"] for r in res]), gaps_t=np.array([r["gaps_t"] for r in res]),
             zx_t=np.array([r["zx_t"] for r in res]), zcur=np.array([r["zcur"] for r in res]),
             gapz=np.array([r["gapz"] for r in res]),
             feas_rms=np.array([r["feas"]["rms"] for r in res]), margin=np.array([r["feas"]["margin"] for r in res]))
    print(f"{len(res)} plants -> {a.out}")


if __name__ == "__main__":
    main()
