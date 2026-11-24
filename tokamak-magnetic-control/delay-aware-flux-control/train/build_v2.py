"""Assemble the model file of controller v2 from the fitted pieces.

python lab/build_v2.py --fm models/fm1.npz --jac models/jac_st1.npz --rank 48 --out models/v2_r48.npz
  flux map      rank-r factor form of the ridge regression signals -> psi on the grid (+ Zcur*Ip, psi_axis ...)
  Jacobians     group means of the per-plant static responses (train seeds only), Ip-normalised
  target map    affine map observed target descriptor -> (Rin_t, Rout_t, gap height, target Zcur)
  machine       coil resistances, inductances, limits (reference model.npz)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fluxmap  # noqa: E402

GROUPS = [("div", ["mastu_diverted_hold", "mastu_pressure_drop", "mastu_high_ip_hold", "mastu_ip_ramp"]),
          ("p4", ["mastu_p4_shape_hold"]), ("vshift", ["mastu_vertical_shift"]), ("seq", ["mastu_sequence"])]
IP_REF = 620e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", default="models/fm1.npz")
    ap.add_argument("--jac", default="models/jac_st1.npz")
    ap.add_argument("--tgt", default="models/tgtmap.npz")
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--min-seed", type=int, default=9101)
    ap.add_argument("--max-feas", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stacked", default=None, help="raw moments of fluxmap2.py: handover-calibrated map")
    ap.add_argument("--f-offset", type=float, default=0.05)
    ap.add_argument("--f-noise", type=float, default=0.02)
    ap.add_argument("--f-drift", type=float, default=0.01)
    ap.add_argument("--f-cur", type=float, default=40.0)
    ap.add_argument("--f-cur0", type=float, default=40.0)
    a = ap.parse_args()
    if a.stacked:
        import fluxmap2
        M = fluxmap2.whiten(dict(np.load(a.stacked)), offset=a.f_offset, noise=a.f_noise, drift=a.f_drift,
                            cur=a.f_cur, cur0=a.f_cur0)
    else:
        M = dict(np.load(a.fm))
    C = fluxmap.compress(M, a.rank)
    out = {"F": C["F"].astype(np.float32), "V": C["V"].astype(np.float32), "mu_x": C["mu_x"], "sn": C["sn"],
           "mu_y": C["mu_y"], "rank": a.rank}
    j = np.load(a.jac)
    case, J, ip, seed = j["case"], j["J"], j["ip"], j["seed"]
    ok = np.isfinite(J).all((1, 2)) & (j["feas_rms"] < a.max_feas) & (seed >= a.min_seed)
    gJ, gp, gn = [], [], []
    for name, cases in GROUPS:
        m = ok & np.isin(case, cases)
        Jn = J[m] * (ip[m] / IP_REF)[:, None, None]          # responses scale as 1 / Ip
        gJ.append(Jn.mean(0)); gp.append(j["tgt"][m][0, :64]); gn.append(int(m.sum()))
        print(f"group {name}: {gn[-1]} plants")
    out.update(G_J=np.array(gJ), G_pts=np.array(gp), ip_ref=IP_REF)
    out["TW"] = np.load(a.tgt)["W"]
    m = np.load("/workspace/baseline/shape_vc/package/model.npz")
    out.update(R=m["R"], L=m["L"], lim=m["lim"], vmax=m["vmax"])
    np.savez(a.out, **out)
    n = sum(int(np.asarray(out[k]).size) for k in ("F", "V", "mu_x", "sn", "mu_y", "G_J", "G_pts", "TW"))
    print(f"{a.out}: rank {a.rank}, learned parameters {n}")


if __name__ == "__main__":
    main()
