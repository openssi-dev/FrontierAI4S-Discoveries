#!/usr/bin/env python3
"""Pseudo-index targets at the PREVIOUS discharge (training partition only).

All but 41 of the 68,175 training patients have a stay before the index stay in the visible history
(for all but 74 of them it is their first stay). Truncating the history at the end of that stay (in
src/prep.py: its last recorded event) gives a second, earlier prediction point whose "future" is known: the index
stay's diagnoses (visible events) followed by the ordinary post-index labels. This yields
time-to-first-record targets in the same 262-disease space:

  T_j = gap to the index admission             if j is newly recorded at the index stay
      = gap to index discharge + event_days_j  if j is first recorded after the index stay
      = censored                               otherwise

Diagnoses of ICD-9-coded index stays are raw ICD-9 codes when their category mapping is ambiguous;
they are mapped to candidate scored categories with `cache/icd9_ambig_map.json` (reverse-engineered
from the training `ambiguous_prior` flags). Codes with several candidate categories give unknown
(masked) cells instead of positives.

Output cache/train/pseudo.npz: y [N,D,13] uint8, mask [N,D,13] uint8 (bit 1: determined by the
index stay / the gap before it, bit 2: determined by post-index labels), death_y, death_mask, has.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# research tree (caches, teacher targets, logs); NDP_ROOT replays the pipeline in another directory
ROOT = Path(os.environ.get("NDP_ROOT", "/workspace/research"))
HORIZONS = np.asarray(tuple(range(30, 361, 30)) + (365,), np.float32)


def code_matrix(dx: dict, n: int, diseases: list[str], amb_map: dict, role: int):
    """(any[n,D], certain[n,D]) for diagnosis codes of the given stay role."""
    col = {d: j for j, d in enumerate(diseases)}
    sel = dx["role"] == role
    si, code = dx["si"][sel], dx["code"][sel]
    any_ = np.zeros((n, len(diseases)), bool)
    cert = np.zeros((n, len(diseases)), bool)
    ucodes, inv = np.unique(code, return_inverse=True)
    for u, c in enumerate(ucodes):
        if c.startswith("ICD9:"):
            cand = [col[d] for d in amb_map.get(c, []) if d in col]
            sure = len(cand) == 1
        else:
            cand = [col[c[:3]]] if c[:3] in col else []
            sure = True
        if not cand:
            continue
        rows = si[inv == u]
        for j in cand:
            any_[rows, j] = True
            if sure:
                cert[rows, j] = True
    return any_, cert


def main(horizons=HORIZONS, out_name: str = "pseudo.npz"):
    HORIZONS = np.asarray(horizons, np.float32)
    cache = ROOT / "cache/train"
    diseases = json.loads(Path("/workspace/data/manifest.json").read_text())["scored_diseases"]
    amb_map = json.loads((ROOT / "cache/icd9_ambig_map.json").read_text())
    dx = dict(np.load(cache / "dx_roles.npz"))
    s = dict(np.load(cache / "samples.npz"))
    L = np.load(cache / "labels.npz")
    n, D = len(s["age"]), len(diseases)
    hist1_any, _ = code_matrix(dx, n, diseases, amb_map, 1)
    new2_any, new2_cert = code_matrix(dx, n, diseases, amb_map, 2)
    other_any, _ = code_matrix(dx, n, diseases, amb_map, 3)
    has = ~np.isnan(s["dis1"]) & ~np.isnan(s["dis2"])
    g_adm = np.clip(np.nan_to_num(s["dis1"] - s["adm2"], nan=0.0), 0, None)     # end of the earlier stay -> index admission
    g2 = np.clip(np.nan_to_num(s["dis1"] - s["dis2"], nan=0.0), 0, None)        # end of the earlier stay -> index discharge
    atrisk1 = ~hist1_any & ~other_any
    pos2 = new2_cert & atrisk1
    unc2 = new2_any & ~new2_cert & atrisk1
    rest = atrisk1 & ~new2_any
    ev = L["event_days"]; obs = L["obs_dx"][:, None]; dd = L["death_days"][:, None]
    real_ok = L["risk_set"] & ~L["ambiguous_prior"]
    ev_ok = ~np.isnan(ev) & (ev >= 0) & (ev <= obs) & (np.isnan(dd) | (ev <= dd))
    y = np.zeros((n, D, len(HORIZONS)), np.uint8)
    m = np.zeros((n, D, len(HORIZONS)), np.uint8)
    for k, h in enumerate(HORIZONS):
        before = (h < g_adm)[:, None]                       # no admission yet: certain negative
        hp = (h - g2)[:, None]                              # horizon relative to the real cutoff
        m[:, :, k] |= (atrisk1 & before).astype(np.uint8)
        y[:, :, k] |= (pos2 & ~before).astype(np.uint8)
        m[:, :, k] |= (pos2 & ~before).astype(np.uint8)
        in_stay = rest & ~before & (hp < 0)                 # during the index stay, nothing new recorded
        m[:, :, k] |= in_stay.astype(np.uint8)
        post = rest & ~before & (hp >= 0) & real_ok
        rpos = post & ev_ok & (ev <= hp)
        rvalid = post & (rpos | (obs >= hp) | (~np.isnan(dd) & (dd >= 0) & (dd <= hp) & (dd <= obs)))
        y[:, :, k] |= rpos.astype(np.uint8)
        m[:, :, k] |= (rvalid.astype(np.uint8) << 1)
    y[~has] = 0; m[~has] = 0
    dobs = L["obs_death"]; ddays = L["death_days"]
    dy = (~np.isnan(ddays)[:, None] & ((g2 + np.nan_to_num(ddays, nan=1e9))[:, None] <= HORIZONS[None])).astype(np.uint8)
    dm = (dy.astype(bool) | ((g2 + dobs)[:, None] >= HORIZONS[None])).astype(np.uint8)
    dy[~has] = 0; dm[~has] = 0
    np.savez(cache / out_name, y=y, mask=m, death_y=dy, death_mask=dm, has=has, horizons=HORIZONS)
    if out_name != "pseudo.npz":
        print(out_name, "positives per horizon", (y.astype(bool) & (m > 0)).sum((0, 1)).tolist())
        return
    # summary
    era10 = s["era10"]
    print("pseudo samples", int(has.sum()), "gap median", float(np.median(g_adm[has])),
          "share gap<=365", float((g_adm[has] <= 365).mean()))
    print(f"{'dis':5s} {'real10 pos':>10s} {'ps pos (era10)':>14s} {'ps pos (era9)':>14s} {'unc2':>6s} {'valid365 pre':>12s} {'valid365 post':>13s}")
    for c in ["I50", "I48", "I21", "I63", "I26", "I82", "E11", "N18", "N17", "A41", "J18", "J96", "K72", "F03", "J44", "C78", "C79", "K74", "I61", "I71", "J84"]:
        j = diseases.index(c)
        rp = int((L["y"][era10, j, -1] & L["mask"][era10, j, -1]).sum())
        print(f"{c:5s} {rp:10d} {int(y[era10, j, -1].sum()):14d} {int(y[~era10, j, -1].sum()):14d} {int(unc2[:, j].sum()):6d} "
              f"{int((m[:, j, -1] & 1).sum()):12d} {int((m[:, j, -1] >> 1).sum()):13d}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--late", default=None, help="comma-separated extra horizons (days) -> pseudo_late.npz")
    a = ap.parse_args()
    if a.late:
        main([float(x) for x in a.late.split(",")], "pseudo_late.npz")
    else:
        main()
