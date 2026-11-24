"""Tensor dataset built from Wyckoff records."""
import pickle

import numpy as np
import torch

import tokens as T

HALF = 3  # neighbour bins on each side for smoothed targets


def build(recs, sigma_coord=0.75, sigma_lat=1.5, props=None):
    n = len(recs)
    toks = np.zeros((n, T.MAX_LEN), dtype=np.int64)
    types = np.full((n, T.MAX_LEN), T.T_NONE, dtype=np.int64)
    smooth = np.zeros((n, T.MAX_LEN), dtype=np.int64)
    sg = np.zeros(n, dtype=np.int64)
    length = np.zeros(n, dtype=np.int64)
    for i, rec in enumerate(recs):
        t, ty, sm = T.encode_record(rec)
        toks[i, : len(t)] = t
        types[i, : len(t)] = ty
        smooth[i, : len(t)] = sm
        sg[i] = rec["sg"]
        length[i] = len(t)
    out = dict(
        toks=torch.from_numpy(toks),
        types=torch.from_numpy(types),
        smooth=torch.from_numpy(smooth),
        sg=torch.from_numpy(sg),
        length=torch.from_numpy(length),
    )
    if props is not None:
        out["props"] = torch.tensor([props[rec["material_id"]] for rec in recs], dtype=torch.float32)
    return out


PROP_COLUMNS = ["formation_energy_per_atom", "band_gap", "e_above_hull"]


def load_props(csv_path):
    """material_id -> [formation energy per atom, band gap, e_above_hull] from an MP-20 split file."""
    import csv

    csv.field_size_limit(10**9)
    out = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            out[row["material_id"]] = [float(row[c]) for c in PROP_COLUMNS]
    return out


def soft_targets(toks, types, smooth, sigma_coord, sigma_lat):
    """Neighbour token ids and weights for Gaussian-smoothed numeric targets.

    Returns idx [B,N,2*HALF+1], w [B,N,2*HALF+1].
    """
    offs = torch.arange(-HALF, HALF + 1, device=toks.device)
    idx = toks[..., None] + offs
    w = torch.zeros(idx.shape, device=toks.device, dtype=torch.float32)
    w[..., HALF] = 1.0
    # coordinates: circular
    is_c = smooth == 1
    if is_c.any() and sigma_coord > 0:
        kc = torch.exp(-0.5 * (offs.float() / sigma_coord) ** 2)
        kc = kc / kc.sum()
        cidx = (toks[..., None] - T.C0 + offs) % T.K + T.C0
        idx = torch.where(is_c[..., None], cidx, idx)
        w = torch.where(is_c[..., None], kc.expand_as(w), w)
    is_l = smooth == 2
    if is_l.any() and sigma_lat > 0:
        kl = torch.exp(-0.5 * (offs.float() / sigma_lat) ** 2)
        lo = torch.where(types <= T.T_LC, T.L0, T.G0)
        hi = torch.where(types <= T.T_LC, T.L0 + T.NL, T.G0 + T.NA)
        valid = (idx >= lo[..., None]) & (idx < hi[..., None])
        wl = kl.expand_as(w) * valid
        wl = wl / wl.sum(-1, keepdim=True).clamp_min(1e-9)
        w = torch.where(is_l[..., None], wl, w)
    idx = idx.clamp(0, T.VOCAB - 1)
    return idx, w


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def jitter(toks, types, smooth, sigma_coord=0.0, sigma_len=0.0, sigma_scale=0.0):
    """Augmentation: shift free coordinate bins (circular) and free lattice-length bins.

    sigma_coord: std (bins) of independent noise per free coordinate
    sigma_len:   std (bins, 1 % each) of independent noise per free length
    sigma_scale: std (bins) of a per-structure isotropic scale shared by all free lengths
    """
    out = toks.clone()
    if sigma_coord > 0:
        is_c = smooth == 1
        d = torch.round(torch.randn(toks.shape, device=toks.device) * sigma_coord).long()
        shifted = (toks - T.C0 + d) % T.K + T.C0
        out = torch.where(is_c, shifted, out)
    if sigma_len > 0 or sigma_scale > 0:
        is_len = (smooth == 2) & (types >= T.T_LA) & (types <= T.T_LC)
        d = torch.randn(toks.shape, device=toks.device) * sigma_len
        d = d + torch.randn((toks.shape[0], 1), device=toks.device) * sigma_scale
        shifted = (toks + torch.round(d).long()).clamp(T.L0, T.L0 + T.NL - 1)
        out = torch.where(is_len, shifted, out)
    return out
