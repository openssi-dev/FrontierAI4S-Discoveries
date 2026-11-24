"""Shared preprocessing, conditioning, model step and rollout. Used identically by training, validation and inference.

Everything the network sees is derived from the context frames and the case metadata:
  * frames are instance-normalized per channel with the spatial mean / std of the last context frame
    (sigma_eff = sqrt(var + 1e-7), the same epsilon as the metric),
  * a conditioning vector holds the standardized constants, dt, extent, boundary types, time index, grid size and
    per-channel statistics, and a dataset embedding (index 0 = unknown dataset) is added to it.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from pdenet import PDENet, pos_features

EPS = 1e-7
DATASETS = ["<unk>", "ape2d/burgers", "ape2d/decay_turb", "ape2d/diff", "ape2d/fisher", "ape2d/gs_alpha", "ape2d/gs_beta",
            "ape2d/gs_delta", "ape2d/gs_epsilon", "ape2d/gs_gamma", "ape2d/gs_iota", "ape2d/gs_kappa", "ape2d/gs_theta",
            "ape2d/kdv", "ape2d/kolm_flow", "ape2d/ks", "ape2d/sh", "pdearena/navier_stokes_2d", "well/active_matter",
            "well/turbulent_radiative_layer_2D"]
DS_ID = {n: i for i, n in enumerate(DATASETS)}
CONSTS = ["Viscosity", "Viscosity X", "Viscosity Y", "Diffusivity", "Reactivity", "Critical Number", "Feed Rate",
          "Kill Rate", "Domain Extent", "tcool", "L", "zeta", "alpha", "buoyancy_y"]
BCS = ["periodic", "wall", "open"]
N_STATIC = 48
COND_IN = 128
HERE = os.path.dirname(os.path.abspath(__file__))


def _f(v):
    v = float(v)
    return math.copysign(math.log10(abs(v) + 1e-12), v) if v != 0 else 0.0


def compute_const_stats(index):
    """Mean / std of the transformed constants over the train pools (one entry per trajectory)."""
    vals = {c: [] for c in CONSTS}
    for e in index.values():
        if e["split"] != "train":
            continue
        for m in e["meta"]:
            for k, v in m["constants"].items():
                if k in vals and isinstance(v, (int, float)):
                    vals[k].append(_f(v))
    out = {}
    for c, v in vals.items():
        mu, sd = (float(np.mean(v)), float(np.std(v))) if v else (0.0, 1.0)
        out[c] = [mu, sd if sd > 1e-6 else 1.0]
    return out


def load_stats(path=None):
    return json.load(open(path or os.path.join(HERE, "stats.json")))


def periodic_axes(meta):
    bc = [str(b).lower() for b in meta.get("boundary_conditions", ["periodic"] * 4)]
    bc = (bc + ["periodic"] * 4)[:4]
    return (bc[0] == "periodic" and bc[1] == "periodic", bc[2] == "periodic" and bc[3] == "periodic")


def static_cond(meta, C, X, Y, stats):
    """Metadata part of the conditioning vector (numpy, N_STATIC). Slots 43, 44 (time) are filled per call."""
    v = np.zeros(N_STATIC, np.float32)
    consts = meta.get("constants", {}) or {}
    for i, c in enumerate(CONSTS):
        if c in consts:
            try:
                x = _f(consts[c])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(x):
                continue
            mu, sd = stats[c]
            v[i] = 1.0
            v[14 + i] = float(np.clip((x - mu) / sd, -5, 5))
    dt = float(meta.get("dt", 1.0) or 1.0)
    v[28] = np.clip(math.log10(abs(dt) + 1e-12) / 2, -5, 5) if math.isfinite(dt) else 0.0
    ext = list(meta.get("domain_extent", [1.0, 1.0])) + [1.0, 1.0]
    for j in range(2):
        e = float(ext[j])
        v[29 + j] = np.clip(math.log10(abs(e) + 1e-12) / 2, -5, 5) if math.isfinite(e) else 0.0
    bc = [str(b).lower() for b in meta.get("boundary_conditions", ["periodic"] * 4)]
    for s in range(min(4, len(bc))):
        if bc[s] in BCS:
            v[31 + 3 * s + BCS.index(bc[s])] = 1.0
    v[45] = min(C, 24) / 12.0
    v[46] = X / 256.0
    v[47] = Y / 256.0
    return v


def make_cond(static, t0, mu, sig, mu0, sig0, cmax):
    """static (B, N_STATIC); t0 (B,) index of the first predicted frame; mu, sig, mu0, sig0: (B, C) spatial stats of
    the last / first context frame. Returns (B, COND_IN)."""
    B, C = mu.shape
    out = torch.zeros(B, COND_IN, device=mu.device, dtype=torch.float32)
    out[:, :N_STATIC] = static
    t = t0.float().clamp(max=48)
    out[:, 43] = t / 32.0
    out[:, 44] = torch.log2(1 + t) / 5.0
    out[:, 48:48 + C] = 1.0
    out[:, 60:60 + C] = torch.log10(sig) / 4.0
    out[:, 72:72 + C] = torch.asinh(mu / sig) / 3.0
    out[:, 84:84 + C] = torch.sign(mu) * torch.log10(1 + mu.abs())
    out[:, 96:96 + C] = (torch.log(sig / sig0)).clamp(-6, 6) / 2.0
    out[:, 108:108 + C] = torch.asinh((mu - mu0) / sig) / 3.0
    return out


def model_step(model, ctx, ds, static, t0, pos, per, amp=True, aux=False):
    """One network call. ctx: (B, 4, C, X, Y) physical fp32. Returns normalized prediction (B, n_out, C, X, Y) and the
    normalization (mu, sig) of shape (B, 1, C, 1, 1): physical prediction = mu + sig * y."""
    B, T, C, X, Y = ctx.shape
    cmax = model.cmax
    last, first = ctx[:, -1], ctx[:, 0]
    mu = last.mean(dim=(-2, -1))
    sig = torch.sqrt(last.var(dim=(-2, -1)) + EPS)
    mu0 = first.mean(dim=(-2, -1))
    sig0 = torch.sqrt(first.var(dim=(-2, -1)) + EPS)
    xn = (ctx - mu[:, None, :, None, None]) / sig[:, None, :, None, None]
    if C < cmax:
        xn = F.pad(xn, (0, 0, 0, 0, 0, cmax - C))
    cond = make_cond(static, t0, mu.detach(), sig.detach(), mu0.detach(), sig0.detach(), cmax)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and ctx.is_cuda):
        y = model(xn, ds, cond, pos, per, nch=C, aux=aux)
    if aux:                                   # also the displacement fields (B, n_out, C, 2, X, Y) and normalized last frame
        y, fl = y
        return y[:, :, :C].float(), mu[:, None, :, None, None], sig[:, None, :, None, None], fl, xn[:, -1, :C]
    return y[:, :, :C].float(), mu[:, None, :, None, None], sig[:, None, :, None, None]


def vrmse_terms(y, tgt_n, eps_n):
    """y, tgt_n: (B, n, C, X, Y) in normalized units; eps_n: (B, 1, C) = EPS / sig^2. Returns VRMSE (B, n, C)."""
    mse = ((y - tgt_n) ** 2).mean(dim=(-2, -1))
    var = tgt_n.var(dim=(-2, -1))
    return torch.sqrt(mse / (var + eps_n) + 1e-12)


@torch.no_grad()
def rollout(model, ctx, K, ds, static, pos, per, t_first=4, amp=True, stride=None, first=None):
    """Block-autoregressive rollout. ctx (B, 4, C, X, Y) physical -> (B, K, C, X, Y) physical. Every call predicts
    n_out frames; the first `stride` (default: the model's training stride) are kept and fed back. `stride` may be a
    sequence: one entry per call, the last entry repeats. `first`: weights that make the first call (the one that
    sees only true frames) in place of `model`; the same rule for every case."""
    preds, n, t0 = [], 0, t_first
    B = ctx.shape[0]
    stride = stride or getattr(model, "stride", 0) or model.n_out
    sched = list(stride) if isinstance(stride, (list, tuple)) else [stride]
    while n < K:
        tt = torch.full((B,), t0, device=ctx.device)
        y, mu, sig = model_step(first if (first is not None and not preds) else model, ctx, ds, static, tt, pos, per, amp)
        p = (mu + sig * y)[:, :int(sched[min(len(preds), len(sched) - 1)])]
        bad = ~torch.isfinite(p).all(dim=(-2, -1), keepdim=True)          # (B, n_out, C, 1, 1)
        if bad.any():
            p = torch.where(bad, ctx[:, -1:].expand_as(p), p)
        preds.append(p)
        ctx = torch.cat([ctx, p], dim=1)[:, -ctx.shape[1]:]
        n += p.shape[1]
        t0 += p.shape[1]
    return torch.cat(preds, dim=1)[:, :K]


def build_model(cfg):
    return PDENet(**cfg)


if __name__ == "__main__":
    idx = json.load(open("/home/ubuntu/cache/index.json"))
    st = compute_const_stats(idx)
    json.dump(st, open(os.path.join(HERE, "stats.json"), "w"), indent=1)
    print(st)
