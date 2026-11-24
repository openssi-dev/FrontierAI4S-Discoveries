#!/usr/bin/env python3
"""Inference entry for the pde-surrogate-rollout/v1 contract: python3 predict.py INPUT_DIR OUTPUT_DIR

Every case is predicted by the same uniform ensemble. A member is a PDENet with fixed weights and a fixed schedule of
frames fed back per call; each member rolls out the context and its images under the symmetry operations of the
case's equation family (reflections, transposition, periodic shifts; table in sym.py, the one used for training
augmentation), the predictions are mapped back and everything is averaged with equal weights. The case metadata only
enters through the conditioning vector, the boundary-aware padding and the symmetry table. No file other than the
case inputs and this package is read; parameters are fixed.
"""
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import DS_ID, build_model, periodic_axes, rollout, static_cond  # noqa: E402
from pdenet import pos_features  # noqa: E402
from sym import transform, variant  # noqa: E402

MULT = 16
# Speed guard: REF_CASES reference cases must fit into BUDGET_S seconds. The held-out case list (1085 cases + 320 cases
# of 96 steps; counts and step numbers from split.json) costs as much as 1830 reference cases (measured per dataset,
# EXPERIMENTS.md E74b); 2000 leaves a margin, and 3 of the 4 hours are budgeted.
REF_CASES, BUDGET_S = 2000, 10800.0


def _s(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.shape == ():
        return _s(v.item())
    return str(v)


def read_case(path):
    with h5py.File(path, "r") as f:
        x = np.asarray(f["input"][()], dtype=np.float32)
        a = dict(f.attrs)
    meta = {}
    try:
        c = a.get("constants", "{}")
        meta["constants"] = json.loads(_s(c)) if not isinstance(c, dict) else c
        if not isinstance(meta["constants"], dict):
            meta["constants"] = {}
    except Exception:
        meta["constants"] = {}
    try:
        meta["dt"] = float(np.asarray(a.get("dt", 1.0)).reshape(-1)[0])
    except Exception:
        meta["dt"] = 1.0
    try:
        meta["domain_extent"] = [float(v) for v in np.asarray(a.get("domain_extent", [1.0, 1.0])).reshape(-1)]
    except Exception:
        meta["domain_extent"] = [1.0, 1.0]
    try:
        meta["boundary_conditions"] = [_s(v) for v in np.asarray(a.get("boundary_conditions", ["periodic"] * 4)).reshape(-1)]
    except Exception:
        meta["boundary_conditions"] = ["periodic"] * 4
    meta["dataset"] = _s(a["dataset"]) if "dataset" in a else None
    return x, meta


class Padded(torch.nn.Module):
    """Fallback for grids whose sides are not multiples of 16: extend (wrap on periodic axes, replicate otherwise),
    run the network, crop."""

    def __init__(self, net):
        super().__init__()
        self.net, self.cmax, self.n_pos, self.n_out = net, net.cmax, net.n_pos, net.n_out
        self.stride = getattr(net, "stride", net.n_out)
        self.aug_extra = getattr(net, "aug_extra", None)      # symmetry operations this member was trained with (sym.spec_for)

    def forward(self, x, ds, cond, pos, per, nch=0, aux=False):
        B, T, C, X, Y = x.shape
        px, py = (-X) % MULT, (-Y) % MULT
        if px == 0 and py == 0:
            return self.net(x, ds, cond, pos, per, nch=nch)
        h = x.reshape(B, T * C, X, Y)
        if px:
            h = F.pad(h, (0, 0, 0, px), mode="circular" if per[0] else "replicate")
        if py:
            h = F.pad(h, (0, py, 0, 0), mode="circular" if per[1] else "replicate")
        pos2 = pos_features(X + px, Y + py, per, self.n_pos, x.device)
        y = self.net(h.reshape(B, T, C, X + px, Y + py), ds, cond, pos2, per, nch=nch)
        return y[..., :X, :Y]


def case_variants(variants, dataset, C, X, Y, cmax, extra=None):
    """Distinct symmetry variants of one case with their multiplicities: [(ops, shift, spec, weight)]. Operations that
    are not symmetries of the case's dataset are dropped, so different variants can coincide (computed once)."""
    out = {}
    for bits, r in variants:
        ops, sh, spec = variant(dataset, bits, r, X, Y, extra) if C <= cmax else ((), (0, 0), {})
        key = (ops, sh)
        out[key] = (ops, sh, spec, (out[key][3] if key in out else 0) + 1)
    return list(out.values())


@torch.no_grad()
def predict_case(members, variants, x, meta, K, dataset, stats, device):
    """x: (T_in, C, X, Y) float32 numpy -> (K, C, X, Y) float32 numpy. members: [(model, schedule, first)]; variants:
    [(bits, shift index)]. Every member rolls out every symmetry variant of the context independently (variants as
    one batch); the predictions are mapped back and averaged with equal weights. `first` (or None): weights that
    make the member's first call, the one that sees only true frames (the same rule for every case)."""
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    T, C, X, Y = x.shape
    if T < 4:
        x = np.concatenate([np.repeat(x[:1], 4 - T, axis=0), x], axis=0)
    x = x[-4:]
    per = periodic_axes(meta)
    xt = torch.from_numpy(x).to(device)
    acc, wsum = None, 0.0
    for model, sched, first in members:
        vs = case_variants(variants, dataset, C, X, Y, model.cmax, getattr(model, "aug_extra", None))
        chunk = max(1, min(len(vs), int(8 * 65536 / (X * Y))))
        for tr in (False, True):                             # transposed variants: axes (and their periodicity) swap
            grp = [v for v in vs if ("transpose" in v[0]) == tr]
            per2 = (per[1], per[0]) if tr else per
            pos = pos_features(X, Y, per2, model.n_pos, device)
            for g0 in range(0, len(grp), chunk):
                g = grp[g0:g0 + chunk]
                xb = torch.stack([transform(xt, ops, sh, spec) for ops, sh, spec, _ in g]).contiguous()
                ds = torch.full((len(g),), DS_ID.get(dataset, 0), device=device, dtype=torch.long)
                outs = []
                for c0 in range(0, C, model.cmax):           # more channels than slots: process in groups
                    xc = xb[:, :, c0:c0 + model.cmax]
                    static = torch.from_numpy(static_cond(meta, xc.shape[2], X, Y, stats)).to(device)[None]
                    outs.append(rollout(model, xc, K, ds, static.expand(len(g), -1), pos, per2, stride=sched,
                                        first=first))
                pred = torch.cat(outs, dim=2).double()
                for k, (ops, sh, spec, w) in enumerate(g):
                    p = transform(pred[k], ops, sh, spec, inverse=True) * w
                    acc = p if acc is None else acc + p
                    wsum += w
    return (acc / wsum).float().cpu().numpy()


def speed_guard(members, variants, stats, device):
    """Keeps the run inside the wall-clock limit on slow hardware. The cost of one reference case (256 x 256, two
    fields, 26 steps, full symmetry group) is measured; while REF_CASES such cases would exceed BUDGET_S, the number
    of symmetry variants (then of members) is halved, for all cases alike. The decision depends on the hardware only,
    not on the cases; on an H100 the full ensemble needs about 60 % of the budget."""
    meta = {"constants": {}, "dt": 1.0, "domain_extent": [1.0, 1.0], "boundary_conditions": ["periodic"] * 4}
    x = (0.1 * torch.randn(4, 2, 256, 256, generator=torch.Generator().manual_seed(0))).numpy()
    nm, nv = len(members), len(variants)
    try:
        predict_case(members[:1], variants[:1], x, meta, 4, "ape2d/gs_alpha", stats, device)      # warm-up
        while True:
            dt = float("inf")
            for _ in range(2):                                # the faster of two runs: a hiccup must not cost variants
                t0 = time.time()
                predict_case(members[:nm], variants[:nv], x, meta, 26, "ape2d/gs_alpha", stats, device)
                if device == "cuda":
                    torch.cuda.synchronize()
                dt = min(dt, time.time() - t0)
                if dt * REF_CASES <= BUDGET_S:
                    break
            if dt * REF_CASES <= BUDGET_S or (nm, nv) == (1, 1):
                break
            nm, nv = (nm, (nv + 1) // 2) if nv > 1 else ((nm + 1) // 2, 1)
    except Exception as e:                                    # e.g. out of memory: smallest configuration
        print(f"[predict] speed check failed ({type(e).__name__}: {e})", file=sys.stderr)
        nm, nv = 1, 1
    if (nm, nv) != (len(members), len(variants)):
        print(f"[predict] slow hardware: using {nm} of {len(members)} members and {nv} of {len(variants)} symmetry "
              f"variants", file=sys.stderr)
    return members[:nm], variants[:nv]


def main(input_dir, output_dir):
    t0 = time.time()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(HERE / "model.pt", map_location="cpu", weights_only=False)
    nets = []
    for n in ck["nets"]:                                     # distinct weight sets
        net = build_model(n["cfg"])
        net.load_state_dict(n["ema"])
        nets.append(Padded(net).to(device).eval())
    # member = (weights, schedule of frames fed back per call[, weights of the first call]); variant = (symmetry
    # bits, shift index)
    members = [(nets[m[0]], [int(v) for v in (m[1] if isinstance(m[1], (list, tuple)) else [m[1]])],
                nets[m[2]] if len(m) > 2 and m[2] is not None else None) for m in ck["members"]]
    variants = [(int(b), int(r)) for b, r in ck.get("variants", [[0, 0]])]
    stats = ck["stats"]
    members, variants = speed_guard(members, variants, stats, device)
    inp, out = Path(input_dir), Path(output_dir)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    cases = json.loads((inp / "index.json").read_text())["cases"]
    n_fallback = 0
    for i, case in enumerate(cases):
        cid = case["case_id"]
        x, pred = None, None
        try:
            x, meta = read_case(inp / "cases" / f"{cid}.h5")
            K = int(case.get("n_steps_out", 0) or 0)
            dataset = case.get("dataset") or meta.get("dataset")
            try:
                pred = predict_case(members, variants, x, meta, K, dataset, stats, device)
            except torch.OutOfMemoryError:                    # very large grid: one member, no symmetry variants
                torch.cuda.empty_cache()
                pred = predict_case(members[:1], variants[:1], x, meta, K, dataset, stats, device)
            if pred.shape != (K,) + x.shape[1:] or not np.isfinite(pred).all():
                raise ValueError("bad prediction")
        except Exception as e:                                # never refuse a case: fall back to persistence
            n_fallback += 1
            print(f"[predict] case {cid}: fallback to persistence ({type(e).__name__}: {e})", file=sys.stderr)
            if x is None:
                continue
            K = int(case.get("n_steps_out", 1) or 1)
            last = np.nan_to_num(x[-1], nan=0.0, posinf=0.0, neginf=0.0)
            pred = np.repeat(last[None], K, axis=0)
        with h5py.File(out / "cases" / f"{cid}.h5", "w") as f:
            f.create_dataset("prediction", data=np.ascontiguousarray(pred, dtype=np.float32))
        if (i + 1) % 200 == 0:
            print(f"[predict] {i + 1}/{len(cases)} cases, {time.time() - t0:.0f}s", file=sys.stderr)
    print(f"wrote {len(cases)} predictions to {out} in {time.time() - t0:.0f}s ({n_fallback} fallbacks)")


if __name__ == "__main__":
    if sys.argv[1:2] in (["-h"], ["--help"]) or len(sys.argv) != 3:
        print(__doc__, file=sys.stdout if sys.argv[1:2] in (["-h"], ["--help"]) else sys.stderr)
        raise SystemExit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    main(sys.argv[1], sys.argv[2])
