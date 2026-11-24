#!/usr/bin/env python3
"""Inference pipeline: basal.h5ad + requests.jsonl -> predictions.h5ad."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .model import Model
from .render import Renderer


def load_requests(inp: Path) -> list[dict]:
    return [json.loads(l) for l in (Path(inp) / "requests.jsonl").read_text().splitlines() if l.strip()]


def sample_cells(n_obs: int, request: dict) -> np.ndarray:
    rng = np.random.default_rng(int(request.get("seed", 0)))
    n = int(request["n_cells"])
    return rng.choice(n_obs, size=n, replace=n_obs < n)


class RowStack:
    """[v15.1] The CSR output, assembled in place.  Rendered blocks are copied into arrays that are allocated once
    (sized from the sparsity of the basal cells; enlarged if that guess is too small), so the host memory peaks at
    one copy of the output; a list of blocks stacked at the end needs two, and three with a dtype conversion.
    csr() returns the arrays scipy.sparse.vstack would return for the same blocks."""

    def __init__(self, n_rows: int, n_cols: int, nnz_guess: int):
        self.shape = (int(n_rows), int(n_cols))
        self.cap = max(int(nnz_guess), 1)
        self.data = np.empty(self.cap, dtype=np.float32)
        self.indices = np.empty(self.cap, dtype=np.int32)          # column numbers; widened by csr() if nnz needs it
        self.indptr = np.zeros(self.shape[0] + 1, dtype=np.int64)
        self.r = self.k = 0

    def add(self, b) -> None:
        m, n = int(b.nnz), int(b.shape[0])
        if self.r + n > self.shape[0] or b.shape[1] != self.shape[1]:
            raise ValueError("block does not fit the announced output shape")
        if self.k + m > self.cap:                                   # the guess was too small: enlarge by a quarter
            cap = max(self.k + m, self.cap + self.cap // 4 + 1)
            for name in ("data", "indices"):
                old = getattr(self, name)
                new = np.empty(cap, dtype=old.dtype)
                new[:self.k] = old[:self.k]
                setattr(self, name, new)
                del old
            self.cap = cap
        self.data[self.k:self.k + m] = b.data[:m]
        self.indices[self.k:self.k + m] = b.indices[:m]
        self.indptr[self.r + 1:self.r + 1 + n] = b.indptr[1:n + 1].astype(np.int64) + self.k
        self.r += n
        self.k += m

    def csr(self):
        from scipy import sparse
        if self.r != self.shape[0]:
            raise ValueError(f"{self.r} rows written, {self.shape[0]} announced")
        it = sparse.get_index_dtype(maxval=max(self.k, self.shape[1]))
        return sparse.csr_matrix((self.data[:self.k], self.indices[:self.k].astype(it, copy=False),
                                  self.indptr.astype(it, copy=False)), shape=self.shape)


def write_predictions(res, path: Path, log=print) -> str:
    """[v15.2] Write predictions.h5ad.  An output whose CSR arrays exceed VCZ_COMPRESS_ABOVE_GIB (default 12; the
    contract allows 16) is written with the HDF5 filters byte-shuffle + gzip level 1: loss-free (a reader gets the
    same bits), about half the size, about 13 s per GiB.  Anything that goes wrong on that path falls back to the
    plain write.  Returns the name of the path taken."""
    import anndata as ad

    X = res.X
    gib = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 2 ** 30
    try:
        lim = float(os.environ.get("VCZ_COMPRESS_ABOVE_GIB", "12"))
    except ValueError:
        lim = 12.0
    if gib > lim:
        try:
            t = time.time()
            ad.io.write_h5ad(path, res, compression="gzip", compression_opts=1, shuffle=True)
            log(f"[vcz] output guard: {gib:.2f} GiB of arrays > {lim:g} GiB, written with byte-shuffle + gzip 1 "
                f"({os.path.getsize(path) / 2 ** 30:.2f} GiB on disk, {time.time() - t:.0f}s)")
            return "shuffle+gzip1"
        except Exception as e:  # noqa: BLE001  - never worse than the plain write
            log(f"[vcz] output guard: compressed write failed ({type(e).__name__}: {str(e)[:200]}); writing uncompressed")
            try:
                Path(path).unlink()
            except OSError:
                pass
    res.write_h5ad(path)
    return "plain"


def run(input_root: str, output_root: str, model_dir: str, overrides: dict | None = None, log=print) -> None:
    import anndata as ad
    import pandas as pd
    from scipy import sparse

    t0 = time.time()
    # [v15.1] wall-clock guard: requests are rendered in full for full_s seconds, counted from the start of infer.sh
    # (VCZ_T0; includes a failed first attempt); after that the rest is written as unperturbed basal cells.
    try:
        lead = t0 - float(os.environ.get("VCZ_T0") or t0)                     # seconds used before this process started
        full_s = float(os.environ.get("VCZ_FULL_RENDER_SECONDS") or 2700.0)
    except ValueError:
        lead, full_s = 0.0, 2700.0
    if not 0.0 <= lead < 86400.0:
        lead = 0.0
    if not full_s >= 0.0:
        full_s = 2700.0
    clock0 = time.monotonic() - lead                                           # a clock that cannot jump
    inp, out = Path(input_root), Path(output_root)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    basal = ad.read_h5ad(inp / "basal.h5ad")
    requests = load_requests(inp)
    X = sparse.csr_matrix(basal.X, dtype=np.float32)
    counts = torch.tensor(X.toarray(), device=dev)
    R = Renderer(counts)
    totals = R.totals.to(torch.float64).clamp(min=1.0)
    model = Model(model_dir, overrides)
    axes = None
    if int(model.cfg.get("ax_k", 0)) > 0:           # research switch, off in the shipped configuration
        from .axes import basal_axes
        axes = basal_axes(torch.log1p(counts * (1e4 / totals.to(torch.float32))[:, None]), int(model.cfg["ax_k"])).cpu().numpy()
    sd = None
    if model.cfg.get("post_add"):                   # sd of log1p(CP10k) of every gene over the basal cells
        sd = torch.log1p(counts.to(torch.float64) * (1e4 / totals)[:, None]).std(0).cpu().numpy()
    del counts
    genes = [str(g) for g in basal.var_names]
    ens = [str(e) for e in basal.var["ensembl_id"]] if "ensembl_id" in basal.var.columns else None
    detect = (R.nnz.double() / R.nb).cpu().numpy()
    depth = float(totals.mean())                    # mean library size of the basal cells (UMI per cell on this panel)
    model.bind(genes, ens, R.mu.double().cpu().numpy(), detect=detect, n_basal=R.nb, axes=axes, depth=depth, sd=sd)
    targets = [str(r["perturbation"]["target"]) for r in requests]
    S = model.set_request_list(targets)             # the requests are predicted in parts; the list is one
    known = sum(any(g in t.tidx for t in model.tables.values()) for g in targets)
    log(f"[vcz] context: {basal.n_obs} basal cells x {len(genes)} genes, {len(requests)} requests, device {dev}; "
        f"requests whose target is in a training table: {known}; mean library {depth:.0f} UMI, log offset {model.off_new:.4f} "
        f"(tables: {' '.join(f'{c} {v:.4f}' for c, v in model.off_train.items())}); mean strength ramp of the request list "
        f"{S:.3f} -> push {model.post_add_scale(targets):.3f} steps; setup {time.time() - t0:.1f}s")
    rcfg = model.cfg.get("render", {})
    col = {}
    for j, g in enumerate(genes):
        col.setdefault(g, j)                        # column of a gene on this panel ([v14] the target's own column)
    mu = R.mu
    ids, tg = [], []
    n_out = sum(int(r["n_cells"]) for r in requests)                           # [v15.1] rows of the output
    rows = RowStack(n_out, len(genes), int(1.02 * X.nnz / max(X.shape[0], 1) * n_out) + 4096)
    gen = torch.Generator(device=dev)
    CH = 128                                                                   # requests predicted at a time
    pred, p0, late = None, 0, 0
    for i, r in enumerate(requests):
        cells = sample_cells(basal.n_obs, r)
        if late or time.monotonic() - clock0 > full_s:                         # [v15.1] out of time: no effect
            b = X[cells]
            b.data = np.clip(np.nan_to_num(b.data, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
            rows.add(sparse.csr_matrix(b, dtype=np.float32))
            ids += [r["request_id"]] * len(cells); tg += [targets[i]] * len(cells)
            late += 1
            continue
        if pred is None or i >= p0 + CH:
            p0 = i
            pred = model.predict(targets[p0:p0 + CH])
        idx = torch.as_tensor(cells, device=dev)
        gen.manual_seed(int(r.get("seed", 0)) % (2 ** 31))
        d = torch.as_tensor(pred["delta"][i - p0], device=dev)
        tie = None if pred["tie"] is None else torch.as_tensor(pred["tie"][i - p0], device=dev)
        extra = {}
        if pred.get("scale_shift") is not None:                               # [v12] the part of a push that the tails carry
            extra["scale_shift"] = torch.as_tensor(pred["scale_shift"][i - p0], device=dev)
        if pred.get("offset_phi") is not None and float(pred["offset_phi"][i - p0]) > 0:
            extra["common_offset"] = (float(pred["offset_phi"][i - p0]), float(pred["offset_tau"]))
        x = R.render(idx, mu + d, generator=gen, tie_lfc=tie, target_col=col.get(targets[i]), **rcfg, **extra)  # CP10k scale
        x = x.to(torch.float64) * (totals[idx] / 1e4)[:, None]                 # back to the count scale
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        rows.add(sparse.csr_matrix(x.to(torch.float32).cpu().numpy()))
        ids += [r["request_id"]] * idx.numel(); tg += [targets[i]] * idx.numel()
        if (i + 1) % 100 == 0:
            log(f"[vcz] rendered {i + 1}/{len(requests)} requests, {time.time() - t0:.1f}s")
    if late:
        log(f"[vcz] time guard: {late} of {len(requests)} requests written as unperturbed basal cells "
            f"(full rendering stopped {full_s:.0f}s after the start)")
    Xp = rows.csr()
    obs = pd.DataFrame({"request_id": ids, "target_gene": tg}, index=[f"p{i}" for i in range(len(ids))])
    res = ad.AnnData(X=Xp, obs=obs, var=pd.DataFrame(index=basal.var_names.astype(str)))
    out.mkdir(parents=True, exist_ok=True)
    write_predictions(res, out / "predictions.h5ad", log)                      # [v15.2] compressed above 12 GiB
    log(f"[vcz] wrote {res.shape} nnz={Xp.nnz} in {time.time() - t0:.1f}s")
