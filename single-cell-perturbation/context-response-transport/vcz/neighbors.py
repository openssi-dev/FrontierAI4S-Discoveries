#!/usr/bin/env python3
"""Functional neighbours of a gene that no training context perturbed.

Two similarities between a never-perturbed gene g and a perturbed gene h:
  go     IDF-weighted cosine of their GO term sets (very generic terms dropped)
  coreg  correlation, across the perturbations of a training context, of the two genes as *readouts*
         (columns g and h of the context's z-score table; the knockdown entry of h itself removed)
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import torch
from scipy import sparse


class GOSim:
    def __init__(self, path: Path, max_frac: float = 0.05):
        genes, terms, rows = {}, {}, set()
        with gzip.open(path, "rt") as f:
            next(f)
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 2:
                    continue
                rows.add((genes.setdefault(p[0], len(genes)), terms.setdefault(p[1], len(terms))))
        rows = np.array(sorted(rows), dtype=np.int64).reshape(-1, 2)
        df = np.bincount(rows[:, 1], minlength=len(terms))
        with np.errstate(divide="ignore"):
            idf = np.log(len(genes) / np.maximum(df, 1))
        idf[df > max_frac * len(genes)] = 0.0             # very generic terms carry nothing
        idf[df < 2] = 0.0
        keep = idf[rows[:, 1]] > 0
        M = sparse.csr_matrix((idf[rows[keep, 1]], (rows[keep, 0], rows[keep, 1])), shape=(len(genes), len(terms)))
        norm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
        self.M = sparse.diags(1.0 / np.maximum(norm, 1e-12)) @ M
        self.genes = genes

    def sim(self, q, d) -> np.ndarray:
        """(len(q), len(d)) cosine; 0 where a gene has no annotation."""
        def take(names):
            idx = np.array([self.genes.get(str(g), -1) for g in names], dtype=np.int64)
            A = self.M[np.maximum(idx, 0)]
            return sparse.diags((idx >= 0).astype(np.float64)) @ A
        return np.asarray((take(q) @ take(d).T).todense(), dtype=np.float32)


class Coreg:
    """Readout co-regulation in one training table."""

    def __init__(self, table, min_cells: int = 20, exclude=frozenset(), clip: float = 8.0, device=None):
        self.t = table
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        keep = (table.n_cells >= min_cells) & np.array([x not in exclude for x in table.targets])
        rows = np.flatnonzero(keep)
        d = torch.tensor(np.asarray(table.delta[rows], dtype=np.float32), device=dev)
        se = torch.tensor(table.ctrl_sd, device=dev)[None] * torch.sqrt(
            1.0 / torch.tensor(table.n_cells[rows], device=dev, dtype=torch.float32) + 1.0 / table.n_ctrl)[:, None]
        z = torch.nan_to_num(d / se.clamp(min=1e-6), nan=0.0, posinf=0.0, neginf=0.0).clamp_(-clip, clip)
        del d, se
        col = torch.tensor([table.gidx_sym.get(x, -1) for x in table.targets[rows]], device=dev)
        ok = col >= 0
        z[torch.nonzero(ok).squeeze(1), col[ok]] = 0.0     # the knockdown of the perturbed gene itself
        z -= z.mean(0, keepdim=True)
        z /= z.norm(dim=0, keepdim=True).clamp(min=1e-6)
        self.Z = z                                         # (targets, genes), unit columns
        self.dev = dev

    def sim(self, q, d) -> torch.Tensor:
        """(len(q), len(d)) correlation of readout columns; NaN where a gene is not in the table's panel."""
        qi = torch.tensor([self.t.gidx_sym.get(str(g), -1) for g in q], device=self.dev)
        di = torch.tensor([self.t.gidx_sym.get(str(g), -1) for g in d], device=self.dev)
        C = self.Z[:, qi.clamp(min=0)].T @ self.Z[:, di.clamp(min=0)]
        bad = (qi < 0)[:, None] | (di < 0)[None, :]
        return torch.where(bad, torch.full_like(C, float("nan")), C)


def strength_quantile(table, min_cells: int) -> np.ndarray:
    """Mid-rank quantile of the number of responding genes of each target within its context (NaN if too few cells)."""
    ok = table.n_cells >= min_cells
    v = np.asarray(table.nsig, dtype=np.float64)
    out = np.full(len(v), np.nan)
    o = np.sort(v[ok])
    out[ok] = (np.searchsorted(o, v[ok], side="left") + np.searchsorted(o, v[ok], side="right")) / 2 / max(len(o), 1)
    return out
