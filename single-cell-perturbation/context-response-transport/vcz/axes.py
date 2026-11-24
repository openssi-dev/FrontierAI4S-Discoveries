#!/usr/bin/env python3
"""Principal axes of the cell-to-cell variation of the basal cells of the context to be predicted."""
from __future__ import annotations

import torch


def basal_axes(xlog: torch.Tensor, k: int, iters: int = 6, over: int = 30, seed: int = 0) -> torch.Tensor:
    """xlog: cells x genes, log1p(CP10k).  Returns genes x k (orthonormal columns, by decreasing variance):
    the top-k principal axes of the gene-centred matrix.  Seeded subspace iteration (deterministic on a given
    device), centring applied implicitly so no second copy of the matrix is made."""
    x = xlog.float()
    n, G = x.shape
    q = int(min(k + over, G, n))
    mean = x.mean(0, keepdim=True)
    gen = torch.Generator(device="cpu"); gen.manual_seed(int(seed))
    Q = torch.randn((G, q), generator=gen).to(x.device)

    def mm(M):        # centred matrix times M
        return x @ M - mean @ M

    def mtm(Y):       # centred matrix transposed times Y
        return x.T @ Y - mean.T @ Y.sum(0, keepdim=True)

    for _ in range(int(iters)):
        Q, _ = torch.linalg.qr(mtm(mm(Q)))
    B = mm(Q)
    _, _, Wt = torch.linalg.svd(B, full_matrices=False)
    return (Q @ Wt.T)[:, :int(min(k, q))].contiguous()
