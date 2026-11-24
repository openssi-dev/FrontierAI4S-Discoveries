#!/usr/bin/env python3
"""Per-context response tables: the compact training view the model is built from.

One directory per training context:
  delta.npy   (T x G) float16   pseudobulk delta of log1p(CP10k) vs the context's controls
  meta.npz    targets, target_ensembl, genes, ensembl, n_cells, knockdown_frac, n_sig_genes_z,
              effect_l2_delta, ctrl_mean, ctrl_sd, ctrl_mean_counts, n_control_cells, chemistry
  lowrank.npz (optional) gidx, V, S: the dense part of the table, see build_lowrank
  screen_match.json (only for a context that merges several screens) what screen_matched_delta did
Control rows are dropped.  Nothing here depends on which other contexts are in the training set.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _mean_log_cp10k(X) -> np.ndarray:
    """Mean over the rows of a CSR count matrix of log1p(counts / row total * 1e4)."""
    from scipy import sparse

    X = sparse.csr_matrix(X, dtype=np.float64)
    tot = np.asarray(X.sum(1)).ravel()
    X.data = np.log1p(X.data / np.repeat(np.maximum(tot, 1e-12), np.diff(X.indptr)) * 1e4)
    return np.asarray(X.sum(0)).ravel() / max(X.shape[0], 1)


def screen_matched_delta(data: Path, ctx: str, pb, keep, delta: np.ndarray, log=print):
    """Rows of a context that merges several source screens, against screen-matched controls.

    The pseudobulk of such a context compares each target's mean over ALL its source cells with the mean of ALL
    control cells.  Control cells of two screens of the same line differ (K562: essential vs genome-wide screen,
    a shift b of norm 4.9 in log1p(CP10k) over the expressed genes - heat shock, haemoglobin, translation), and
    perturbed cells differ by the same shift.  A target measured with another mix of screens than the controls
    therefore carries sum_s (e_ts - w_s) m_s, a batch term (m_s: control mean of screen s, w_s: share of screen s
    among the pooled controls, e_ts: share among the target's source cells).  It is removed here:

        matched delta_t = delta_t - sum_s (e_ts - w_s) m_s  ( = sum_s e_ts (mean_ts - m_s) )

    m_s is measured on the sampled control cells of cells.h5ad; w follows from the cell numbers (the one screen
    whose controls were subsampled holds the rest of n_control_cells) and is cross-checked against the
    least-squares solution of pooled control mean = sum_s w_s m_s (the fallback); e_ts is exact where the per-target sample of a screen is below that
    screen's cap (the screen is complete, the rest of n_cells belongs to the other), and where two screens are
    capped it follows from the identity  pooled mean_t = sum_s e_ts mean_ts  projected on m_p - m_q, with the
    target's own sampled cells for mean_ts (clipped to the range the caps allow).

    Returns None for a single-screen context, else (matched delta, n_sig_genes_z, effect_l2_delta, info)."""
    import anndata as ad

    path = Path(data) / "train" / ctx / "cells.h5ad"
    if not path.exists():
        return None
    k = ad.read_h5ad(path, backed="r")
    o = k.obs
    if "source_screen" not in o.columns or list(k.var_names.astype(str)) != list(pb.var_names.astype(str)):
        return None
    isc = o["is_control"].to_numpy().astype(bool)
    scr = o["source_screen"].astype(str).to_numpy()
    screens = sorted(set(scr[isc]))
    if len(screens) < 2 or set(scr[~isc]) - set(screens):
        return None
    S = len(screens)
    M = np.empty((S, k.n_vars))
    for i, sname in enumerate(screens):
        idx = np.flatnonzero(isc & (scr == sname))
        acc = np.zeros(k.n_vars)
        for a0 in range(0, len(idx), 8192):
            ii = idx[a0:a0 + 8192]
            acc += _mean_log_cp10k(k.X[ii]) * len(ii)
        M[i] = acc / len(idx)
    cm = pb.var["control_mean_log1p_cp10k"].to_numpy(dtype=np.float64)
    D = (M[:-1] - M[-1]).T                                        # (G, S-1)
    w_head = np.linalg.lstsq(D, cm - M[-1], rcond=None)[0]
    w_ls = np.clip(np.append(w_head, 1.0 - w_head.sum()), 0.0, None)
    w_ls /= w_ls.sum()
    # exact shares from the cell numbers when the controls of at most one screen were subsampled: that screen
    # holds the rest of n_control_cells.  The least-squares shares (slightly attenuated by the sampling noise of
    # m_s) are the cross-check and the fallback.
    c_s = np.array([float((isc & (scr == sname)).sum()) for sname in screens])
    n_all = float(pb.uns["n_control_cells"]) if "n_control_cells" in pb.uns else 0.0
    ccap = c_s >= c_s.max()
    w, share_rule = w_ls, "least_squares"
    if ccap.sum() == 1 and n_all >= c_s.sum():
        c_all = c_s.copy()
        c_all[ccap] = n_all - c_s[~ccap].sum()
        w_cnt = c_all / c_all.sum()
        if np.abs(w_cnt - w_ls).max() < 0.02:
            w, share_rule = w_cnt, "counts"
    fit = float(np.corrcoef(cm, w @ M)[0, 1])
    # per-target sampled cells by screen
    targets = pb.obs.index.astype(str)[keep]
    tix = {t: i for i, t in enumerate(targets)}
    tg = o["target_gene"].astype(str).to_numpy()
    pert = np.flatnonzero(~isc)
    sidx = {sname: i for i, sname in enumerate(screens)}
    ti = np.array([tix.get(t, -1) for t in tg[pert]])
    si = np.array([sidx[x] for x in scr[pert]])
    n_s = np.zeros((len(targets), S))
    np.add.at(n_s, (ti[ti >= 0], si[ti >= 0]), 1.0)
    cap = n_s.max(0)
    ntot = pb.obs["n_cells"].to_numpy(dtype=np.float64)[keep]
    capped = (n_s >= cap[None]) & (n_s > 0)
    N = n_s.copy()
    ncap = capped.sum(1)
    one = np.flatnonzero(ncap == 1)
    for t in one:
        c = int(np.flatnonzero(capped[t])[0])
        N[t, c] = max(ntot[t] - (n_s[t].sum() - n_s[t, c]), n_s[t, c])
    two = np.flatnonzero(ncap == 2)
    if len(two):
        is2 = np.zeros(len(targets), dtype=bool)
        is2[two] = True
        cells = {}                                                # (target row, screen) -> rows of cells.h5ad
        for r, a_, b_ in zip(pert, ti, si):
            if a_ >= 0 and is2[a_]:
                cells.setdefault((int(a_), int(b_)), []).append(int(r))
        for t in two:
            p_, q_ = (int(x) for x in np.flatnonzero(capped[t]))
            pooled = (cm + np.asarray(delta[t], dtype=np.float64)) * ntot[t]   # sum over all source cells
            rest = ntot[t]
            for s_ in range(S):
                if s_ not in (p_, q_) and n_s[t, s_] > 0:                       # a complete third screen
                    pooled -= _mean_log_cp10k(k.X[np.array(cells[(int(t), s_)])]) * n_s[t, s_]
                    rest -= n_s[t, s_]
            mp = _mean_log_cp10k(k.X[np.array(cells[(int(t), p_)])])
            mq = _mean_log_cp10k(k.X[np.array(cells[(int(t), q_)])])
            d = M[p_] - M[q_]
            den = float((mp - mq) @ d)
            x = float((pooled / rest - mq) @ d) / den if abs(den) > 1e-9 else 0.5
            x = min(max(x, n_s[t, p_] / rest), 1.0 - n_s[t, q_] / rest)
            N[t, p_], N[t, q_] = x * rest, (1.0 - x) * rest
    more = np.flatnonzero(ncap > 2)
    for t in more:                                                # not met in the shipped data: equal split of the rest
        cc = np.flatnonzero(capped[t])
        N[t, cc] += max(ntot[t] - n_s[t].sum(), 0.0) / len(cc)
    E = N / np.maximum(N.sum(1, keepdims=True), 1.0)
    E[N.sum(1) == 0] = w[None]                                    # no sampled cell: leave the row as shipped
    shift = (E - w[None]) @ M
    matched = np.asarray(delta, dtype=np.float64) - shift
    sd = pb.var["control_sd_log1p_cp10k"].to_numpy(dtype=np.float64)
    n_ctrl = float(pb.uns["n_control_cells"])
    thr = float(pb.uns["z_threshold"]) if "z_threshold" in pb.uns else 3.0
    se = sd[None] * np.sqrt(1.0 / np.maximum(ntot, 1.0)[:, None] + 1.0 / n_ctrl)
    with np.errstate(divide="ignore", invalid="ignore"):
        nsig = (np.abs(np.where(se > 0, matched / se, 0.0)) > thr).sum(1)
        nsig0 = (np.abs(np.where(se > 0, np.asarray(delta, dtype=np.float64) / se, 0.0)) > thr).sum(1)
    l2 = np.sqrt((matched ** 2).sum(1))
    info = {"screens": screens, "control_share": [round(float(x), 5) for x in w], "control_fit_r": round(fit, 6),
            "control_share_rule": share_rule, "control_share_least_squares": [round(float(x), 5) for x in w_ls],
            "caps": [int(x) for x in cap], "targets_one_capped": int(len(one)), "targets_two_capped": int(len(two)),
            "targets_more_capped": int(len(more)),
            "between_screen_shift_norm": [round(float(np.linalg.norm(M[i] - M[-1])), 4) for i in range(S - 1)],
            "n_sig_check": round(float((nsig0 == pb.obs["n_sig_genes_z"].to_numpy()[keep]).mean()), 4)}
    log(f"[tables] {ctx}: {S} screens {screens}; control shares {info['control_share']} by {share_rule} (fit r {fit:.6f}); "
        f"shift norm {info['between_screen_shift_norm']}; targets with one / two capped screens {len(one)} / {len(two)}; "
        f"recomputed n_sig equals the shipped one on unmatched rows for {info['n_sig_check']:.3f} of the targets")
    return matched.astype(np.float32), nsig.astype(np.int32), l2.astype(np.float32), info


def build_context_table(data: Path, ctx: str, out: Path, screen_match: bool = True) -> None:
    import anndata as ad

    out.mkdir(parents=True, exist_ok=True)
    pb = ad.read_h5ad(Path(data) / "train" / ctx / "pseudobulk.h5ad")
    keep = ~pb.obs["is_control"].to_numpy().astype(bool)
    obs = pb.obs[keep]
    delta = np.asarray(pb.layers["delta_log1p_cp10k"])[keep]
    nsig = obs["n_sig_genes_z"].to_numpy().astype(np.int32)
    l2 = obs["effect_l2_delta"].to_numpy(dtype=np.float32)
    sm = screen_matched_delta(Path(data), ctx, pb, keep, delta) if screen_match else None
    if sm is not None:
        delta, nsig, l2, sm_info = sm
        (out / "screen_match.json").write_text(json.dumps(sm_info, indent=1, sort_keys=True))
    np.save(out / "delta.npy", np.clip(delta, -6e4, 6e4).astype(np.float16))
    chem = "unknown"
    cj = Path(data) / "train" / ctx / "dev_split" / "context.json"
    if cj.exists():
        chem = json.loads(cj.read_text()).get("chemistry", "unknown")
    np.savez(out / "meta.npz",
             targets=np.array(obs.index.astype(str), dtype="U"),
             target_ensembl=np.array(obs["target_ensembl"].astype(str), dtype="U"),
             genes=np.array(pb.var_names.astype(str), dtype="U"),
             ensembl=np.array(pb.var["ensembl_id"].astype(str), dtype="U"),
             n_cells=obs["n_cells"].to_numpy().astype(np.int32),
             knockdown_frac=obs["knockdown_frac"].to_numpy(dtype=np.float32),
             n_sig_genes_z=nsig,
             effect_l2_delta=l2,
             ctrl_mean=pb.var["control_mean_log1p_cp10k"].to_numpy(dtype=np.float32),
             ctrl_sd=pb.var["control_sd_log1p_cp10k"].to_numpy(dtype=np.float32),
             ctrl_mean_counts=pb.var["control_mean_counts"].to_numpy(dtype=np.float32),
             n_control_cells=int(pb.uns["n_control_cells"]),
             chemistry=str(chem))


def build_lowrank(table_dir: Path, rank: int = 128, min_cells: int = 20, min_mean: float = 0.1, zclip: float = 30.0) -> None:
    """The dense, low-rank part of a response table.

    A target's delta is noisy gene by gene (few cells), but most of what a knockdown does is spread over
    programmes of many genes.  With Y = delta / control sd (genes whose control mean log1p(CP10k) exceeds
    min_mean), V holds the top right singular vectors of the standard-error-scaled Y of the targets with at
    least min_cells cells (exact: eigenvectors of the gene x gene Gram matrix), and S = Y V the coordinates of
    every target.  (S[:, :r] V[:, :r]') * control sd is the rank-r description of the table used by
    Model.combine; what it leaves out stays in the gene-by-gene part.  Deterministic up to the sign of a
    component, which cancels in S V'."""
    import torch

    table_dir = Path(table_dir)
    m = np.load(table_dir / "meta.npz", allow_pickle=False)
    sd = m["ctrl_sd"].astype(np.float64); mu = m["ctrl_mean"].astype(np.float64)
    n = m["n_cells"].astype(np.float64); n_ctrl = float(m["n_control_cells"])
    gidx = np.flatnonzero((mu > min_mean) & (sd > 0))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    delta = np.load(table_dir / "delta.npy", mmap_mode="r")
    Y = torch.empty((delta.shape[0], len(gidx)), dtype=torch.float32, device=dev)
    isd = torch.tensor(1.0 / sd[gidx], dtype=torch.float32, device=dev)
    for a in range(0, delta.shape[0], 2048):
        Y[a:a + 2048] = torch.tensor(np.asarray(delta[a:a + 2048], dtype=np.float32)[:, gidx], device=dev) * isd[None]
    rows = torch.tensor(np.flatnonzero(n >= min_cells), device=dev)
    scale = torch.tensor(1.0 / np.sqrt(1.0 / np.maximum(n, 1.0) + 1.0 / n_ctrl), dtype=torch.float32, device=dev)
    Z = (Y[rows] * scale[rows][:, None]).clamp(-zclip, zclip).double()
    gram = Z.T @ Z
    del Z
    ev, evec = torch.linalg.eigh(gram)
    r = int(min(rank, len(gidx), len(rows)))
    V = torch.flip(evec[:, -r:], dims=[1]).float()
    S = Y @ V
    np.savez(table_dir / "lowrank.npz", gidx=gidx.astype(np.int32), V=V.cpu().numpy().astype(np.float32),
             S=S.cpu().numpy().astype(np.float32),
             sv=torch.flip(ev[-r:], dims=[0]).clamp(min=0).sqrt().cpu().numpy().astype(np.float32))


class ContextTable:
    def __init__(self, path: Path, mmap: bool = True):
        path = Path(path)
        m = np.load(path / "meta.npz", allow_pickle=False)
        self.name = path.name
        self.targets = m["targets"].astype(str)
        self.target_ensembl = m["target_ensembl"].astype(str)
        self.genes = m["genes"].astype(str)
        self.ensembl = m["ensembl"].astype(str)
        self.n_cells = m["n_cells"].astype(np.int64)
        self.kd = m["knockdown_frac"].astype(np.float32)
        self.nsig = m["n_sig_genes_z"].astype(np.int64)
        self.l2 = m["effect_l2_delta"].astype(np.float32)
        self.ctrl_mean = m["ctrl_mean"].astype(np.float32)
        self.ctrl_sd = m["ctrl_sd"].astype(np.float32)
        self.ctrl_mean_counts = m["ctrl_mean_counts"].astype(np.float32)
        self.n_ctrl = int(m["n_control_cells"])
        self.chemistry = str(m["chemistry"])
        self.delta = np.load(path / "delta.npy", mmap_mode="r" if mmap else None)
        self.tidx = {t: i for i, t in enumerate(self.targets)}
        self.gidx_ens = {g: i for i, g in enumerate(self.ensembl)}
        self.gidx_sym = {g: i for i, g in enumerate(self.genes)}
        self.lr = None
        if (path / "lowrank.npz").exists():
            z = np.load(path / "lowrank.npz", allow_pickle=False)
            self.lr = {"gidx": z["gidx"].astype(np.int64), "V": z["V"], "S": z["S"]}

    def gene_map(self, symbols, ensembl=None) -> np.ndarray:
        """Index of each requested gene in this table (-1 if absent); Ensembl first, symbol second."""
        out = np.full(len(symbols), -1, dtype=np.int64)
        for j, s in enumerate(symbols):
            i = -1
            if ensembl is not None:
                i = self.gidx_ens.get(str(ensembl[j]), -1)
            if i < 0:
                i = self.gidx_sym.get(str(s), -1)
            out[j] = i
        return out

    def rows(self, targets, gmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(len(targets) x len(gmap)) float32 deltas (0 where absent) and the boolean presence mask."""
        ti = np.array([self.tidx.get(str(t), -1) for t in targets], dtype=np.int64)
        out = np.zeros((len(targets), len(gmap)), dtype=np.float32)
        ok = np.zeros((len(targets), len(gmap)), dtype=bool)
        tk, gk = np.flatnonzero(ti >= 0), np.flatnonzero(gmap >= 0)
        if tk.size and gk.size:
            order = np.argsort(ti[tk])
            block = np.asarray(self.delta[ti[tk][order]], dtype=np.float32)[:, gmap[gk]]
            out[np.ix_(tk[order], gk)] = block
            ok[np.ix_(tk[order], gk)] = True
        return out, ok

    def rows_lowrank(self, targets, gmap: np.ndarray, rank: int) -> np.ndarray:
        """Rank-`rank` description of the same rows as rows() (0 where absent or without lowrank.npz)."""
        out = np.zeros((len(targets), len(gmap)), dtype=np.float32)
        if self.lr is None or rank <= 0:
            return out
        ti = np.array([self.tidx.get(str(t), -1) for t in targets], dtype=np.int64)
        tk = np.flatnonzero(ti >= 0)
        if not tk.size:
            return out
        r = min(int(rank), self.lr["V"].shape[1])
        full = np.zeros((len(tk), len(self.genes)), dtype=np.float32)
        full[:, self.lr["gidx"]] = (self.lr["S"][ti[tk], :r] @ self.lr["V"][:, :r].T) * self.ctrl_sd[self.lr["gidx"]][None]
        gk = np.flatnonzero(gmap >= 0)
        out[np.ix_(tk, gk)] = full[:, gmap[gk]]
        return out

    def per_target(self, targets, arr, fill=np.nan) -> np.ndarray:
        return np.array([arr[self.tidx[str(t)]] if str(t) in self.tidx else fill for t in targets], dtype=np.float64)

    def per_gene(self, gmap: np.ndarray, arr, fill=np.nan) -> np.ndarray:
        out = np.full(len(gmap), fill, dtype=np.float64)
        out[gmap >= 0] = arr[gmap[gmap >= 0]]
        return out
