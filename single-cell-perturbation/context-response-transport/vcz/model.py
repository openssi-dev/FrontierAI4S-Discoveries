#!/usr/bin/env python3
"""Response predictor: pseudobulk shift of log1p(CP10k) for (context, target) from the training tables."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .tables import ContextTable

DEFAULTS = {
    "min_cells": 20,          # a training context contributes a target only with at least this many cells
    "se_floor": 1e-4,         # variance floor of the inverse-variance weights
    "soft_se": 0.5,           # soft threshold of the combined delta, in standard errors
    "kd_prior": 0.9,          # knockdown fraction of the target gene when no training context measured it
    "kd_mode": "table",       # "table": keep the combined delta at the target gene; see Model.predict
    "log_offset": 0.1,        # effects are transferred between contexts as shifts of log(CP10k + offset);
                              # 1.0 is a shift of log1p(CP10k), -> 0 a fold change
    "n_cap": None,            # research switch (exp68): cap of the cell number in the standard errors, see combine
    "n_cap_mode": "both",
    "gene_sim": None,         # research switch (exp72): gene-wise context weight exp(-gene_sim * |log level ratio|)
    "sq_smooth": 0.0,         # strength of a seen target smoothed with the strength of its donors (the most similar
                              # perturbed genes): (R q + sq_smooth qb) / (R + sq_smooth), R = sum of the weights of
                              # the contexts that measured the target; 0 = off (v7 behaviour)
    "post_add": None,         # kept shifts moved away from zero by post_add * (basal sd of the gene) / 10 (None = off) ...
    "post_add_ramp": False,   # ... times the strength ramp of the target
    "post_add_gate": None,    # ... times clip((S - s0) / (s1 - s0), 0, 1) for [s0, s1], S = mean strength ramp of the request list
    "post_add_rank": 1.0,     # [v12] share of the push that the renderer treats like any shift (half rank distortion);
                              # the rest is handed to the renderer as `scale_shift` (carried by the tails of the cells)
    "push_offset": None,      # [v12] [phi, tau]: where the list is pushed, the common step |c| > tau that the pushed
                              # shifts leave in the genes without a shift is closed by one fold change of all genes,
                              # phi * (gate of the list) of it
    "k_gain": None,           # research switch (exp70): [power, k_ref] amplitude factor min(1, n_ctx / k_ref) ** power
    "tau_se": None,           # research switch (exp70): share of w_tau2 counted in the standard error of the mean
    "w_tau_rel": None,        # research switch (exp68g): the same, as a fraction of the first-pass mean response
    "w_tau2": None,           # research switch (exp68e): absolute between-context variance added in the weights only
    "n_cap_form": "hard",     # "smooth": 1 / n_eff = 1 / n + 1 / n_cap instead of min(n, n_cap)
    "log_offset_umi": None,   # research switch: u -> the offset of a context is u UMI per cell, i.e. u * 1e4 / (mean
                              # library size of its control cells), in place of the fixed log_offset
    "log_offset_clip": None,  # "train": the bound context's offset is clipped to the range of the training tables' offsets
    "log_offset_side": "both",  # ... "new": only for the bound context (the training tables keep log_offset)
    "keep_z": 0.0,            # a gene's shift is predicted only if the combined evidence |mean / se| exceeds this
    "keep_abs": 0.0,          # ... and the shift of its mean log1p(CP10k) in the bound context exceeds this
    "tie_eps": 0.0,           # half-range (log2) of the infinitesimal fold-change order given to all genes; 0 = off
    "tie_z": 0.3,             # weight of the clipped evidence z in that order, next to -log2(detection rate)
    "tie_top": False,         # panels with genes that are never detected in the basal cells: keep the order of all
                              # other genes below 0 (see Model.tie_order)
    "tie_zclip": 3.0,
    # ---- which training contexts to trust (Model.combine)
    "ctx_pow": 0.0,           # weight of a training context: ((1 - r_max) / (1 - r)) ** ctx_pow, r = correlation of
                              # its control profile with the basal profile of the new context; 0 = all equal
    "ctx_beta": 0.0,          # (research alternative) exp(ctx_beta * (r - r_max))
    "het_w": 0.0,             # weight of the between-context disagreement in the standard error; 0 = off
    "gain": 1.0,              # multiplier of the thresholded shift of a perturbed target (not of its knockdown)
    "sq_ref": "own",          # "widest": strength quantiles mapped onto the scale of the context with most targets
    "gain_q": None,           # [q0, q1, g]: targets that are strong perturbations in the training contexts get a
                              # larger amplitude: gain * (1 + (g - 1) * ramp), ramp 0 at strength quantile <= q0,
                              # 1 at >= q1 (see Model.strength)
    "soft_hi": None,          # soft threshold (in se) at ramp = 1 (strong targets); None = soft_se everywhere
    "keep_z_hi": None,        # keep_z at ramp = 1; None = keep_z everywhere
    # ---- targets that no training context perturbed (see Model.neighbour_shift); nb_k = 0: knockdown only
    "nb_k": 0,                # number of most similar perturbed genes ("donors") averaged
    "nb_mix": [1.0, 1.0],     # weights of the GO and of the co-regulation similarity
    "nb_scale": 2.0,          # the similarity-weighted average of the donors' shifts is multiplied by this
    "nb_gain": False,         # True: ... and by the amplitude multiplier at the donors' average strength (gain_q);
                              # "donor": every donor's shift carries its own amplitude multiplier instead;
                              # [lo, hi]: the multiplier itself, lo at donors' strength <= gain_q[0] -> hi at >= gain_q[1]
                              # (replaces nb_scale)
    "nb_qhat": None,          # research switch: {target: strength quantile} used instead of the donors' strength
    "nb_q": "donors",         # strength estimate of a never-perturbed target: "donors" = donors' mean strength;
                              # "lin" = linear model of (donors' strength, gene dependency prior), fitted on the
                              # perturbed genes with each left out of its own donors
    "nb_q_ramp": None,        # [a, b]: strength estimate at which the [lo, hi] multiplier of nb_gain starts / ends
                              # (default: gain_q[:2])
    "nb_q_n": 2000,           # perturbed genes used to fit the "lin" estimate (seeded draw)
    "nb_dep_clip": [-1.5, 0.2],  # range the dependency prior is clipped to
    "nb_gm": 0.5,             # ... and this times the mean shift of strong perturbations is added
    "nb_post": None,          # research switch: c -> donors' un-thresholded remainders are averaged first and the
                              # average is soft-thresholded at c standard errors of that average
    "nb_keep_t": 0.0,         # research switch: keep a gene only where the donors' pooled evidence
                              # sum(w z) / sqrt(sum(w^2)) exceeds this
    "nb_gm_gain": None,       # research switch: [lo, hi] weight of that common shift over the nb_q_ramp of the
                              # strength estimate (replaces nb_gm; needs nb_gain = [lo, hi])
    "nb_gm_q": 0.8,           # "strong": strength quantile (number of responding genes) within the context >= this
    "nb_gm_n": 800,           # number of strong perturbations averaged (seeded draw)
    "nb_keep_abs": 0.01,      # predicted only where the shift of the mean log1p(CP10k) exceeds this
    "nb_tie_z": 1.0,          # weight of the donors' averaged clipped evidence in the fold-change order
    "nb_seed": 0,
    # ---- the dense part of a response (tables.build_lowrank); lr_rank = 0: off
    "lr_rank": 0,             # rank of the low-rank description that is exempt from the gene-by-gene threshold
    "lr_gain": 1.0,           # multiplier of that part (before the amplitude multiplier of the target)
    "lr_gain_hi": None,       # ... at ramp = 1 (strong targets); None = lr_gain everywhere
    "lr_ramp": 0.0,           # > 0: only the share ramp ** lr_ramp of the dense part is exempt from the threshold
                              # (none of it for weak targets, whose dense part is noise; needs gain_q)
    "lr_soft": None,          # soft threshold (se) of the remainder; None = the same as without the dense part
    "lr_soft_ramp": False,    # True: lr_soft only in proportion to the exempt share (weak targets keep soft_se)
    "lr_keep_abs": 0.01,      # the dense part alone passes the keep rule where its shift of the mean exceeds this
    "lr_nb": False,           # donors of never-perturbed targets also carry their dense part (True: all of it,
                              # "ramp": the share ramp ** lr_ramp of it, as for a seen target)
    # ---- the context's own axes of variation (axes.basal_axes, handed to bind); ax_k = 0: off
    "ax_k": 0,                # number of principal axes of the basal cells spanning the "inside" subspace
    "ax_in": 1.0,             # multiplier of the part of a predicted shift inside that subspace
    "ax_out": 1.0,            # multiplier of the part outside
    "ax_scale": None,         # list: one multiplier per axis instead of ax_in (research)
    "ax_ramp": False,         # True: both multipliers move from 1 (weak targets) to their value (strong targets)
    "det_gain": None,         # [lo, hi(, power)]: multiplier lo + (hi - lo) * detection rate ** power (research)
    "ax_keep_abs": 0.01,      # a gene without a predicted shift gets the subspace part only where it exceeds this
    "withhold": [],           # research switch: targets treated as if no training context had perturbed them
                              # (used to measure the never-seen-target route; empty in a shipped model)
}


class Model:
    def __init__(self, model_dir: Path, overrides: dict | None = None):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "model.json").read_text())
        self.cfg = {**DEFAULTS, **meta.get("config", {}), **(overrides or {})}
        self.contexts = list(meta["contexts"])
        self.tables = {c: ContextTable(model_dir / "tables" / c) for c in self.contexts}
        self.model_dir = model_dir
        self.withhold = frozenset(str(x) for x in self.cfg["withhold"])
        self._nb = None           # similarity machinery, built on first use
        self._gm = None           # common response of strong perturbations in the bound context
        self._sq = None           # strength quantile of every target in every training context
        self._qm = None           # strength model of never-perturbed targets (bound context)
        self._qdraw = None        # seeded draw of perturbed genes with their strengths (bound context)
        self._sqmap = None        # map of the smoothed strength onto the raw distribution (bound context)
        self._dep = None          # gene dependency prior (symbol -> clipped mean score), if shipped

    # ------------------------------------------------------------------ binding to a context
    def bind(self, genes, ensembl, ctrl_mean: np.ndarray, detect: np.ndarray | None = None, n_basal: int | None = None,
             axes: np.ndarray | None = None, depth: float | None = None, sd: np.ndarray | None = None):
        """genes/ensembl: the context's panel (order of basal.var); ctrl_mean: mean log1p(CP10k) of its
        control cells; detect: fraction of the control cells in which each gene is detected (of n_basal cells);
        axes: genes x k principal axes of the control cells (axes.basal_axes), needed only if ax_k > 0;
        depth: mean library size (UMI per cell) of the control cells, needed only with log_offset_umi."""
        self.axes = None if axes is None else np.asarray(axes, dtype=np.float32)
        self.detect = None if detect is None else np.asarray(detect, dtype=np.float64)
        self.basal_sd = None if sd is None else np.asarray(sd, dtype=np.float64)   # sd of log1p(CP10k) over the basal cells
        self.list_S = None        # mean strength ramp of the whole request list (set_request_list)
        self.n_basal = n_basal
        # pseudo-count of the log transfer (CP10k units) of every training table and of the bound context
        a0, u = float(self.cfg["log_offset"]), self.cfg["log_offset_umi"]
        self.off_train = {c: a0 for c in self.tables}
        self.off_new = a0
        if u is not None:
            if depth is not None and depth > 0:
                self.off_new = float(u) * 1e4 / float(depth)
            if self.cfg["log_offset_side"] == "both":
                for c, t in self.tables.items():
                    dc = float(np.sum(t.ctrl_mean_counts, dtype=np.float64))
                    if dc > 0:
                        self.off_train[c] = float(u) * 1e4 / dc
                if self.cfg["log_offset_clip"] == "train" and self.off_train:
                    # no extrapolation: a context deeper (shallower) than every training context gets the
                    # offset of the deepest (shallowest) one
                    self.off_new = float(np.clip(self.off_new, min(self.off_train.values()), max(self.off_train.values())))
        self.genes = [str(g) for g in genes]
        self.ensembl = None if ensembl is None else [str(e) for e in ensembl]
        self.mu = np.asarray(ctrl_mean, dtype=np.float64)
        self.gmap = {c: t.gene_map(self.genes, self.ensembl) for c, t in self.tables.items()}
        self.sym_idx = {g: i for i, g in enumerate(self.genes)}
        self.sd = {c: t.per_gene(self.gmap[c], t.ctrl_sd) for c, t in self.tables.items()}
        self.mu_train = {c: t.per_gene(self.gmap[c], t.ctrl_mean) for c, t in self.tables.items()}
        self._gm = None
        self._qm = None
        self._qdraw = None
        self._sqmap = None
        # similarity of each training context to the bound one: correlation of the mean log1p(CP10k) of the
        # control cells over the genes that the new panel shares with every training table
        shared = np.all([g >= 0 for g in self.gmap.values()], axis=0)
        self.ctx_sim = {c: (float(np.corrcoef(self.mu[shared], self.mu_train[c][shared])[0, 1]) if shared.sum() >= 200 else 1.0)
                        for c in self.tables}
        top = max(self.ctx_sim.values()) if self.ctx_sim else 1.0
        b, pw = float(self.cfg["ctx_beta"]), float(self.cfg["ctx_pow"])
        self.ctx_w = {c: float(np.exp(b * (r - top)) * (max(1.0 - top, 1e-6) / max(1.0 - r, 1e-6)) ** pw)
                      for c, r in self.ctx_sim.items()}
        return self

    def target_col(self, target: str) -> int:
        return self.sym_idx.get(str(target), -1)

    # ------------------------------------------------------------------ prediction
    def combine(self, targets, lowrank: bool = False):
        """Weighted mean over the training contexts of the shift of log(x + a), x the pseudobulk CP10k level
        (expm1 of the mean log1p) and a = cfg["log_offset"].  Weights: context weight / sampling variance.
        Returns (mean, se, n_ctx) in that space; see to_delta.  With het_w > 0 the standard error also carries
        the disagreement between the contexts (what a new context should expect beyond sampling noise).
        With lowrank=True a fourth array is returned: the same weighted mean of the tables' rank-lr_rank
        descriptions (the dense part of `mean`)."""
        cfg = self.cfg
        lr = int(cfg["lr_rank"]) if lowrank else 0
        het = float(cfg["het_w"])
        T, G = len(targets), len(self.genes)
        num = np.zeros((T, G)); den = np.zeros((T, G)); var = np.zeros((T, G)); nctx = np.zeros(T, dtype=np.int64)
        nump = np.zeros((T, G)) if lr > 0 else None
        if het > 0:
            sq = np.zeros((T, G)); kk = np.zeros((T, G))
        parts = []
        for c, t in self.tables.items():
            d, ok = t.rows(targets, self.gmap[c])
            n = t.per_target(targets, t.n_cells, fill=0)
            if self.withhold:
                n = np.where([str(x) in self.withhold for x in targets], 0, n)
            se2 = (self.sd[c] ** 2)[None] * (1.0 / np.maximum(n, 1) + 1.0 / t.n_ctrl)[:, None]
            se2v = None
            if cfg["n_cap"]:
                # research switch: no target counts as measured with more than n_cap cells ("both"), only in the
                # weights between the contexts ("w") or only in the standard error of the weighted mean ("se")
                inv = (1.0 / np.maximum(n, 1) + 1.0 / float(cfg["n_cap"])) if cfg["n_cap_form"] == "smooth" else 1.0 / np.clip(n, 1, float(cfg["n_cap"]))
                capped = (self.sd[c] ** 2)[None] * (inv + 1.0 / t.n_ctrl)[:, None]
                se2, se2v = (capped if cfg["n_cap_mode"] in ("both", "w") else se2), (capped if cfg["n_cap_mode"] in ("both", "se") else se2)
            p = t.rows_lowrank(targets, self.gmap[c], lr) if lr > 0 else None
            a = self.off_train[c]
            if (cfg["w_tau2"] or cfg["w_tau_rel"]) and se2v is None:
                se2v = se2
            if a != 1.0:
                mu_c = np.nan_to_num(self.mu_train[c])
                x0 = np.expm1(mu_c)[None]
                d = np.log((np.expm1(np.maximum(mu_c[None] + d, 0.0)) + a) / (x0 + a))
                if p is not None:
                    p = np.log((np.expm1(np.maximum(mu_c[None] + p, 0.0)) + a) / (x0 + a))
                se2 = se2 * ((1.0 + x0) / (x0 + a)) ** 2
                if se2v is not None:
                    se2v = se2v * ((1.0 + x0) / (x0 + a)) ** 2
            ok &= (n >= cfg["min_cells"])[:, None] & np.isfinite(se2)
            lam = self.ctx_w[c]
            if cfg["gene_sim"]:
                # research switch (exp72): a context counts less for a gene whose control level there differs
                # from the level in the bound context (log ratio of CP10k + offset, centred over the genes)
                lr_ = np.log((np.expm1(self.mu) + self.off_new) / (np.expm1(np.nan_to_num(self.mu_train[c])) + a))
                fin_ = np.isfinite(self.mu_train[c])
                lr_ = lr_ - (np.median(lr_[fin_]) if fin_.any() else 0.0)
                lam = lam * np.exp(-float(cfg["gene_sim"]) * np.abs(lr_))[None]
            parts.append((d, ok, lam, np.nan_to_num(se2) + cfg["se_floor"],
                          None if se2v is None else np.nan_to_num(se2v) + cfg["se_floor"], p))
            nctx += n >= cfg["min_cells"]
        rel = float(cfg["w_tau_rel"] or 0.0)
        tau2 = float(cfg["w_tau2"] or 0.0)
        if rel > 0:
            # research switch (exp68g): between-context variance proportional to the squared first-pass mean
            n0 = np.zeros((T, G)); d0 = np.zeros((T, G))
            for d, ok, lam, s2w, s2v, p in parts:
                w = np.where(ok, lam / (s2w + tau2), 0.0)
                n0 += w * d; d0 += w
            tau2 = tau2 + (rel * np.where(d0 > 0, n0 / np.maximum(d0, 1e-30), 0.0)) ** 2
        tse = float(cfg["tau_se"] or 0.0)
        for d, ok, lam, s2w, s2v, p in parts:
            w = np.where(ok, lam / (s2w + tau2), 0.0)
            num += w * d; den += w
            var += lam * w if s2v is None else w * w * (s2v + tse * float(cfg["w_tau2"] or 0.0))
            if p is not None:
                nump += w * p
            if het > 0:
                sq += w * d * d; kk += ok
        pos = den > 0
        dsafe = np.maximum(den, 1e-30)
        mean = np.where(pos, num / dsafe, 0.0)
        se2 = np.where(pos, var / dsafe ** 2, np.inf)
        if het > 0:
            # variance of the weighted mean as the contexts' disagreement implies it; its excess over the
            # sampling variance, times (number of contexts + 1), is what a further context adds
            emp = np.where(kk >= 2, np.maximum(sq - num * num / dsafe, 0.0) / (np.maximum(kk - 1, 1) * dsafe), 0.0)
            se2 = np.where(pos, se2 + het * (kk + 1) * np.maximum(emp - se2, 0.0), np.inf)
        if lowrank:
            return mean, np.sqrt(se2), nctx, (np.where(pos, nump / dsafe, 0.0) if lr > 0 else np.zeros((T, G)))
        return mean, np.sqrt(se2), nctx

    def strength(self, targets, raw: bool = False) -> np.ndarray:
        """How strong a perturbation each target is where it was measured: context-weighted mean of the
        quantile, within the training context, of its number of responding genes.  NaN if never perturbed.
        With sq_smooth > 0 (and not raw) the value is smoothed with the strength of the functionally most
        similar perturbed genes and mapped back so that the distribution over perturbed genes is unchanged."""
        q, R = self._strength_raw(targets)
        k = float(self.cfg["sq_smooth"] or 0.0)
        if raw or k <= 0:
            return q
        lo, hi = self._smooth_map()
        return np.where(np.isfinite(q), np.interp(self._smooth_mix(targets, q, R), lo, hi), np.nan)

    def _smooth_mix(self, targets, q, R, qb=None):
        k = float(self.cfg["sq_smooth"])
        if qb is None:
            qb = self.donor_strength(targets, exclude_self=True, nan=True)
        mix = (R * np.nan_to_num(q) + k * np.nan_to_num(qb)) / np.maximum(R + k, 1e-30)
        return np.where(np.isfinite(qb), mix, q)

    def _strength_draw(self):
        """Seeded draw of perturbed genes: names, raw strength, weight of the measuring contexts, donors' strength."""
        if self._qdraw is None:
            cfg = self.cfg
            donors = self._neighbours()["donors"]
            rng = np.random.default_rng(int(cfg["nb_seed"]) + 1)
            sel = np.sort(rng.choice(len(donors), size=min(int(cfg["nb_q_n"]), len(donors)), replace=False))
            names = [donors[j] for j in sel]
            q, R = self._strength_raw(names)
            self._qdraw = (names, q, R, self.donor_strength(names, exclude_self=True, nan=True))
        return self._qdraw

    def _smooth_map(self):
        """Monotone map of the smoothed strength back onto the distribution of the raw one (seeded draw)."""
        if self._sqmap is None:
            names, q, R, qb = self._strength_draw()
            ok = np.isfinite(q)
            if ok.sum() >= 50:
                self._sqmap = (np.sort(self._smooth_mix(names, q, R, qb)[ok]), np.sort(q[ok]))
            else:
                self._sqmap = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        return self._sqmap

    def _strength_raw(self, targets):
        if self._sq is None:
            from .neighbors import strength_quantile
            mc = self.cfg["min_cells"]
            sq = {c: strength_quantile(t, mc) for c, t in self.tables.items()}
            if self.cfg["sq_ref"] == "widest" and len(self.tables) > 1:
                # the training contexts perturbed different gene sets (genome-wide or a selection of strong
                # targets), so a quantile within a context is not comparable between contexts: map each onto
                # the scale of the context with the most targets through the targets they share
                wide = max(self.tables, key=lambda c: int((self.tables[c].n_cells >= mc).sum()))
                W = self.tables[wide]
                for c, t in self.tables.items():
                    if c == wide:
                        continue
                    jw = np.array([W.tidx.get(str(x), -1) for x in t.targets])
                    ok = np.isfinite(sq[c])
                    both = ok & (jw >= 0) & np.isfinite(sq[wide][np.maximum(jw, 0)])
                    if self.withhold:
                        both &= np.array([str(x) not in self.withhold for x in t.targets])
                    if both.sum() >= 100:
                        out = sq[c].copy()
                        out[ok] = np.interp(sq[c][ok], np.sort(sq[c][both]), np.sort(sq[wide][jw[both]]))
                        sq[c] = out
            self._sq = sq
        num = np.zeros(len(targets)); den = np.zeros(len(targets))
        hide = np.array([str(x) in self.withhold for x in targets]) if self.withhold else np.zeros(len(targets), bool)
        for c, t in self.tables.items():
            v = t.per_target(targets, self._sq[c], fill=np.nan)
            ok = np.isfinite(v) & ~hide
            num += np.where(ok, self.ctx_w[c] * np.nan_to_num(v), 0.0); den += np.where(ok, self.ctx_w[c], 0.0)
        return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan), den

    def list_strength(self, targets) -> float:
        """Mean strength ramp of a request list (never-perturbed targets with their estimated strength)."""
        cfg = self.cfg
        targets = [str(t) for t in targets]
        if not targets:
            return 0.0
        q = self.strength(targets)
        r = self.ramp_of(q)
        un = np.flatnonzero(~np.isfinite(q))
        if len(un) and cfg["nb_k"] > 0:
            names = [targets[i] for i in un]
            qh = self.donor_strength(names)
            if cfg["nb_q"] == "lin":
                qh = self.strength_estimate(names, qh)
            if isinstance(cfg["nb_gain"], (list, tuple)) and cfg["nb_q_ramp"]:
                a_, b_ = float(cfg["nb_q_ramp"][0]), float(cfg["nb_q_ramp"][1])
                r[un] = np.clip((np.nan_to_num(qh, nan=0.0) - a_) / max(b_ - a_, 1e-9), 0.0, 1.0)
            else:
                r[un] = self.ramp_of(qh)
        return float(np.mean(r))

    def set_request_list(self, targets) -> float:
        """The whole request list of the run (predict() may be called on parts of it)."""
        self.list_S = self.list_strength(targets)
        return self.list_S

    def post_add_scale(self, targets) -> float:
        """Size of the additive push in units of basal sd / 10 (0 = off) for this request list."""
        cfg = self.cfg
        if not cfg["post_add"] or self.basal_sd is None:
            return 0.0
        k = float(cfg["post_add"])
        g = cfg["post_add_gate"]
        if g:
            S = self.list_S if getattr(self, "list_S", None) is not None else self.list_strength(targets)
            k *= float(np.clip((S - float(g[0])) / max(float(g[1]) - float(g[0]), 1e-9), 0.0, 1.0))
        return k

    def push(self, d, k):
        """Shifts moved away from zero by k steps (step = sd of the gene over the basal cells / 10, about the
        sampling noise of a pseudobulk over 100 cells); a gene is never pushed below zero expression."""
        return np.maximum(d + k * 0.1 * self.basal_sd[None] * np.sign(d), -self.mu[None])

    def ramp_of(self, q) -> np.ndarray:
        """0 for weak targets (strength quantile <= q0; NaN = unknown, treated as 0), 1 for strong ones
        (>= q1); 0 everywhere without gain_q."""
        cfg = self.cfg
        q = np.nan_to_num(np.asarray(q, dtype=np.float64), nan=0.0)
        if not cfg["gain_q"]:
            return np.zeros(q.shape)
        q0, q1 = cfg["gain_q"][:2]
        ramp = np.clip((q - q0) / max(q1 - q0, 1e-9), 0.0, 1.0)
        if len(cfg["gain_q"]) > 3:
            ramp = ramp ** float(cfg["gain_q"][3])
        return ramp

    def gain_of(self, q) -> np.ndarray:
        """Amplitude multiplier of a target of strength quantile q."""
        cfg = self.cfg
        ramp = self.ramp_of(q)
        gain = np.full(ramp.shape, float(cfg["gain"]))
        if cfg["gain_q"]:
            gain = gain * (1.0 + (float(cfg["gain_q"][2]) - 1.0) * ramp)
        return gain

    def to_delta(self, shift):
        """Shift of log(x + a) -> shift of the mean log1p(CP10k) in the bound context."""
        a = self.off_new
        if a == 1.0:
            return shift
        x = np.expm1(self.mu)[None]
        return np.log1p(np.maximum((x + a) * np.exp(shift) - a, 0.0)) - self.mu[None]

    def predict(self, targets) -> dict:
        cfg = self.cfg
        targets = [str(t) for t in targets]
        lr = int(cfg["lr_rank"]) > 0
        if lr:
            mean, se, nctx, dense = self.combine(targets, lowrank=True)
        else:
            mean, se, nctx = self.combine(targets)
            dense = 0.0
        fin = np.isfinite(se)
        z = np.where(fin, mean / np.where(fin, se, 1.0), 0.0)
        q = self.strength(targets)
        ramp = self.ramp_of(q)[:, None]
        k = cfg["soft_se"] if cfg["soft_hi"] is None else cfg["soft_se"] + (cfg["soft_hi"] - cfg["soft_se"]) * ramp
        share = ramp ** float(cfg["lr_ramp"]) if lr and float(cfg["lr_ramp"]) > 0 else 1.0
        if lr and cfg["lr_soft"] is not None:
            f = float(cfg["lr_soft"]) / max(float(cfg["soft_se"]), 1e-9)
            k = k * (1.0 + (f - 1.0) * share) if cfg["lr_soft_ramp"] else k * f
        if lr and float(cfg["lr_ramp"]) > 0:
            dense = dense * share
        rest = mean - dense           # what the gene-by-gene threshold applies to (everything without lr_rank)
        shift = np.where(fin, np.sign(rest) * np.maximum(np.abs(rest) - k * np.where(fin, se, 0.0), 0.0), 0.0) if np.any(k > 0) else rest
        gain = self.gain_of(q)[:, None]
        if cfg["k_gain"]:
            # research switch (exp70): damped amplitude for targets that fewer than k_gain[1] contexts measured
            gain = gain * (np.minimum(np.maximum(nctx, 1) / float(cfg["k_gain"][1]), 1.0) ** float(cfg["k_gain"][0]))[:, None]
        if lr:
            lg = cfg["lr_gain"] if cfg["lr_gain_hi"] is None else cfg["lr_gain"] + (cfg["lr_gain_hi"] - cfg["lr_gain"]) * ramp
            dense = np.where(fin, lg * dense, 0.0)
            shift = shift + dense
        delta = self.to_delta(gain * shift)
        raw = self.to_delta(mean)
        if cfg["keep_z"] > 0 or cfg["keep_abs"] > 0 or cfg["keep_z_hi"] is not None:
            # a shift that is neither supported by the evidence nor large enough to matter is left out: it
            # would be too small to move a rank test and only replaces the fold-change order below
            kz = cfg["keep_z"] if cfg["keep_z_hi"] is None else cfg["keep_z"] + (cfg["keep_z_hi"] - cfg["keep_z"]) * ramp
            ev = np.abs(z) > kz
            if lr:                    # the dense part pools the evidence of many genes: judged by its size
                ev |= np.abs(self.to_delta(gain * dense)) > cfg["lr_keep_abs"]
            keep = ev & (np.abs(delta) > cfg["keep_abs"])
            delta = np.where(keep, delta, 0.0)
        ka0 = self.post_add_scale(targets)
        pushed = None
        if ka0 > 0:
            # A list of mostly strong targets is scored chiefly on telling the perturbations apart, and a real
            # pseudobulk is read gene by gene only above its sampling noise (~ sd / sqrt(cells)): there the kept
            # shifts of strong targets are moved away from zero by up to one noise step.  In a list of mostly
            # weak targets the same push costs more absolute error than it buys (gate = 0: nothing changes).
            before = delta
            delta = self.push(delta, ka0 * (ramp if cfg["post_add_ramp"] else 1.0))
            pushed = delta - before
        order = cfg["tie_z"] * np.clip(z, -cfg["tie_zclip"], cfg["tie_zclip"])
        # targets that no training context perturbed: borrowed from functionally similar perturbed genes
        unseen = np.flatnonzero(nctx == 0)
        if len(unseen) and cfg["nb_k"] > 0:
            acc, zb, gm, qb = self.neighbour_shift([targets[i] for i in unseen])
            ng = cfg["nb_gain"]
            qh = qb
            if cfg["nb_q"] == "lin":              # per-target strength estimate from the priors
                qh = self.strength_estimate([targets[i] for i in unseen], qb)
            if cfg["nb_qhat"]:                    # research switch: strength estimate given from outside
                qh = np.array([float(cfg["nb_qhat"].get(str(targets[i]), qh[j])) for j, i in enumerate(unseen)])
            if isinstance(ng, (list, tuple)):     # [lo, hi]: multiplier lo for weak estimates -> hi for strong ones
                if cfg["nb_q_ramp"]:
                    a_, b_ = float(cfg["nb_q_ramp"][0]), float(cfg["nb_q_ramp"][1])
                    rq = np.clip((np.nan_to_num(qh, nan=0.0) - a_) / max(b_ - a_, 1e-9), 0.0, 1.0)
                else:
                    rq = self.ramp_of(qh)
                sc = float(ng[0]) + (float(ng[1]) - float(ng[0])) * rq
            else:
                sc = cfg["nb_scale"] * (self.gain_of(qh) if ng is True else np.ones(len(unseen)))
            self.last_unseen = {"targets": [targets[i] for i in unseen], "qb": qb, "qhat": qh, "scale": sc}
            gmw = np.full(len(unseen), float(cfg["nb_gm"]))
            if cfg["nb_gm_gain"] and isinstance(ng, (list, tuple)):
                gmw = float(cfg["nb_gm_gain"][0]) + (float(cfg["nb_gm_gain"][1]) - float(cfg["nb_gm_gain"][0])) * rq
            d = self.to_delta(sc[:, None] * acc + gmw[:, None] * gm[None])
            if cfg["nb_keep_t"] > 0:
                d = np.where(np.abs(zb) * np.sqrt(self._keff)[:, None] > cfg["nb_keep_t"], d, 0.0)
            kept = np.abs(d) > cfg["nb_keep_abs"]
            d = np.where(kept, d, 0.0)
            if ka0 > 0:
                d_before = d
                d = self.push(d, ka0 * ((rq if isinstance(ng, (list, tuple)) else np.zeros(len(unseen)))[:, None] if cfg["post_add_ramp"] else 1.0))
                pushed[unseen] = d - d_before
            delta[unseen] = d
            order[unseen] = cfg["nb_tie_z"] * zb
        dg = cfg["det_gain"]
        if dg is not None and self.detect is not None:
            # research switch: amplitude as a function of the gene's detection rate in the new context
            mult = dg[0] + (dg[1] - dg[0]) * self.detect ** (dg[2] if len(dg) > 2 else 1.0)
            delta = np.maximum(delta * mult[None], -self.mu[None])
        tcol = np.array([self.target_col(t) for t in targets])
        ak = int(cfg["ax_k"])
        if ak > 0 and self.axes is not None:
            # A response moves the cells mostly along the axes on which the cells of this context already
            # vary; the part of a transferred shift inside that subspace is the more reliable one.
            V = self.axes[:, :ak]
            d0 = delta.astype(np.float32)
            rows = np.flatnonzero(tcol >= 0)
            d0[rows, tcol[rows]] = 0.0                      # the knockdown itself is set below
            sc = d0 @ V
            proj = sc @ V.T
            gi, go = float(cfg["ax_in"]), float(cfg["ax_out"])
            if cfg["ax_ramp"]:
                rp = np.where(nctx[:, None] > 0, ramp, 1.0)
                gi, go = 1.0 + (gi - 1.0) * rp, 1.0 + (go - 1.0) * rp
            if cfg["ax_scale"] is not None:                 # one multiplier per axis (research)
                w = np.ones(V.shape[1], dtype=np.float32)
                a_ = np.asarray(cfg["ax_scale"], dtype=np.float32)[:V.shape[1]]
                w[:len(a_)] = a_
                new = np.maximum(go * (d0 - proj) + (sc * w[None]) @ V.T, -self.mu[None])
            else:
                new = np.maximum(go * (d0 - proj) + gi * proj, -self.mu[None])
            delta = np.where((d0 != 0) | (np.abs(new) > cfg["ax_keep_abs"]), new, 0.0)
        # the target gene itself: CRISPRi knockdown
        for i, j in enumerate(tcol):
            if j < 0:
                continue
            if nctx[i] == 0 or not np.isfinite(se[i, j]):
                f = cfg["kd_prior"]
                delta[i, j] = np.log1p((1.0 - f) * np.expm1(self.mu[j])) - self.mu[j]
            elif cfg["kd_mode"] == "table":
                delta[i, j] = raw[i, j]           # never thresholded away
        out = {"delta": delta.astype(np.float32), "n_ctx": nctx, "target_col": tcol, "tie": None}
        if ka0 > 0 and cfg["push_offset"]:
            # [v12] share of the common step that the renderer closes, and its dead zone (see Renderer.render)
            out["offset_phi"] = np.full(len(targets), float(cfg["push_offset"][0]) * ka0 / float(cfg["post_add"]))
            out["offset_tau"] = float(cfg["push_offset"][1])
        if pushed is not None and float(cfg["post_add_rank"]) < 1.0:
            # [v12] the part of the push that the rank distortion must not see (the target gene has none)
            ss = (1.0 - float(cfg["post_add_rank"])) * pushed
            rows = np.flatnonzero(tcol >= 0)
            ss[rows, tcol[rows]] = 0.0
            out["scale_shift"] = ss.astype(np.float32)
        if cfg["tie_eps"] > 0 and self.detect is not None:
            out["tie"] = self.tie_order(order)
        return out

    def tie_order(self, order: np.ndarray) -> np.ndarray:
        """Infinitesimal log2 fold change per (target, gene), eps * rank order in [-1, 1] of
        -log2(detection rate in the control cells) + order, where order = tie_z * clip(z) of the target's own
        evidence (or nb_tie_z * the donors' averaged clip(z) for a never-perturbed target).

        Why: the differential-expression test of the scorer selects genes; among the genes it calls, the sign
        and size of the fold change depend on how often the gene is detected (a rarely detected gene can only
        be called when it goes up, and then with a large fold change).  This order states that expectation for
        the genes whose shift the model does not predict, together with the direction of whatever
        sub-threshold evidence the training contexts hold.  It is far too small to change a mean or a test.

        tie_top: a gene that is never detected in the basal cells cannot carry this order - its predicted
        expression is 0, and the scorer defines its 0/0 fold change as 0 - while a real call on such a gene
        (one expressing perturbed cell is enough for the rank test) has an infinite positive fold change.
        The order of all other genes is therefore shifted below 0, so that the never-detected genes rank
        above every gene without a predicted change, where the detection-rate order puts them.  Panels
        without such genes are not touched."""
        cfg = self.cfg
        from scipy.stats import rankdata
        nb = float(self.n_basal) if self.n_basal else 1e4
        ld = -np.log2(np.maximum(self.detect, 0.5 / nb))
        S = ld[None] + order
        r = rankdata(S, axis=1)
        t = cfg["tie_eps"] * (2.0 * (r - 0.5) / S.shape[1] - 1.0)
        if cfg["tie_top"]:
            never = self.detect <= 0
            if never.any() and not never.all():
                t = t - t[:, ~never].max(1, keepdims=True) - 2.0 * cfg["tie_eps"] / S.shape[1]
        return t.astype(np.float32)

    # ------------------------------------------------------------------ never-perturbed targets
    def _neighbours(self) -> dict:
        """Donor list, donor strength and the similarity objects (built once per model)."""
        if self._nb is not None:
            return self._nb
        from .neighbors import Coreg, GOSim, strength_quantile
        cfg = self.cfg
        mc = cfg["min_cells"]
        donors = sorted({str(x) for t in self.tables.values() for x, n in zip(t.targets, t.n_cells) if n >= mc}
                        - self.withhold)
        pos = {x: i for i, x in enumerate(donors)}
        qs = np.full((len(donors), len(self.tables)), np.nan)
        for ci, t in enumerate(self.tables.values()):
            for x, v in zip(t.targets, strength_quantile(t, mc)):
                i = pos.get(str(x))
                if i is not None:
                    qs[i, ci] = v
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dq = np.nanmean(qs, 1)
        go_path = self.model_dir / "priors" / "go_annotations.tsv.gz"
        mix = cfg["nb_mix"]
        self._nb = {
            "donors": donors, "dq": np.nan_to_num(dq, nan=0.0),
            "go": GOSim(go_path) if mix[0] > 0 and go_path.exists() else None,
            "coreg": [Coreg(t, mc, exclude=self.withhold) for t in self.tables.values()] if mix[1] > 0 else [],
        }
        return self._nb

    def _donor_stats(self, names, chunk: int = 256, raw: bool = False):
        """Soft-thresholded shift (log(x + a) space) and clipped evidence z of perturbed genes in the bound
        context, their own knockdown removed."""
        cfg = self.cfg
        k, zc = cfg["soft_se"], cfg["tie_zclip"]
        sh = np.zeros((len(names), len(self.genes)), dtype=np.float32)
        zz = np.zeros_like(sh)
        if raw:
            rs = np.zeros_like(sh); s2 = np.zeros_like(sh); dn = np.zeros_like(sh)
        for a in range(0, len(names), chunk):
            part = names[a:a + chunk]
            if cfg["lr_nb"] and int(cfg["lr_rank"]) > 0:
                mean, se, _, dense = self.combine(part, lowrank=True)
                kk = k if cfg["lr_soft"] is None else float(cfg["lr_soft"])
                if cfg["lr_nb"] == "ramp" and float(cfg["lr_ramp"]) > 0:      # as for a seen target
                    dense = dense * (self.ramp_of(self.strength(part)) ** float(cfg["lr_ramp"]))[:, None]
            else:
                mean, se, _ = self.combine(part)
                dense, kk = np.zeros_like(mean), k
            fin = np.isfinite(se)
            for i, t in enumerate(part):
                j = self.target_col(t)
                if j >= 0:
                    mean[i, j] = 0.0
                    dense[i, j] = 0.0
            rest = mean - dense
            sh[a:a + chunk] = np.where(fin, np.sign(rest) * np.maximum(np.abs(rest) - kk * se, 0.0) + cfg["lr_gain"] * dense, 0.0)
            zz[a:a + chunk] = np.clip(np.where(fin, mean / np.where(fin, se, 1.0), 0.0), -zc, zc)
            if raw:
                rs[a:a + chunk] = np.where(fin, rest, 0.0)
                s2[a:a + chunk] = np.where(fin, se, 0.0) ** 2
                dn[a:a + chunk] = np.where(fin, cfg["lr_gain"] * dense, 0.0)
        if raw:
            return sh, zz, rs, s2, dn
        return sh, zz

    def common_shift(self) -> np.ndarray:
        """Mean soft-thresholded shift of a seeded draw of strong perturbations, in the bound context."""
        if self._gm is None:
            cfg = self.cfg
            nb = self._neighbours()
            strong = np.flatnonzero(nb["dq"] >= cfg["nb_gm_q"])
            rng = np.random.default_rng(int(cfg["nb_seed"]))
            sel = rng.choice(strong, size=min(int(cfg["nb_gm_n"]), len(strong)), replace=False)
            G = len(self.genes)
            acc = np.zeros(G)
            names = [nb["donors"][j] for j in sel]
            for a in range(0, len(names), 256):
                acc += self._donor_stats(names[a:a + 256])[0].sum(0, dtype=np.float64)
            self._gm = acc / max(len(names), 1)
        return self._gm

    def _similarity(self, query):
        """(len(query), donors) similarity: GO term cosine + mean readout co-regulation (torch tensor)."""
        import torch
        cfg = self.cfg
        nb = self._neighbours()
        donors = nb["donors"]
        dev = nb["coreg"][0].dev if nb["coreg"] else torch.device("cpu")
        sim = torch.zeros((len(query), len(donors)), device=dev)
        if nb["go"] is not None:
            sim += cfg["nb_mix"][0] * torch.as_tensor(nb["go"].sim(query, donors), device=dev)
        if nb["coreg"]:
            cr = torch.stack([c.sim(query, donors) for c in nb["coreg"]])
            sim += cfg["nb_mix"][1] * torch.nan_to_num(torch.nanmean(cr, 0), nan=0.0).clamp(min=0)
            del cr
        return sim

    def donor_strength(self, query, exclude_self: bool = False, chunk: int = 512, nan: bool = False) -> np.ndarray:
        """Similarity-weighted mean strength of the nb_k most similar donors (what neighbour_shift returns as
        qb), without the shifts.  exclude_self: a query that is a donor is left out of its own donors."""
        import torch
        cfg = self.cfg
        nb = self._neighbours()
        donors = nb["donors"]
        out = np.zeros(len(query))
        if not donors:
            return out
        dq = torch.as_tensor(np.nan_to_num(self.strength(donors, raw=True), nan=0.0))
        pos = {x: i for i, x in enumerate(donors)}
        for a in range(0, len(query), chunk):
            part = [str(x) for x in query[a:a + chunk]]
            sim = self._similarity(part)
            if exclude_self:
                rows = [i for i, x in enumerate(part) if x in pos]
                if rows:
                    sim[rows, [pos[part[i]] for i in rows]] = -1.0
            top = torch.topk(sim, min(int(cfg["nb_k"]), len(donors)), dim=1)
            val = top.values.clamp(min=0).double().cpu()
            w = val.sum(1)
            q = (val * dq[top.indices.cpu()]).sum(1) / w.clamp(min=1e-30)
            out[a:a + chunk] = torch.where(w > 0, q, torch.full_like(q, float('nan') if nan else 0.0)).numpy()
            del sim, top
        return out

    def dependency(self, names) -> np.ndarray:
        """Gene dependency prior (mean score over the training lines, clipped; 0 = unknown or not shipped)."""
        if self._dep is None:
            self._dep = {}
            path = self.model_dir / "priors" / "dependency.tsv"
            if path.exists():
                with open(path) as f:
                    next(f)
                    for line in f:
                        p_ = line.rstrip("\n").split("\t")
                        if len(p_) >= 2 and p_[1] not in ("", "nan"):
                            self._dep[p_[0]] = float(p_[1])
        lo, hi = self.cfg["nb_dep_clip"]
        return np.clip(np.array([self._dep.get(str(x), 0.0) for x in names]), float(lo), float(hi))

    def strength_model(self) -> np.ndarray:
        """Least-squares coefficients of  own strength ~ 1 + donors' strength (self left out) + dependency prior
        over a seeded draw of perturbed genes, strengths as seen from the bound context."""
        if self._qm is None:
            names, q, _, qb = self._strength_draw()
            A = np.column_stack([np.ones(len(names)), np.nan_to_num(qb), self.dependency(names)])
            ok = np.isfinite(q)
            self._qm = np.linalg.lstsq(A[ok], q[ok], rcond=None)[0] if ok.sum() >= 50 else np.array([0.0, 1.0, 0.0])
        return self._qm

    def strength_estimate(self, names, qb) -> np.ndarray:
        """Strength quantile expected for genes that no training context perturbed."""
        w = self.strength_model()
        return w[0] + w[1] * np.asarray(qb, dtype=np.float64) + w[2] * self.dependency(names)

    def neighbour_shift(self, query):
        """For genes that no training context perturbed: the nb_k most similar perturbed genes (GO term cosine +
        co-regulation as readouts in the training contexts) and the similarity-weighted average of their
        transferred shifts (acc), of their clipped evidence (zb) and of their strength (qb); plus the common
        shift of strong perturbations.  All in log(x + a) space of the bound context.  A gene without any similarity gets
        acc = zb = 0."""
        import torch
        cfg = self.cfg
        nb = self._neighbours()
        donors = nb["donors"]
        G = len(self.genes)
        acc = np.zeros((len(query), G)); zb = np.zeros((len(query), G)); qb = np.zeros(len(query))
        self._keff = np.ones(len(query))
        gm = self.common_shift() if cfg["nb_gm"] != 0 and len(donors) else np.zeros(G)
        if not donors:
            return acc, zb, gm, qb
        sim = self._similarity(query)
        top = torch.topk(sim, min(int(cfg["nb_k"]), len(donors)), dim=1)
        val = np.maximum(top.values.cpu().numpy().astype(np.float64), 0.0)
        ind = top.indices.cpu().numpy()
        need = sorted(set(ind[val > 0].tolist()))
        pos = {j: i for i, j in enumerate(need)}
        post = cfg["nb_post"]
        if post is not None:
            sh, zz, rs, s2, dn = self._donor_stats([donors[j] for j in need], raw=True)
        else:
            sh, zz = self._donor_stats([donors[j] for j in need])
        dq = np.nan_to_num(self.strength([donors[j] for j in need], raw=True), nan=0.0)
        if cfg["nb_gain"] == "donor":
            sh = sh * self.gain_of(dq)[:, None].astype(np.float32)
        for r in range(len(query)):
            use = val[r] > 0
            if use.any():
                rows = [pos[j] for j in ind[r][use]]
                w = val[r][use]
                acc[r] = (w[:, None] * sh[rows]).sum(0) / w.sum()
                zb[r] = (w[:, None] * zz[rows]).sum(0) / w.sum()
                self._keff[r] = w.sum() ** 2 / (w ** 2).sum()
                if post is not None:
                    W = w / w.sum()
                    m_ = (W[:, None] * rs[rows]).sum(0)
                    s_ = np.sqrt(((W ** 2)[:, None] * s2[rows]).sum(0))
                    acc[r] = np.sign(m_) * np.maximum(np.abs(m_) - float(post) * s_, 0.0) + (W[:, None] * dn[rows]).sum(0)
                qb[r] = (w * dq[rows]).sum() / w.sum()
        return acc, zb, gm, qb
