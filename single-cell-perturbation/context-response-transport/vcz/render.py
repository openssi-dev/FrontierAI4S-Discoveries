#!/usr/bin/env python3
"""Marginal-matching renderer: turn a predicted pseudobulk shift into single cells.

Given the control (basal) cells of a context and, for one perturbation, a target mean of
log1p(CP10k) per gene, build n cells such that
  * every gene's mean of log1p(CP10k) over the n cells equals the target (after the scorer's own
    per-cell CP10k renormalisation; solved by a fixed-point iteration),
  * a gene without predicted change has exactly the control marginal (the n "ideal quantiles" of the
    control distribution), so it carries no sampling noise and no spurious rank shift,
  * a gene with predicted change gets a Lehmann-type quantile distortion of its control marginal
    (max/min-of-k tilt: detection rate and expression level move together, zeros are created or
    removed as in count data); a per-gene count scale plus one common spread exponent then make the
    means exact under the per-cell CP10k constraint,
  * within each gene the values are handed to the sampled control cells in the order of their own
    expression of that gene, so the cells keep the gene-gene dependence structure of real cells.
"""
from __future__ import annotations

import math

import torch


def _norm_isf(p: float) -> float:
    """z with P(N(0,1) > z) = p"""
    return float(-torch.special.ndtri(torch.tensor(p, dtype=torch.float64)))


def normlog_t(x: torch.Tensor) -> torch.Tensor:
    tot = x.sum(1, keepdim=True)
    tot = torch.where(tot == 0, torch.ones_like(tot), tot)
    return torch.log1p(x * (1e4 / tot).to(torch.float32))


class Renderer:
    KMAX = 9.0
    Z_SAFE = 1.5

    def __init__(self, basal_counts: torch.Tensor):
        self.dev = basal_counts.device
        self.totals = basal_counts.sum(1)
        self.L = normlog_t(basal_counts)                      # (nb, G)
        self.nb, self.G = self.L.shape
        self.V = torch.sort(self.L.T.contiguous(), dim=1).values  # (G, nb) ascending
        self.mu = self.L.to(torch.float64).mean(0).to(torch.float32)
        self.nnz = (self.L > 0).sum(0)                        # basal cells expressing each gene
        # tie term of the control alone (for z-scores)
        s = self.V
        new = torch.ones_like(s, dtype=torch.bool)
        new[:, 1:] = s[:, 1:] != s[:, :-1]
        gid = torch.cumsum(new, 1) - 1
        cnt = torch.zeros_like(s, dtype=torch.float64)
        cnt.scatter_add_(1, gid, torch.ones_like(s, dtype=torch.float64))
        self.tie_ctrl = (cnt ** 3 - cnt).sum(1)

    # ---------------------------------------------------------------- marginals
    def _h(self, u: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
        """Lehmann distortion of quantile levels. u: (n,), kappa: (g,) -> (g, n) levels in [0,1)."""
        e = torch.exp(-kappa.abs())[:, None]
        up = u[None, :] ** e
        dn = 1.0 - (1.0 - u[None, :]) ** e
        return torch.where(kappa[:, None] >= 0, up, dn)

    def quantiles(self, genes: torch.Tensor, kappa: torch.Tensor, n: int) -> torch.Tensor:
        """Sorted (g, n) control quantiles of `genes` under distortion kappa."""
        u = (torch.arange(n, device=self.dev, dtype=torch.float64) + 0.5) / n
        h = self._h(u, kappa.to(torch.float64))
        idx = torch.clamp((h * self.nb).long(), 0, self.nb - 1)
        return torch.gather(self.V[genes], 1, idx)

    def solve_kappa(self, genes: torch.Tensor, target: torch.Tensor, n: int, iters: int = 26) -> torch.Tensor:
        """kappa with mean(quantiles(kappa)) ~= target (monotone bisection)."""
        lo = torch.full((genes.numel(),), -self.KMAX, device=self.dev, dtype=torch.float64)
        hi = torch.full((genes.numel(),), self.KMAX, device=self.dev, dtype=torch.float64)
        for _ in range(iters):
            mid = (lo + hi) / 2
            m = self.quantiles(genes, mid, n).mean(1)
            up = m < target
            lo = torch.where(up, mid, lo)
            hi = torch.where(up, hi, mid)
        return (lo + hi) / 2

    def zscore(self, genes: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Signed Mann-Whitney z (continuity-corrected like pdex) of samples y (g, n) vs control."""
        n1, n2 = y.shape[1], self.nb
        V = self.V[genes]
        left = torch.searchsorted(V, y, right=False)
        right = torch.searchsorted(V, y, right=True)
        c = (right - left).to(torch.float64)
        U1 = (left.to(torch.float64) + 0.5 * c).sum(1)
        ys = torch.sort(y, dim=1).values
        k = (torch.searchsorted(ys, y, right=True) - torch.searchsorted(ys, y, right=False)).to(torch.float64)
        tie = self.tie_ctrl[genes] + (3 * c * c + 3 * c * k + k * k - 1).sum(1)
        n = n1 + n2
        s2 = n1 * n2 / 12.0 * ((n + 1.0) - tie / (n * (n - 1.0)))
        d = U1 - n1 * n2 / 2.0
        z = (d.abs() - 0.5).clamp(min=0) / torch.sqrt(torch.clamp(s2, min=1e-300))
        return torch.where(s2 <= 0, torch.zeros_like(z), z * torch.sign(d))

    # ---------------------------------------------------------------- one perturbation
    def kappa_min_one(self, n: int) -> torch.Tensor:
        """Smallest (signed) distortion that leaves one expressing cell in an n-cell ideal sample:
        negative for genes whose undistorted sample has expressing cells, positive for genes that need an
        up-distortion to show one, +inf for genes never detected in the control."""
        u_top = (n - 0.5) / n
        q = self.nnz.to(torch.float64) / self.nb                       # control detection rate
        frac0 = 1.0 - q
        tiny = 1e-300
        # down side: 1 - (0.5/n)^e > frac0  <=>  e > ln(q) / ln(0.5/n), e = exp(-|kappa|)
        e_dn = torch.log(q.clamp(min=tiny)) / math.log(0.5 / n)
        k_dn = torch.log(e_dn.clamp(min=tiny)) + 1e-6                   # <= 0 where the plain sample expresses
        # up side: u_top^e > frac0  <=>  e < ln(frac0) / ln(u_top)
        e_up = torch.log(frac0.clamp(min=tiny)) / math.log(u_top)
        k_up = -torch.log(e_up.clamp(min=tiny)) + 1e-6
        k = torch.where(frac0 < u_top, k_dn.clamp(max=0.0), k_up.clamp(min=0.0))
        return torch.where(self.nnz > 0, k, torch.full_like(k, float("inf")))

    # ---------------------------------------------------------------- marginal family
    def marginal(self, genes: torch.Tensor, kappa: torch.Tensor, lrho: torch.Tensor | None, n: int) -> torch.Tensor:
        """Sorted (g, n) log1p(CP10k) values of the gene marginals: control quantiles under the rank
        distortion kappa, expressing cells scaled by exp(lrho) on the count scale."""
        Q = self.quantiles(genes, kappa, n)
        if lrho is None:
            return Q
        return torch.log1p(torch.expm1(Q.to(torch.float64)) * torch.exp(lrho)[:, None]).to(torch.float32)

    @staticmethod
    def tails_ideal(M: torch.Tensor, sft: torch.Tensor, m_up: int, m_dn: int) -> tuple[torch.Tensor, torch.Tensor]:
        """What the tail step of _render does to sorted (g, n) log1p marginals M that are handed the mean shifts
        sft (g,): the expressing cells among the top m_up are raised, or the lowest expressing cells (at most m_dn)
        are lowered towards a tiny positive value, lowest first.  Returns the new values and the down shift
        that the lowest m_dn expressing cells can hold."""
        n = M.shape[1]
        M = M.to(torch.float64)
        expr = M > 0
        eu = expr & (torch.arange(n, device=M.device)[None] >= n - m_up)
        add = sft.clamp(min=0.0) * n / eu.sum(1).clamp(min=1).to(torch.float64)
        out = torch.where(eu, M + add[:, None], M)
        pos = torch.cumsum(expr.to(torch.int64), 1) - 1
        low = expr & (pos < m_dn)
        take = ((-sft).clamp(min=0.0)[:, None] * n - (torch.cumsum(M, 1) - M)).clamp(min=0.0)
        take = torch.minimum(take, M) * low
        out = torch.where((sft < 0)[:, None] & expr, (out - take).clamp(min=1e-3), out)
        return out, (M * low).sum(1) / n

    def solve_rho(self, genes: torch.Tensor, kappa: torch.Tensor, target: torch.Tensor, n: int, iters: int = 8) -> torch.Tensor:
        """log count-scale that moves the mean of the kappa-distorted marginal onto `target`."""
        X = torch.expm1(self.quantiles(genes, kappa, n).to(torch.float64))
        lr = torch.zeros(genes.numel(), device=self.dev, dtype=torch.float64)
        for _ in range(iters):
            Xs = X * torch.exp(lr)[:, None]
            m = torch.log1p(Xs).mean(1)
            sens = (Xs / (1.0 + Xs)).mean(1)
            ok = (m > 0) & (sens > 0) & (target > 0)
            step = torch.where(ok, m * torch.log(target.clamp(min=1e-300) / m.clamp(min=1e-300)) / sens.clamp(min=1e-300),
                               torch.zeros_like(m)).clamp(-4.0, 4.0)
            lr = (lr + step).clamp(-12.0, 12.0)
        return lr

    # ---------------------------------------------------------------- number of DE calls
    @torch.no_grad()
    def control_calls(self, kappa: torch.Tensor, lrho: torch.Tensor, n: int, n_sig: float, alpha: float = 0.05,
                      c_sub: float = 1.5, m_top: float = 1.05, iters: int = 14, amplify: bool = True,
                      shrink: bool = True, a_max: float = 30.0, score: torch.Tensor | None = None,
                      eligible: torch.Tensor | None = None, d_max: float | None = None, have: int | None = None):
        """Rescale the predicted shifts gene by gene so that a two-sided rank test of the n rendered cells
        against the control cells, followed by Benjamini-Hochberg at `alpha`, calls about `n_sig` genes.
        Genes are ranked by the |z| their predicted shift would produce (or by `score`); the top `n_sig`
        are pushed (if needed) just past the BH critical value, every other gene is pulled back (if needed)
        to c_sub times the BH line at its own rank, which keeps the evidence ordering but not the call.
        A gene moves along its own path a * (kappa, lrho), a = 1 being the prediction.  [v13] eligible: (G,) bool,
        the genes that may be among the top `n_sig` (the genes with a predicted shift; without it a gene that only
        got its one expressing cell from min_one could be amplified into an induction that nothing predicts).
        d_max: largest change of a gene's mean (log1p CP10k) that an amplification may cost; a call that is out of
        reach of the n cells, or needs more than d_max, is not attempted and the gene keeps its prediction.
        Returns (a, info)."""
        G = self.G
        allg = torch.arange(G, device=self.dev)
        z = self.zscore(allg, self.marginal(allg, kappa, lrho, n))
        az = z.abs()
        sc = az if score is None else score
        order = torch.argsort(sc, descending=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(G, device=self.dev)
        K = int(max(0, min(round(n_sig), G)))
        nrm = torch.distributions.Normal(torch.zeros((), dtype=torch.float64, device=self.dev),
                                         torch.ones((), dtype=torch.float64, device=self.dev))
        k1 = (rank + 1).to(torch.float64)
        p_floor = torch.clamp(c_sub * alpha * k1 / G, max=0.999)
        z_cap = nrm.icdf(1.0 - p_floor / 2.0)
        z_top = float(nrm.icdf(torch.tensor(1.0 - alpha * max(K, 1) / (2.0 * G), dtype=torch.float64, device=self.dev))) * m_top
        want = torch.where(rank < K, torch.full_like(az, z_top), z_cap)
        moved = (kappa != 0) | (lrho != 0)
        if not amplify:
            up = torch.zeros_like(moved)
        elif eligible is None:
            up = (rank < K) & (az < z_top) & moved
        else:
            # [v13] the calls the prediction already has count (whatever gene makes them); the missing ones are
            # raised among the eligible genes, strongest evidence first
            need = K - (int((az >= z_top).sum()) if have is None else int(have))       # have: counted on rendered cells
            up = torch.zeros_like(moved)
            cand = moved & eligible & (az < z_top)
            if need > 0 and bool(cand.any()):
                top = torch.topk(torch.where(cand, sc, torch.full_like(sc, -1.0)), min(need, G))
                up[top.indices[top.values >= 0]] = True
        dn = (rank >= K) & (az > z_cap) if shrink else torch.zeros_like(moved)
        adj = torch.nonzero(up | dn).squeeze(1)
        a = torch.ones(G, device=self.dev, dtype=torch.float64)
        if adj.numel():
            k0, r0, w, isup = kappa[adj], lrho[adj], want[adj], up[adj]
            w = torch.where(isup, torch.full_like(w, z_top), w)
            amax = torch.minimum(torch.full_like(k0, a_max), self.KMAX / k0.abs().clamp(min=1e-12))
            amax = torch.minimum(amax, 10.0 / r0.abs().clamp(min=1e-12)).clamp(min=1.0)
            lo = torch.where(isup, torch.ones_like(k0), torch.zeros_like(k0))
            hi = torch.where(isup, amax, torch.ones_like(k0))
            # [v13] a call that the n cells cannot reach is not attempted (the gene keeps its prediction)
            ok = ~isup | (self.zscore(adj, self.marginal(adj, k0 * amax, r0 * amax, n)).abs() >= w)
            for _ in range(iters):
                mid = (lo + hi) / 2
                zz = self.zscore(adj, self.marginal(adj, k0 * mid, r0 * mid, n)).abs()
                below = zz < w
                lo = torch.where(below, mid, lo)
                hi = torch.where(below, hi, mid)
            # top genes end just above their critical value, the others just below their cap
            if d_max is not None:
                m0 = self.marginal(adj, k0, r0, n).to(torch.float64).mean(1)
                m1 = self.marginal(adj, k0 * hi, r0 * hi, n).to(torch.float64).mean(1)
                ok = ok & (~isup | ((m1 - m0).abs() <= float(d_max)))
            a[adj] = torch.where(ok, torch.where(isup, hi, lo), torch.ones_like(hi))
            adj = adj[a[adj] != 1.0]
        return a, {"adjusted": adj, "a": a[adj], "n_up": int(up.sum()), "n_down": int(dn.sum()), "K": K, "z": z}

    # ---------------------------------------------------------------- one perturbation
    @torch.no_grad()
    def n_calls(self, x: torch.Tensor, alpha: float = 0.05) -> int:
        """Number of genes that a two-sided rank test of the cells x (n, G; CP10k) against the control cells
        calls after Benjamini-Hochberg at `alpha`."""
        G = self.G
        y = torch.log1p(x.to(torch.float32)).T.contiguous()
        z = self.zscore(torch.arange(G, device=self.dev), y).to(torch.float64)
        p = torch.special.erfc(z.abs() / math.sqrt(2.0))
        ps = torch.sort(p).values
        k = torch.arange(1, G + 1, device=self.dev, dtype=torch.float64)
        ok = torch.nonzero(ps <= alpha * k / G).squeeze(1)
        return int(ok[-1]) + 1 if ok.numel() else 0

    @torch.no_grad()
    def render(self, cell_idx: torch.Tensor, target_mean: torch.Tensor, *args, floor: dict | None = None,
               squeeze: dict | None = None, target_col: int | None = None,
               generator: torch.Generator | None = None, return_info: bool = False, **kw):
        """One perturbation (see _render).  [v13] floor = {"k": 1, ...}: count floor.  A perturbation that enters the
        effect-size and DE metrics has at least one called gene, so a prediction whose rendered cells give a rank
        test fewer than k calls is rendered again with the missing calls raised: the genes with a predicted shift
        that are closest to the line move along their own path just past it (control_calls, amplify only; the
        other keys of `floor` are its options, e.g. d_max).  Predictions that already have k calls, whatever
        gene makes them, are returned as they are.
        [v14] squeeze = {"passes": 2, ...}: evidence squeeze.  A scorer that clips adjusted p-values (cell-eval: at
        1e-10) cannot tell the genes beyond the clip apart, and a prediction for a strong target puts hundreds of
        genes there, the surest and the least sure of them tied.  The rank evidence |z| of the rendered cells
        against the basal cells is measured; the genes beyond z_lo keep their order and are spread evenly over
        (z_lo, z_hi) just below the clip, and the cells are rendered again with the same draws (see _render).
        The means stay where they were: the part of its shift that a squeezed gene's path no longer carries is
        handed to its tails, the common offset of the plain rendering is kept, and if the means still end further
        from their targets than before, the plain cells are returned.  target_col: column of the knocked-down
        gene, which keeps its evidence."""
        if not floor and not squeeze:
            return self._render(cell_idx, target_mean, *args, generator=generator, return_info=return_info, **kw)
        state = generator.get_state() if generator is not None else None
        x, info = self._render(cell_idx, target_mean, *args, generator=generator, return_info=True, **kw)
        out = (x, info) if return_info else x
        if floor:
            opts = dict(floor)
            K = int(opts.pop("k", 1))
            have = self.n_calls(x, float(opts.get("alpha", 0.05)))
            if have < K:
                if state is not None:
                    generator.set_state(state)                                  # same draws: only the raised genes differ
                kw = dict(kw, n_sig=K, kc=dict({"shrink": False, "have": have}, **opts))
                return self._render(cell_idx, target_mean, *args, generator=generator, return_info=return_info, **kw)
        if squeeze:
            # [v14] the rank evidence of the cells just rendered is measured, and the genes beyond z_lo
            # are rendered again with their evidence spread over (z_lo, z_hi) (see _render).  `passes` > 1: the
            # difference between the evidence planned and the evidence found is fed back and the cells rendered again.
            allg = torch.arange(self.G, device=self.dev)
            zr = self.zscore(allg, torch.log1p(x.to(torch.float32)).T.contiguous()).to(torch.float64).abs()
            squeeze = dict(squeeze)
            # the band: its top sits `margin` below the |z| at which the 100th of G p-values reaches the clip after
            # Benjamini-Hochberg (6.9 on an 18,000-gene panel), its bottom `width` below that
            if "z_hi" not in squeeze:
                squeeze["z_hi"] = float(_norm_isf(float(squeeze.get("clip", 1e-10)) * 100.0 / (2.0 * self.G))) - float(squeeze.get("margin", 0.3))
            if "z_lo" not in squeeze:
                squeeze["z_lo"] = squeeze["z_hi"] - float(squeeze.get("width", 1.6))
            if squeeze.pop("exempt_target", True) and target_col is not None and int(target_col) >= 0:
                ex = torch.zeros(self.G, dtype=torch.bool, device=self.dev)
                ex[int(target_col)] = True                                   # the knocked-down gene keeps its evidence
                squeeze["exempt"] = ex
            if bool((zr > float(squeeze["z_lo"])).any()):
                x0, info0 = x, info
                corr = None
                # the common offset of the plain rendering is kept: the means of all genes stay where they were
                off0 = float(info["offset"]) if squeeze.get("keep_offset", True) else None
                P = int(squeeze.get("passes", 2))
                for it in range(P):
                    if state is not None:
                        generator.set_state(state)
                    x, info = self._render(cell_idx, target_mean, *args, generator=generator, return_info=True,
                                           squeeze=dict(squeeze, z_real=zr, corr=corr), fixed_offset=off0, **kw)
                    sq = info["squeeze"]
                    if it == P - 1 or not sq or sq.get("sel") is None:
                        break
                    # what the cells show against what the ideal marginals promised.  The difference is mostly not
                    # the gene's own doing (the tails of all moved genes sit in a common set of cells, whose
                    # normalisation moves every other gene in them), so it is kept as a constant of the gene
                    sel = sq["sel"]
                    z_now = self.zscore(sel, torch.log1p(x[:, sel].to(torch.float32)).T.contiguous()).to(torch.float64).abs()
                    corr = sq["corr"].clone()
                    corr[sel] = corr[sel] + (z_now - sq["z_plan"])
                # guard: the squeeze may not cost anything in the means.  Where the spread exponent ran into its
                # bound and the means are left further from their targets than before, the plain cells are returned
                if float(info["err"].abs().mean()) > float(info0["err"].abs().mean()) + float(squeeze.get("err_tol", 1e-4)):
                    x, info = x0, dict(info0, squeeze={"n": 0, "guard": True})
                out = (x, info) if return_info else x
        return out

    @torch.no_grad()
    def _render(self, cell_idx: torch.Tensor, target_mean: torch.Tensor, theta=0.5,
               tol: float = 1e-4, iters: int = 6, generator: torch.Generator | None = None,
               fix_common: bool = True, return_info: bool = False, min_one: bool | str = True,
               n_sig: float | None = None, kc: dict | None = None, tie_lfc: torch.Tensor | None = None,
               rho_cap: float | None = None, scale_shift: torch.Tensor | None = None, tail: float = 0.0,
               common_offset=None, offset_never: str = "skip", squeeze: dict | None = None,
               fixed_offset: float | None = None):
        """cell_idx: (n,) control cells that donate their rank structure.  target_mean: (G,) desired
        mean log1p(CP10k).  theta: share of the mean shift carried by the rank distortion (0 = scale the
        expressing cells only, 1 = Lehmann distortion alone; a pair = (up, down)); the rest is a per-gene
        scale of the expressing cells.  n_sig: if given, the number of genes a rank test should call
        (see control_calls).  rho_cap: largest log count scale a changed gene may need; a gene that would
        need more (a strong predicted increase of a gene that almost no basal cell expresses) keeps its
        rank distortion and gets the mean that this scale reaches.  [v12] scale_shift: (G,) part of the shift
        that the rank distortion does not see; with tail > 0 it is carried by the tails of the gene over the
        rendered cells (up: the top `tail` fraction of the cells is raised; down: the lowest expressing
        cells are lowered), where it moves the mean but hardly a rank against the control cells.
        common_offset = (phi, tau): the common step c that the targets leave after the per-cell
        normalisation is closed, beyond the dead zone |c| <= tau and by the share phi, with one fold change
        of all genes; offset_never says what happens on a panel with never-detected genes, whose fold
        change is fixed at 0: "skip" = no offset, "neg" = only an offset that keeps every other gene below
        them, "all" = no restriction.  [v14] squeeze: options and measurements of the evidence squeeze (see
        render and the block below); fixed_offset: the common offset to use instead of deriving one.
        Returns (n, G) float32 CP10k values (rows sum to 1e4)."""
        n = cell_idx.numel()
        G = self.G
        mu = self.mu.to(torch.float64)
        tgt = torch.clamp(target_mean.to(torch.float64), min=0.0)
        tgt = torch.where(self.nnz > 0, tgt, torch.zeros_like(tgt))       # never-detected genes stay silent
        changed = torch.nonzero((tgt - mu).abs() > tol).squeeze(1)
        kappa = torch.zeros(G, device=self.dev, dtype=torch.float64)
        if scale_shift is None:
            if changed.numel():
                kappa[changed] = self.solve_kappa(changed, tgt[changed], n)
        else:
            rt = torch.clamp(tgt - scale_shift.to(torch.float64), min=0.0)      # what the rank distortion sees
            ch = torch.nonzero(((rt - mu).abs() > tol) & (self.nnz > 0)).squeeze(1)
            if ch.numel():
                kappa[ch] = self.solve_kappa(ch, rt[ch], n)
        if isinstance(theta, (tuple, list)):                               # (share for up, share for down)
            kappa = torch.where(kappa >= 0, kappa * float(theta[0]), kappa * float(theta[1]))
        else:
            kappa = kappa * theta
        granted = None
        if min_one:
            # one expressing cell for a detected gene with a positive target, so that its fold change is
            # finite.  "safe" grants an induced cell only where that single cell cannot look like a
            # significant induction to a rank test (gene detected in enough control cells).
            kmin = self.kappa_min_one(n)
            grant = (tgt > 0) & (kmin > kappa)
            if min_one == "safe":
                c = self.nnz.to(torch.float64)
                z1 = (self.nb - c * n + 2.0 * c) / torch.sqrt(n * self.nb * (1.0 + c))
                grant = grant & ((z1 < self.Z_SAFE) | (kmin <= 0))
            kappa = torch.where(grant, kmin, kappa)
            granted = grant
        lrho = torch.zeros(G, device=self.dev, dtype=torch.float64)
        if changed.numel():
            base = rt if (scale_shift is not None and tail > 0) else tgt
            lrho[changed] = self.solve_rho(changed, kappa[changed], base[changed], n)
            if rho_cap is not None:
                # [v11] a mean that the drawn cells cannot hold is not forced: without the cap the iteration below
                # pours nearly all counts of the gene's one expressing cell into it, and the count-weighted common
                # step it removes then hides an error of every other gene (their fold-change order is lost)
                over = changed[lrho[changed] > float(rho_cap)]
                if over.numel():
                    lrho[over] = float(rho_cap)
                    reach = self.marginal(over, kappa[over], lrho[over], n).to(torch.float64).mean(1)
                    tgt = tgt.clone()
                    tgt[over] = torch.minimum(tgt[over], reach)
                    if scale_shift is not None:
                        scale_shift = scale_shift.clone()
                        scale_shift[over] = 0.0
        allg = torch.arange(G, device=self.dev)
        kinfo = None
        sq_info = None
        if n_sig is not None:
            a, kinfo = self.control_calls(kappa, lrho, n, float(n_sig), eligible=(tgt - mu).abs() > tol, **(kc or {}))
            adj = kinfo["adjusted"]
            if adj.numel():
                kappa = kappa * a
                lrho = lrho * a
                tgt = tgt.clone()
                tgt[adj] = self.marginal(adj, kappa[adj], lrho[adj], n).to(torch.float64).mean(1)
        mdn = None
        if squeeze and (scale_shift is None or tail > 0):
            # [v14] evidence squeeze.  The scorer clips adjusted p-values at 1e-10, so every gene whose
            # rank evidence is beyond that line is tied with every other one.  The genes whose |z| (ideal marginal,
            # tails included, against the control cells) exceeds z_lo are spread evenly over (z_lo, z_hi) in their
            # own order: each moves back along its path (amplitude a < 1 of both the rank distortion and the count
            # scale) and the part of its mean shift that the path no longer carries is handed to the tails of the
            # rendered cells, where a unit of mean costs the least rank evidence.  The amplitude is read off a grid
            # of ideal marginals with the tails applied.  A gene that cannot get below z_hi (its down shift does
            # not fit into the lowest `tail_down` expressing cells) is left as it is; `exempt` genes too.
            zl, zh = float(squeeze.get("z_lo", 5.3)), float(squeeze.get("z_hi", 6.9))
            if tail <= 0:
                tail = float(squeeze.get("tail", 0.3))
            m_up = max(1, min(int(round(tail * n)), n - 1))
            m_d1 = max(m_up, min(int(round(float(squeeze.get("tail_down", 0.5)) * n)), n - 1))
            capf = float(squeeze.get("cap", 0.9))
            ssh = torch.zeros(G, device=self.dev, dtype=torch.float64) if scale_shift is None else scale_shift.to(torch.float64)
            ssh = torch.where(tgt > 0, ssh, torch.zeros_like(ssh))
            M1 = self.marginal(allg, kappa, lrho, n).to(torch.float64)
            zq = self.zscore(allg, self.tails_ideal(M1, ssh, m_up, m_up)[0]).abs()
            # z_real: |z| of the cells of the plain rendering (per-cell normalisation, common offset and spread
            # included); the difference to the ideal marginal is taken to stay with the gene as it moves
            zr = squeeze.get("z_real")
            zr = zq if zr is None else zr.to(torch.float64)
            corr = squeeze.get("corr")
            corr = (zr - zq) if corr is None else corr.to(torch.float64)
            pick = (zr > zl) & ((kappa != 0) | (lrho != 0)) & (tgt > 0)
            if granted is not None:
                pick = pick & ~granted
            ex = squeeze.get("exempt")
            if ex is not None:
                pick = pick & ~ex.to(pick.device)
            sel = torch.nonzero(pick).squeeze(1)
            sq_info = {"n": int(sel.numel())}
            if sel.numel():
                z1, cs = zq[sel], corr[sel]
                zb = zr[sel]                                                  # evidence of the plain rendering
                rnk = torch.argsort(torch.argsort(zb)).to(torch.float64)
                want_r = torch.minimum(zb, zl + (zh - zl) * (rnk + 0.5) / sel.numel())
                k0, r0 = kappa[sel], lrho[sel]
                total = M1[sel].mean(1) + ssh[sel]                           # the mean the gene ends at
                A = int(squeeze.get("grid", 13))
                grid = torch.linspace(0.0, 1.0, A, device=self.dev, dtype=torch.float64)

                def at(aa):
                    """(|z| with the tails applied, fits) at amplitude aa (g,)"""
                    Ma = self.marginal(sel, k0 * aa, r0 * aa, n).to(torch.float64)
                    load = total - Ma.mean(1)
                    Mt, cap = self.tails_ideal(Ma, load, m_up, m_d1)
                    return self.zscore(sel, Mt).abs(), (load >= 0) | (-load <= capf * cap), load

                Z, OK = [], []
                for j in range(A):
                    z_, ok_, _ = at(grid[j].expand(sel.numel()))
                    Z.append(z_); OK.append(ok_)
                Z = torch.stack(Z); OK = torch.stack(OK)                      # (A, g)
                Z[A - 1] = z1; OK[A - 1] = True                               # the gene as it is
                Z = Z + cs[None]                                              # evidence expected of the cells
                want = want_r
                jj = torch.arange(A, device=self.dev)[:, None]
                good = OK & (Z <= want[None] + 1e-9)
                j_hit = torch.where(good, jj, torch.full_like(jj, -1).expand_as(good)).max(0).values   # largest a that is low enough
                zmin = torch.where(OK, Z, torch.full_like(Z, float("inf")))
                j_min = zmin.argmin(0)
                none = j_hit < 0
                j_sel = torch.where(none, torch.where(zmin.min(0).values <= zh, j_min, torch.full_like(j_min, A - 1)), j_hit)
                a = grid[j_sel]
                # between the grid point that is low enough and the next one: linear in a
                j_nx = (j_sel + 1).clamp(max=A - 1)
                g_ix = torch.arange(sel.numel(), device=self.dev)
                zA, zB = Z[j_sel, g_ix], Z[j_nx, g_ix]
                inter = (~none) & (j_nx > j_sel) & OK[j_nx, g_ix] & (zB > want) & (zA < want)
                a = torch.where(inter, a + (want - zA) / (zB - zA).clamp(min=1e-9) / (A - 1), a)
                z_pl, ok_pl, load = at(a)
                bad = ~ok_pl                                                  # interpolated point does not fit: grid point
                if bool(bad.any()):
                    a = torch.where(bad, grid[j_sel], a)
                    z_pl, ok_pl, load = at(a)
                moved = a < 1.0
                kappa[sel] = torch.where(moved, k0 * a, k0)
                lrho[sel] = torch.where(moved, r0 * a, r0)
                scale_shift = ssh.clone()
                scale_shift[sel] = torch.where(moved, load, ssh[sel])
                mdn = torch.full((G,), m_up, device=self.dev, dtype=torch.int64)
                mdn[sel[moved]] = m_d1
                sq_info.update({"sel": sel, "a": a, "want": want_r, "z0": zb, "z_plan": torch.where(moved, z_pl, z1) + cs, "corr": corr})
        if tie_lfc is not None:
            # infinitesimal log2 fold change on top of the target, carried by the count scale alone: it orders
            # the fold changes of genes without a predicted change and leaves the rank tests where they are
            tgt = torch.log1p(torch.expm1(tgt) * torch.exp2(tie_lfc.to(torch.float64)))
        Y = self.quantiles(allg, kappa, n)                                   # (G, n) sorted
        Ls = self.L[cell_idx]
        jitter = torch.rand(Ls.shape, device=self.dev, generator=generator) * 1e-6
        order = torch.argsort(Ls + jitter, dim=0)
        rank = torch.empty_like(order)
        rank.scatter_(0, order, torch.arange(n, device=self.dev)[:, None].expand(n, G))
        X0 = torch.expm1(torch.gather(Y.T, 0, rank).to(torch.float64))       # (n, G)
        live = tgt > 0
        X0 = X0 * live[None]
        if scale_shift is not None and tail > 0:
            # [v12] `scale_shift` is carried by the tails of the rendered cells of the gene.  Up: the log values
            # of the top `tail` fraction of the cells are raised.  Down: the lowest expressing cells (at most
            # the same number) are lowered towards a tiny positive value, lowest first (they stay above the zeros).
            sft = torch.where(live, scale_shift.to(torch.float64), torch.zeros_like(tgt))
            m = max(1, min(int(round(tail * n)), n - 1))
            gu = torch.nonzero(sft > tol).squeeze(1)
            gd = torch.nonzero(sft < -tol).squeeze(1)
            if gu.numel():
                e = torch.exp(lrho[gu])[None]
                top = torch.topk(torch.log1p(X0[:, gu] * e), m, dim=0)
                v = top.values
                expr = v > 0
                add = sft[gu] * n / expr.sum(0).clamp(min=1).to(torch.float64)
                Xg = X0[:, gu]
                Xg.scatter_(0, top.indices, torch.expm1(torch.where(expr, v + add[None], v)) / e)
                X0[:, gu] = Xg
            if gd.numel():
                e = torch.exp(lrho[gd])[None]
                srt = torch.sort(torch.log1p(X0[:, gd] * e), dim=0)
                v = srt.values
                expr = v > 0
                pos = torch.cumsum(expr.to(torch.int64), 0) - 1               # position among the expressing cells
                take = ((-sft[gd] * n)[None] - (torch.cumsum(v, 0) - v)).clamp(min=0.0)
                take = torch.minimum(take, v) * (expr & (pos < (m if mdn is None else mdn[gd][None])))
                Xg = X0[:, gd]
                Xg.scatter_(0, srt.indices, torch.expm1(torch.where(expr, (v - take).clamp(min=1e-3), v)) / e)
                X0[:, gd] = Xg
        logX0 = torch.log(X0)                                                # -inf at zeros
        lr = lrho.clone()                                                    # log count-scale per gene

        def inner(spread: float, lr: torch.Tensor, n_it: int):
            """Per-gene count scale for a given common spread exponent; returns (X, lr, m, common)."""
            Xs = X0 if spread == 1.0 else torch.exp(spread * logX0)
            common = torch.zeros((), device=self.dev, dtype=torch.float64)
            for it in range(n_it + 1):
                X = Xs * torch.exp(lr)[None]
                X = X * (1e4 / X.sum(1, keepdim=True).clamp(min=1e-12))
                m = torch.log1p(X).mean(0)
                # Newton step on log(mean) as a function of the log scale (slope sens/m in (0, 1])
                sens = (X / (1.0 + X)).mean(0)
                ok = live & (m > 0) & (sens > 0)
                step = torch.where(ok, m * torch.log(tgt.clamp(min=1e-300) / m.clamp(min=1e-300)) / sens.clamp(min=1e-300),
                                   torch.zeros_like(m)).clamp(-4.0, 4.0)
                # a common factor of all genes is cancelled by the per-cell normalisation; what is left of
                # it at convergence measures how far the targets are from a composition that sums to 1e4
                w = X.mean(0) * ok
                common = (step * w).sum() / w.sum().clamp(min=1e-300)
                if it == n_it:
                    break
                lr = lr + step - common
            return X, lr, m, float(common)

        X, lr, m, c0 = inner(1.0, lr, iters)
        spread = 1.0
        off = 0.0
        if common_offset is not None or fixed_offset is not None:
            # [v12] close the common step by a fold change of all genes instead of the spread of the counts
            if fixed_offset is not None:                                   # [v14] the offset of an earlier rendering
                off = float(fixed_offset)
            else:
                phi, tau = float(common_offset[0]), float(common_offset[1])
                off = -math.copysign(phi * max(abs(c0) - tau, 0.0), c0)
                if offset_never != "all" and bool((self.nnz == 0).any()):
                    off = 0.0 if offset_never == "skip" else min(off, 0.0)
            if off != 0.0:
                tgt = torch.log1p(torch.expm1(tgt) * math.exp(off))
                X, lr, m, c0 = inner(1.0, lr, max(3, iters // 2))
        if fix_common and abs(c0) > 1e-5:
            # one scalar degree of freedom (within-gene spread of the counts) absorbs the common residual
            s_prev, c_prev = 1.0, c0
            spread = float(min(max(1.0 - 4.0 * c0, 0.6), 1.4))
            for _ in range(4):
                X, lr, m, c1 = inner(spread, lr, max(3, iters // 2))
                if abs(c1) < 2e-5 or c1 == c_prev:
                    break
                s_new = spread - c1 * (spread - s_prev) / (c1 - c_prev)
                s_prev, c_prev = spread, c1
                spread = float(min(max(s_new, 0.5), 1.6))
                if spread == s_prev:
                    break
            else:
                X, lr, m, c1 = inner(spread, lr, max(3, iters // 2))
        if return_info:
            return X.to(torch.float32), {"kappa": kappa, "log_rho": lr, "lrho0": lrho, "err": (m - tgt), "spread": spread,
                                         "common": c0, "target": tgt, "calls": kinfo, "offset": off, "squeeze": sq_info}
        return X.to(torch.float32)
