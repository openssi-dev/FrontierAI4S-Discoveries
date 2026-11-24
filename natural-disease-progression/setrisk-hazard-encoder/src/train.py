"""Training / cross-validation driver.

CV protocol: ICD-10-era training patients are split in K hash folds; a fold model is trained on the
other folds plus every ICD-9-era patient and scored on its held-out fold with the official panel
rules. Validation is scored with every fold model (selection only, never training).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (HORIZONS, TEST17, Split, TokenStore, alias_table, all_disease, demo_features_first, fast_panel,  # noqa: E402
                  horizon_labels,
                  fold_of, num_slots, summarize)
from model import SetRisk  # noqa: E402

# research tree (caches, teacher targets, logs); NDP_ROOT replays the pipeline in another directory
ROOT = Path(os.environ.get("NDP_ROOT", "/workspace/research"))
DEFAULT = dict(
    d=192, layers=2, heads=4, n_query=4, width=512, res_blocks=1, drop=0.2, in_drop=0.1, attn_drop=0.1,
    shape_rank=8, ple=True, parent=True, max_len=512,
    epochs=12, batch=256, lr=1.5e-3, wd=0.02, warmup=0.05, ema=0.998, seed=0,
    era_mode="mask", ambig_thr=0.5, elig_weight=1.0, panel_weight=1.0, h365_weight=1.0,
    death_weight=1.0, folds=5, run_folds=None, eval_every=1, bucket=1, groups=4,
    pseudo=0.0, pseudo_batch=256, tok_drop=0.0, stop_ep=None, alias=False, label_attn=False,
    experts=1, phen=0.0, phen_batch=256, phen_q=0.5, phen_link=False, phen_src="real",
    pre_ep=0, pre_batch=512, phen_main=0.0, tok_drop_mode="fixed", phen_inc="neg", phen_attn=False, tta=0,
    late=None, late_w=1.0, era_buckets=None, dom_split=False, code_dropout=0.0, towers=False, mix_loss=0.0,
    mtm=0.0, mtm_q=0.25, tower_drop=0.0, kd=0.0, rank=0.0, grp=0.0, grp_init=0.0, loss_mode="cum", tok_drop_ty=None, dis_bal=0.0, dom_rank=0, era9_w=1.0, phen_inc_h=None, tower_streams=False, stream_seed=None, phen_mix=1.0, distill=0.0, soft=None, xdom=0.0, selfd=0.0, selfd_ramp=1.0, xkd=0.0, distill_end=None, sam=0.0, sub10=1.0, sub9=1.0,
    mag_rank=0, mag_par=False, mag_tie=False, phen_attn_in=False,
    nxt=0.0, nxt_min=50, nxt_types=None,
)


def bce_from_logH(logH: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    H = torch.exp(logH)
    logp = torch.where(H < 1e-4, logH, torch.log(-torch.expm1(-H.clamp(min=1e-4))))
    return -(y * logp) + (1 - y) * H


class Trainer:
    def __init__(self, cfg: dict, device="cuda"):
        self.cfg = cfg
        self.soft = None
        self.soft10 = None
        self.teacher, self.prog, self._q = None, 0.0, None      # selfd (online self-distillation)
        self.dev = torch.device(device)
        man = json.loads(Path("/workspace/data/manifest.json").read_text())
        self.diseases = man["scored_diseases"]
        art = json.loads((ROOT / "cache/artifacts.json").read_text())
        self.n_vocab = max(art["vocab"].values()) + 1
        self.n_pvocab = max(art["pvocab"].values()) + 1
        self.num_slot = num_slots(art)
        self.alias = alias_table(art)
        # read-out structure options (`mag_par`, `mag_tie`): ICD-10 chapter / two-character block of
        # every scored category, and the vocabulary id of its diagnosis token (0 = not in the vocabulary)
        par = sorted({d[:1] for d in self.diseases}) + sorted({d[:2] for d in self.diseases})
        self.par_idx = np.array([[par.index(d[:2]), par.index(d[:1])] for d in self.diseases] + [[len(par)] * 2])
        self.tie_kid = np.array([art["vocab"].get("D:" + d, 0) for d in self.diseases])
        self.tr = Split(ROOT / "cache/train", self.diseases)
        self.va = Split(ROOT / "cache/val", self.diseases)
        self.va_store = TokenStore(self.va.tok, self.va.n, self.dev, cfg["max_len"])
        self.va_demo = torch.from_numpy(self.va.demo).to(self.dev)
        L = self.tr.lab
        era10 = self.tr.era10
        self.use_pseudo = cfg.get("pseudo", 0.0) > 0
        if self.use_pseudo:
            # pseudo-index examples (history truncated at the end of the earlier stay) are rows N..2N-1
            N = self.tr.n
            tokf = np.load(ROOT / "cache/train/tok_first.npz")
            tok = {k: np.concatenate([self.tr.tok[k], tokf[k] + (N if k == "si" else 0)]) for k in self.tr.tok}
            self.tr_store = TokenStore(tok, 2 * N, self.dev, cfg["max_len"])
            self.tr_demo = torch.from_numpy(np.concatenate([self.tr.demo, demo_features_first(self.tr.s)])).to(self.dev)
            self.P = np.load(ROOT / "cache/train/pseudo.npz")
        else:
            self.tr_store = TokenStore(self.tr.tok, self.tr.n, self.dev, cfg["max_len"])
            self.tr_demo = torch.from_numpy(self.tr.demo).to(self.dev)
        self.nxt_Y = None
        if float(cfg.get("nxt", 0.0)) > 0:
            # H44 "next-stay content" targets of the pseudo-index rows (training partition only, never an
            # input, head not shipped). For the history truncated at the end of the earlier stay: which parent
            # codes (lab items, drug products, diagnosis groups) that are absent from that history are
            # recorded during the next stay, i.e. the index stay of the same training patient? Built
            # from the patients' own cutoff-bounded tokens; a parent that is already in the pseudo
            # history is not a target for that row ("incident" content, like the disease targets).
            assert self.use_pseudo, "nxt needs the pseudo-index rows"
            N, Pn, t = self.tr.n, self.n_pvocab, self.tr.tok
            sel = (t["cnt"][:, 1] > 0) & np.isin(t["ty"], cfg.get("nxt_types") or [1, 2, 3, 4])
            a_ = np.unique(t["si"][sel].astype(np.int64) * Pn + t["pid"][sel])
            b_ = np.unique(tokf["si"].astype(np.int64) * Pn + tokf["pid"])
            new = np.setdiff1d(a_, b_, assume_unique=True)
            c = np.bincount(new % Pn, minlength=Pn)
            c[0] = 0
            cols = np.flatnonzero(c >= int(cfg.get("nxt_min", 50)))
            col_of = np.full(Pn, -1, np.int64)
            col_of[cols] = np.arange(len(cols))
            Y, S = np.zeros((N, len(cols)), bool), np.zeros((N, len(cols)), bool)
            j = col_of[new % Pn]
            Y[(new // Pn)[j >= 0], j[j >= 0]] = True
            j = col_of[b_ % Pn]
            S[(b_ // Pn)[j >= 0], j[j >= 0]] = True
            self.nxt_Y, self.nxt_seen = torch.from_numpy(Y).to(self.dev), torch.from_numpy(S).to(self.dev)
            self.nxt_np = (Y, S)
            print(f"nxt: {len(cols)} target parents, {Y.sum() / N:.1f} incident per pseudo row, "
                  f"{(~S).mean():.3f} of cells valid", flush=True)
        # incidence ratio ICD-9 era / ICD-10 era per disease (365 d, valid cells)
        y365, m365 = L["y"][:, :, -1].astype(np.float64), L["mask"][:, :, -1].astype(np.float64)
        r10 = (y365[era10] * m365[era10]).sum(0) / np.maximum(m365[era10].sum(0), 1)
        r9 = (y365[~era10] * m365[~era10]).sum(0) / np.maximum(m365[~era10].sum(0), 1)
        self.rate10, self.rate9 = r10, r9
        self.ratio = r9 / np.maximum(r10, 1e-6)
        self.folds = fold_of(self.tr.ids, cfg["folds"])
        if cfg.get("phen", 0.0) > 0:
            # diagnosis token -> scored disease families it belongs to (index D = none); raw ICD-9
            # codes through the train-derived candidate map. Only used to build auxiliary targets.
            D = len(self.diseases)
            di = {d: i for i, d in enumerate(self.diseases)}
            amb = json.loads((ROOT / "cache/icd9_ambig_map.json").read_text())
            k2d = np.full((self.n_vocab, 3), D, np.int64)
            for k, i in art["vocab"].items():
                if not k.startswith("D:"):
                    continue
                c = k[2:]
                cands = [di[x] for x in amb.get(c, []) if x in di][:3] if c.startswith("ICD9:") else \
                    ([di[c]] if c in di else [])
                k2d[i, :len(cands)] = cands
            self.k2d = torch.from_numpy(k2d).to(self.dev)
            nd = np.ones(self.n_pvocab, bool)           # parent ids of lab items / drug products
            nd[0] = False
            for k, i in art["pvocab"].items():
                if k.startswith("DP"):
                    nd[i] = False
            self.nd_parent = torch.from_numpy(nd).to(self.dev)
        self.build_weights()
        y, m, dy, dm = L["y"], L["mask"], L["death_y"], L["death_mask"]
        N = self.tr.n
        late = [float(x) for x in (cfg.get("late") or [])]
        if late:   # training-only follow-up horizons beyond 365 d (same public label rule)
            yl, ml, dyl, dml = horizon_labels(L, late)
            y, m = np.concatenate([y, yl], 2), np.concatenate([m, ml], 2)
            dy, dm = np.concatenate([dy, dyl], 1), np.concatenate([dm, dml], 1)
        # training-only label domains (one row of nuisance offsets each in the hazard head).
        # era_buckets: ICD-9-era rows are split by follow-up length, a proxy for how long after the
        # cutoff ICD-10 coding (and with it the recording of most scored families) starts.
        dom, z = [], np.zeros(N, bool)
        eb = cfg.get("era_buckets")
        split = cfg["era_mode"] == "offset" and (bool(cfg.get("dom_split")) or bool(eb))

        def era9_domains(t):
            if not eb:
                return [~era10]
            b = np.digitize(np.nan_to_num(t, nan=0.0), eb)
            return [~era10 & (b == k) for k in range(len(eb) + 1)]
        if cfg["era_mode"] == "offset":
            for c in era9_domains(L["obs_dx"]):
                dom.append(np.r_[c, z] if self.use_pseudo else c)
        self.dom9_cols = list(range(len(dom)))          # domains initialised with the ICD-9 recording ratio
        if self.use_pseudo:
            P = {k: self.P[k] for k in ("y", "mask", "death_y", "death_mask", "has")}
            if late:
                PL = np.load(ROOT / "cache/train/pseudo_late.npz")
                ph = [float(x) for x in PL["horizons"]]      # built by: python src/pseudo.py --late ...
                cols = [ph.index(h) for h in late]
                P["y"] = np.concatenate([P["y"], PL["y"][:, :, cols]], 2)
                P["mask"] = np.concatenate([P["mask"], PL["mask"][:, :, cols]], 2)
                P["death_y"] = np.concatenate([P["death_y"], PL["death_y"][:, cols]], 1)
                P["death_mask"] = np.concatenate([P["death_mask"], PL["death_mask"][:, cols]], 1)
            ok = (self.Wnp > 0)[..., None]            # post-index cells obey the same era rule as real labels
            pm = ((P["mask"] & 1) | ((P["mask"] >> 1) & ok)).astype(np.uint8)
            y, m = np.concatenate([y, P["y"]]), np.concatenate([m, pm])
            dy, dm = np.concatenate([dy, P["death_y"]]), np.concatenate([dm, P["death_mask"]])
            self.Wnp = np.concatenate([self.Wnp, np.ones_like(self.Wnp)])
            if split:   # pseudo-index rows: ICD-10-era patients, and ICD-9-era ones (by bucket)
                g2 = np.clip(np.nan_to_num(self.tr.s["dis1"] - self.tr.s["dis2"], nan=0.0), 0, None)
                dom.append(np.r_[z, era10])
                for c in era9_domains(L["obs_dx"] + g2):
                    self.dom9_cols.append(len(dom))
                    dom.append(np.r_[z, c])
            else:
                dom.append(np.r_[z, np.ones(N, bool)])
            self.pseudo_has = P["has"]
        self.grp_M = None
        if cfg.get("grp", 0.0) > 0:
            # group factors: first new record of ANY scored disease, and of any disease of one ICD
            # chapter (>= 3 members), at every horizon; valid like a member disease (case, or a
            # member at risk with a known negative). Derived from the training labels only.
            D = len(self.diseases)
            groups = [np.ones(D, bool)] + [g for g in (np.array([d[0] == c for d in self.diseases])
                                                       for c in sorted({d[0] for d in self.diseases})) if g.sum() >= 3]
            pos = (y > 0) & (m > 0)
            neg = (m > 0) & ~(y > 0)
            yg = np.stack([pos[:, g].any(1) for g in groups], 1)
            mg = yg | np.stack([neg[:, g].any(1) for g in groups], 1)
            self.grp_M = np.stack(groups, 1).astype(np.float32)             # [D, G]
            self.yg_np, self.mg_np = yg, mg
            self.yg = torch.from_numpy(yg.astype(np.uint8)).to(self.dev)
            self.mg = torch.from_numpy(mg.astype(np.uint8)).to(self.dev)
            del pos, neg
        ev = (y > 0) & (m > 0)                      # mean number of positive horizons per recorded event
        self.int_scale = float(ev.sum() / max(ev.any(-1).sum(), 1))
        self.y = torch.from_numpy(y).to(self.dev)
        self.m = torch.from_numpy(m).to(self.dev)
        self.dy = torch.from_numpy(dy).to(self.dev)
        self.dm = torch.from_numpy(dm).to(self.dev)
        self.W = torch.from_numpy(self.Wnp).to(self.dev)
        self.dom = torch.from_numpy(np.stack(dom, 1).astype(np.float32)).to(self.dev) if dom else None
        sw = np.ones(len(y), np.float32)
        sw[N:] = cfg.get("pseudo", 0.0)
        w9 = float(cfg.get("era9_w", 1.0))          # likelihood weight of ICD-9-era rows (real and pseudo-index)
        if w9 != 1.0:
            sw[np.r_[~era10, ~era10] if self.use_pseudo else ~era10] *= w9
        g = np.where(era10, 0, 1)                   # label domains for the rank term: era x (real | pseudo-index)
        self.rank_dom = torch.from_numpy(np.r_[g, g + 2] if self.use_pseudo else g).to(self.dev)
        self.panel_cols_t = torch.tensor(self.tr.panel_cols, device=self.dev)
        self.sw = torch.from_numpy(sw).to(self.dev)
        # xdom: real ICD-9-era rows, and per disease the share of ICD-10-era first-year records
        # that the ICD-9 era does not record (0 for diseases recorded equally well in both eras)
        self.is9 = torch.from_numpy(np.r_[~era10, z] if self.use_pseudo else ~era10).to(self.dev)
        self.xw = torch.from_numpy((1 - np.clip(self.ratio, 0.0, 1.0)).astype(np.float32)).to(self.dev)

    def build_weights(self):
        cfg, L = self.cfg, self.tr.lab
        n, D = self.tr.n, len(self.diseases)
        W = np.ones((n, D), np.float32)
        era9 = ~self.tr.era10
        if cfg["era_mode"] == "mask":
            ambig = self.ratio < cfg["ambig_thr"]
            W[np.ix_(era9, ambig)] = 0.0
        elif cfg["era_mode"] == "icd10only":
            W[era9] = 0.0
        # panel eligibility: down-weight patients the scorer would exclude for that endpoint
        if cfg["elig_weight"] != 1.0:
            for p, j in enumerate(self.tr.panel_cols):
                W[self.tr.excl[:, p], j] *= cfg["elig_weight"]
        self.Wnp = W
        dw = np.ones(D + 1, np.float32)
        dw[self.tr.panel_cols] = cfg["panel_weight"]
        dw[D] = cfg["death_weight"]
        self.dw = torch.from_numpy(dw).to(self.dev)
        hw = np.ones(len(HORIZONS), np.float32)
        hw[-1] = cfg["h365_weight"]
        hw = hw / hw.mean()
        n_late = len(cfg.get("late") or [])
        if n_late:
            hw = np.r_[hw, np.full(n_late, cfg.get("late_w", 1.0), np.float32)].astype(np.float32)
        self.hw = torch.from_numpy(hw).to(self.dev)

    def prior(self, train_idx: np.ndarray) -> torch.Tensor:
        L = self.tr.lab
        use = train_idx[self.tr.era10[train_idx]]
        y, m = L["y"][use, :, -1].astype(np.float64), L["mask"][use, :, -1].astype(np.float64)
        p = ((y * m).sum(0) + 0.5) / (m.sum(0) + 1.0)
        dp = (L["death_y"][use, -1] * L["death_mask"][use, -1]).sum() / max(L["death_mask"][use, -1].sum(), 1)
        p = np.r_[p, max(dp, 1e-4)]
        if self.grp_M is not None:
            yg, mg = self.yg_np[use][:, :, len(HORIZONS) - 1], self.mg_np[use][:, :, len(HORIZONS) - 1]
            p = np.r_[p, ((yg & mg).sum(0) + 0.5) / (mg.sum(0) + 1.0)]
        return torch.from_numpy(np.log(-np.log1p(-np.clip(p, 1e-6, 0.5)))).float()

    def make_model(self, train_idx):
        cfg = dict(self.cfg)
        cfg["n_era"] = 0 if self.dom is None else self.dom.shape[1]
        cfg["n_grp"] = 0 if self.grp_M is None else self.grp_M.shape[1]
        cfg["n_par"] = int(self.par_idx.max()) if cfg.get("mag_par", False) else 0
        cfg["n_nxt"] = 0 if self.nxt_Y is None else int(self.nxt_Y.shape[1])
        model = SetRisk(self.n_vocab, self.n_pvocab, len(self.diseases), self.num_slot, cfg,
                        self.prior(train_idx), self.alias).to(self.dev)
        if self.nxt_Y is not None:          # bias = log-odds of the target among valid cells of the training rows
            Y, S = self.nxt_np
            rows = train_idx[self.pseudo_has[train_idx]]
            r = (Y[rows].sum(0) + 0.5) / ((~S[rows]).sum(0) + 1.0)
            with torch.no_grad():
                model.nxt.bias.copy_(torch.from_numpy(np.log(r / (1 - r))).float())
        with torch.no_grad():
            if cfg["n_par"]:
                for hd in model.heads():
                    hd.par_idx.copy_(torch.from_numpy(self.par_idx))
            if cfg.get("mag_tie", False):
                model.tie_kid.copy_(torch.from_numpy(self.tie_kid))
        if self.grp_M is not None:
            with torch.no_grad():
                M = torch.from_numpy(np.pad(self.grp_M, ((0, 1), (0, 0))))      # death row: no group
                for hd in model.heads():
                    hd.grp_M.copy_(M)
                    hd.grp_gamma[:, 0] = float(self.cfg.get("grp_init", 0.0))   # coefficient on the "any" factor
        if self.cfg["era_mode"] == "offset":
            with torch.no_grad():
                init = np.log(np.clip(self.ratio, 0.01, 3.0))
                for hd in model.heads():
                    hd.era[self.dom9_cols, :len(self.diseases)] = torch.from_numpy(init).float().to(hd.era.device)
        bal = float(self.cfg.get("dis_bal", 0.0))
        if bal > 0:
            # macro-balanced likelihood: the scored metrics are per-disease means, the plain
            # likelihood is a per-event sum (a 1000-case disease drives the shared trunk 10x more
            # than a 100-case one). Disease j gets weight prevalence_j ** -bal (ICD-10-era training
            # rows of this fold), clipped to [1/4, 4] and scaled so the total event mass is unchanged.
            D = len(self.diseases)
            L, use = self.tr.lab, train_idx[self.tr.era10[train_idx]]
            y, m = L["y"][use, :, -1].astype(np.float64), L["mask"][use, :, -1].astype(np.float64)
            pr = ((y * m).sum(0) + 0.5) / (m.sum(0) + 1.0)
            w = pr ** -bal
            w = np.clip(w * pr.sum() / (pr * w).sum(), 0.25, 4.0)
            if not hasattr(self, "_dw_base"):
                self._dw_base = self.dw.clone()
            dw = self._dw_base.clone()
            dw[:D] = dw[:D] * torch.from_numpy(w).float().to(self.dev)
            self.dw = dw
            print(f"dis_bal {bal}: disease weights min {w.min():.2f} median {np.median(w):.2f} max {w.max():.2f}", flush=True)
        return model

    def batch(self, store, demo, idx, train: bool = False):
        b = store.batch(idx)
        b["demo"] = demo[idx]
        p = self.cfg.get("tok_drop", 0.0)
        pty = self.cfg.get("tok_drop_ty")       # optional per-type rates [diagnosis, lab, prescription, administration]
        if train and (p > 0 or pty):  # set-level augmentation: every summary token is dropped with prob. p
            if pty:
                p = torch.tensor([0.0] + [float(x) for x in pty], device=self.dev)[b["ty"]]
            elif self.cfg.get("tok_drop_mode", "fixed") == "uniform":   # per-patient rate ~ U(0, 2p): full sets stay in-distribution
                p = torch.rand((b["mask"].shape[0], 1), device=self.dev) * min(2 * p, 0.95)
            keep = torch.rand(b["mask"].shape, device=self.dev) >= p
            for k in ("kid", "pid", "ty"):
                b[k] = b[k] * keep
            b["f"], b["z"] = b["f"] * keep[..., None], b["z"] * keep[..., None]
            b["zok"], b["mask"] = b["zok"] & keep, b["mask"] & keep
        return b

    def encode(self, model, store, demo, idx, aug=None, extra=None):
        """Encode an i.i.d. batch as `groups` length-sorted sub-batches (each padded to its own
        maximum). Same function and gradient as one padded batch, far fewer padded tokens.
        `extra` (one entry per row) is re-ordered with the rows and returned as a third value."""
        g = int(self.cfg.get("groups", 1))
        tr = model.training if aug is None else aug
        if g <= 1 or len(idx) < 4 * g:
            out = (model.encode(self.batch(store, demo, idx, tr)), idx)
        else:
            o = torch.argsort(store.length[idx])
            idx = idx[o]
            if extra is not None:
                extra = extra[o]
            out = (torch.cat([model.encode(self.batch(store, demo, part, tr)) for part in idx.chunk(g)]), idx)
        return out if extra is None else out + (extra,)

    def sup_loss(self, logH, idx, denom, owner=None):
        """Masked Bernoulli likelihood at the 13 horizons for all diseases + death; logH [K,B,J,13].
        `owner` [B] (tower_streams): the expert whose own likelihood term scores the row; the joint
        (combined-output) term always scores every row."""
        logH = logH.float()
        beta = float(self.cfg.get("mix_loss", 0.0))
        K = logH.shape[0]
        comb = logH.mean(0, keepdim=True) if K > 1 else logH
        rw = None
        if owner is not None and K > 1:         # [K,B]: K on the expert's own rows (it owns 1/K of the batch), else 0
            rw = (owner[None, :] == torch.arange(K, device=owner.device)[:, None]).float() * K
        if beta > 0 and K > 1:                  # joint term: likelihood of the combined (mean log-hazard) output
            loss = (1 - beta) * self._sup(logH, idx, denom, rw=rw) + beta * self._sup(comb, idx, denom)
        else:
            loss = self._sup(logH, idx, denom, rw=rw)
        kd = float(self.cfg.get("kd", 0.0))
        if kd > 0 and K > 1:                    # co-distillation: every expert also matches the (detached) combined risk
            loss = loss + kd * self._sup(logH, idx, denom, soft=comb.detach())
        rk = float(self.cfg.get("rank", 0.0))
        if rk > 0:
            loss = loss + rk * self.rank_loss(comb[0], idx, denom)
        return loss

    def _sup(self, logH, idx, denom, soft=None, rw=None):
        mode = self.cfg.get("loss_mode", "cum")
        if soft is None and mode != "cum":
            li = self._sup_interval(logH, idx, denom, rw)
            return li if mode == "interval" else 0.5 * (li + self._sup_cum(logH, idx, denom, rw=rw))
        return self._sup_cum(logH, idx, denom, soft, rw)

    def _sup_interval(self, logH, idx, denom, rw=None):
        """Discrete-time survival likelihood of the same cumulative-hazard head: every (patient,
        disease) contributes one Bernoulli term per interval it is still at risk in (valid horizon,
        no record before it), with interval probability 1 - exp(-dH_k). An event therefore counts
        once whatever its day (the 13 cumulative terms count a day-20 event 13 times and a day-350
        event twice). Scaled by the mean number of positive horizons per event so that the average
        gradient per event matches the cumulative loss."""
        K, D = logH.shape[0], len(self.diseases)
        assert logH.shape[2] == D + 1, "interval likelihood is not implemented for group outputs"
        sw = self.sw[idx]
        d = (logH[..., 1:] - logH[..., :-1]).clamp(min=1e-6)
        logdH = torch.cat([logH[..., :1], logH[..., 1:] + torch.log(-torch.expm1(-d))], -1)   # log hazard increments
        y, m = self.y[idx], self.m[idx]
        prev = F.pad(y[..., :-1], (1, 0))
        w = (m * (1 - prev)).float() * (self.W[idx] * sw[:, None])[..., None] * self.hw
        yd, md = self.dy[idx], self.dm[idx]
        prevd = F.pad(yd[..., :-1], (1, 0))
        wd = (md * (1 - prevd)).float() * self.hw * sw[:, None]
        t_dis, t_death = (y - prev).float(), (yd - prevd).float()
        al = float(self.cfg.get("distill", 0.0))
        if al > 0 and self.cfg.get("distill_end") is not None:
            # blend-weight schedule: linear from `distill` (first step) to `distill_end` (last step)
            al = al + (float(self.cfg["distill_end"]) - al) * self.prog
        if al > 0:
            # cross-fitted self-distillation: in every at-risk cell the recorded outcome is blended
            # with the interval event probability that copies of this network which never saw the
            # row (nor, in CV, this model's held-out fold) predict for it (see run_teach)
            q = -torch.expm1(-torch.exp(self.soft[idx.cpu()].to(self.dev).float()))    # [B, D+1, n_h]
            assert torch.isfinite(q).all(), "training row without teacher targets"
            t_dis = (1 - al) * t_dis + al * q[:, :D]
            t_death = (1 - al) * t_death + al * q[:, D]
        if self._q is not None and self._q[1].dim() == 4:
            # cross-tower online distillation (xkd): in the experts' own likelihood terms, expert k's
            # target is blended with the prediction of the other experts' weight-averaged copies; the
            # likelihood of the combined output (K == 1 here) keeps the recorded outcomes
            a_t, q = self._q
            if K == q.shape[0]:
                assert q.shape[1] == t_dis.shape[0]
                t_dis = (1 - a_t) * t_dis[None] + a_t * q[:, :, :D]
                t_death = (1 - a_t) * t_death[None] + a_t * q[:, :, D]
        elif self._q is not None:               # online self-distillation targets (see loss)
            a_t, q = self._q
            assert q.shape[0] == t_dis.shape[0]
            t_dis = (1 - a_t) * t_dis + a_t * q[:, :D]
            t_death = (1 - a_t) * t_death + a_t * q[:, D]
        e_dis = bce_from_logH(logdH[:, :, :D], t_dis) * w
        e_death = bce_from_logH(logdH[:, :, D], t_death) * wd
        if rw is not None:                      # every expert's own term on its own rows only
            e_dis, e_death = e_dis * rw[:, :, None, None], e_death * rw[:, :, None]
        l_dis = e_dis.sum((0, 1, 3)) / (denom * K)
        l_death = e_death.sum() / (denom * K)
        return ((l_dis * self.dw[:D]).sum() + l_death * self.dw[D]) * self.int_scale / len(HORIZONS)

    def _sup_cum(self, logH, idx, denom, soft=None, rw=None):
        assert rw is None, "tower_streams is implemented for loss_mode=interval only"
        K = logH.shape[0]                       # every internal expert gets the full loss (mean over experts)
        D = len(self.diseases)
        sw = self.sw[idx]                       # 1 for real examples, cfg["pseudo"] for pseudo-index ones
        w = self.m[idx].float() * (self.W[idx] * sw[:, None])[..., None] * self.hw
        wd = self.dm[idx].float() * self.hw * sw[:, None]
        if soft is None:
            y, yd = self.y[idx].float(), self.dy[idx].float()
            ent = entd = 0.0
        else:                                   # soft targets = combined risk; minus their own entropy -> KL >= 0
            t = -torch.expm1(-torch.exp(soft))
            y, yd = t[:, :, :D], t[:, :, D]
            ent, entd = bce_from_logH(soft[:, :, :D], y), bce_from_logH(soft[:, :, D], yd)
        l_dis = ((bce_from_logH(logH[:, :, :D], y) - ent) * w).sum((0, 1, 3)) / (denom * K)
        l_death = ((bce_from_logH(logH[:, :, D], yd) - entd) * wd).sum() / (denom * K)
        out = ((l_dis * self.dw[:D]).sum() + l_death * self.dw[D]) / len(HORIZONS)
        if logH.shape[2] > D + 1:               # group-factor hazards on their own targets
            if soft is None:
                yg, entg = self.yg[idx].float(), 0.0
            else:
                yg = t[:, :, D + 1:]
                entg = bce_from_logH(soft[:, :, D + 1:], yg)
            wg = self.mg[idx].float() * self.hw * sw[:, None, None]
            l_g = ((bce_from_logH(logH[:, :, D + 1:], yg) - entg) * wg).sum() / (denom * K)
            out = out + float(self.cfg["grp"]) * l_g / len(HORIZONS)
        return out

    def rank_loss(self, logH, idx, denom):
        """Listwise top-of-list term on the 365-day log cumulative hazard of the scored panel
        endpoints: every case in the batch must out-score the non-cases of its own label domain
        (softmax over the case and those non-cases; ~100 non-cases, so the loss is concentrated on
        the top few per cent of the list, like the alert-budget metric). logH [B,J,T] (combined)."""
        k = len(HORIZONS) - 1
        cols = self.panel_cols_t
        s = logH[:, cols, k]                                            # [B,P]
        y = self.y[idx][:, cols, k] > 0
        ok = (self.m[idx][:, cols, k] > 0) & (self.W[idx][:, cols] > 0)
        pos, neg = ok & y, ok & ~y
        g = self.rank_dom[idx]
        same = g[:, None] == g[None, :]                                 # [B(case), B(non-case)]
        neg_s = torch.where(neg[None] & same[..., None], s[None], torch.full_like(s[None], -1e4))
        nll = torch.nn.functional.softplus(torch.logsumexp(neg_s, 1) - s)   # -log e^si / (e^si + sum_n e^sn)
        return (nll * pos * self.sw[idx][:, None]).sum() / denom

    def loss(self, model, idx, owner=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if owner is None:
                h, idx = self.encode(model, self.tr_store, self.tr_demo, idx)
            else:
                h, idx, owner = self.encode(model, self.tr_store, self.tr_demo, idx, extra=owner)
            era = self.dom[idx] if self.dom is not None else None
            logH = model.decode(h, era, return_log=True, per_expert=True, full=True,
                                groups=self.grp_M is not None)                        # [K,B,J(+G),13(+late)]
            xd = float(self.cfg.get("xdom", 0.0))
            sel = self.is9[idx] if xd > 0 else None
        self._q = None
        sd = float(self.cfg.get("selfd", 0.0))
        xk = float(self.cfg.get("xkd", 0.0))    # cross-tower variant: tower k is taught by the other towers
        assert not (sd > 0 and xk > 0)
        if xk > 0:
            assert model.K > 1, "xkd needs internal expert towers"
            sd = xk
        if sd > 0 and self.teacher is not None and model.training:
            # online self-distillation: the weight-averaged (EMA) copy of this same model, full
            # token set and no dropout, predicts the interval probabilities of the batch rows; the
            # likelihood target is blended with them (_sup_interval) with a weight that rises
            # linearly from 0 to `selfd` over the first `selfd_ramp` of training
            ramp = float(self.cfg.get("selfd_ramp", 1.0))
            a_t = sd * (min(1.0, self.prog / ramp) if ramp > 0 else 1.0)
            if a_t > 0:
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ht, it = self.encode(self.teacher, self.tr_store, self.tr_demo, idx, aug=False)
                        lt = self.teacher.decode(ht, self.dom[it] if self.dom is not None else None,
                                                 return_log=True, full=True, per_expert=xk > 0).float()
                    if xk > 0:                      # [K,B,J,n_h] -> mean log cumulative hazard of the *other* towers
                        lt = (lt.sum(0, keepdim=True) - lt) / (lt.shape[0] - 1)
                    dd = (lt[..., 1:] - lt[..., :-1]).clamp(min=1e-6)
                    q = -torch.expm1(-torch.exp(torch.cat([lt[..., :1], lt[..., 1:] + torch.log(-torch.expm1(-dd))], -1)))
                    qa = torch.empty_like(q)        # teacher batch order -> student batch order
                    if xk > 0:
                        qa[:, torch.argsort(idx, stable=True)] = q[:, torch.argsort(it, stable=True)]
                    else:
                        qa[torch.argsort(idx, stable=True)] = q[torch.argsort(it, stable=True)]
                self._q = (a_t, qa)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if xd > 0 and bool(sel.any()):      # ICD-9-era rows once more, under the ICD-10 label domain
                logH10 = model.decode(h[sel], torch.zeros_like(era[sel]), return_log=True, per_expert=True)
        denom = (idx < self.tr.n).sum().clamp(min=1)
        loss = self.sup_loss(logH, idx, denom, owner)
        if xd > 0 and bool(sel.any()):
            loss = loss + xd * self._xdom(logH10.float(), idx[sel], denom)
        self._q = None
        if self.nxt_Y is not None and model.training:
            ps = idx >= self.tr.n
            if bool(ps.any()):      # next-stay content of the pseudo-index rows (H44); sum over valid targets, mean over rows
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model.nxt_logits(h[ps])
                r = idx[ps] - self.tr.n
                l = F.binary_cross_entropy_with_logits(lg.float(), self.nxt_Y[r].float(), reduction="none")
                l = (l * ~self.nxt_seen[r]).sum() / ps.sum()
                self._nxt = l.detach()
                loss = loss + float(self.cfg["nxt"]) * l
        return loss

    def _xdom(self, logH, idx, denom):
        """Cross-domain soft targets (H26). First-year records of most diseases are under-recorded
        after an ICD-9-era index stay (training-only label-domain offset), so those rows carry
        almost no supervision for them. Here the model's ICD-10-domain output for such a row
        (the domain of every validation / test patient) is trained towards the ICD-10-domain
        interval probabilities that cross-fitted copies of the network, which never saw the
        row, predict for it (run_teach); a record the row does have stays a positive. Weight per
        disease = share of ICD-10-era records the ICD-9 era fails to record. 13 official intervals,
        at-risk cells only (valid horizon, no record before it). logH [K, b, D+1, 13]."""
        K, D = logH.shape[0], len(self.diseases)
        nh = logH.shape[-1]
        d = (logH[..., 1:] - logH[..., :-1]).clamp(min=1e-6)
        logdH = torch.cat([logH[..., :1], logH[..., 1:] + torch.log(-torch.expm1(-d))], -1)[:, :, :D]
        y, m = self.y[idx][..., :nh], self.m[idx][..., :nh]
        prev = F.pad(y[..., :-1], (1, 0))
        w = (m * (1 - prev)).float() * self.hw[:nh]
        q = -torch.expm1(-torch.exp(self.soft10[idx.cpu()][:, :D, :nh].to(self.dev).float()))
        assert torch.isfinite(q).all(), "ICD-9-era row without cross-domain teacher targets"
        t = torch.maximum((y - prev).float(), q)
        l_dis = (bce_from_logH(logdH, t) * w).sum((0, 1, 3)) / (denom * K)
        return (l_dis * self.dw[:D] * self.xw).sum() * self.int_scale / len(HORIZONS)

    def loss_split(self, model, parts):
        """tower_streams = "split": tower k is trained on its own rows only (own permutation of the
        training rows, own pseudo-index bootstrap, own token-dropout masks); its phenotype link is
        its own share of the joint phenotype logit (model.decode_tower). Mean over towers."""
        g = int(self.cfg.get("groups", 1))
        tot = torch.zeros((), device=self.dev)
        for k, idx in enumerate(parts):
            idx = idx[torch.argsort(self.tr_store.length[idx])]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = torch.cat([model.encode_tower(k, self.batch(self.tr_store, self.tr_demo, part, True))
                               for part in idx.chunk(max(1, g))])
                logH = model.decode_tower(k, h, self.dom[idx] if self.dom is not None else None)
            tot = tot + self._sup(logH[None].float(), idx, (idx < self.tr.n).sum().clamp(min=1))
        return tot / len(parts)

    def phen_loss(self, model, idx, with_sup: bool = False):
        """Masked-diagnosis phenotype task: hide every diagnosis token of a random half of the
        patient's recorded disease families and predict, from the remaining record, which families
        were hidden (positives) against the families the patient never had (negatives).
        With `mtm` > 0 a random share `mtm_q` of the patient's lab items / drug products is hidden
        in the same view and a tied-embedding head must tell hidden ones from never-present ones.
        Returns (phenotype loss, supervised risk loss on the same hidden view or 0, masked-token loss)."""
        D, q = len(self.diseases), self.cfg["phen_q"]
        mtm = float(self.cfg.get("mtm", 0.0)) > 0
        idx = idx[torch.argsort(self.tr_store.length[idx])]
        tot = torch.zeros((), device=self.dev)
        sup = torch.zeros((), device=self.dev)
        mt = torch.zeros((), device=self.dev)
        for part in idx.chunk(max(1, int(self.cfg.get("groups", 1)))):
            b = self.batch(self.tr_store, self.tr_demo, part, True)
            B, L = b["kid"].shape
            c = self.k2d[b["kid"]].flatten(1)                                   # [B, L*3]
            present = torch.zeros(B, D + 1, device=self.dev).scatter_(1, c, 1.0) > 0
            present[:, D] = False
            hid = present & (torch.rand(B, D + 1, device=self.dev) < q)
            keep = ~hid.gather(1, c).view(B, L, 3).any(-1)
            if mtm:
                nd_tok = b["ty"] > 1
                pres = torch.zeros(B, self.n_pvocab, device=self.dev).scatter_(1, b["pid"] * nd_tok, 1.0) > 0
                pres[:, 0] = False
                hidp = pres & (torch.rand(B, self.n_pvocab, device=self.dev) < self.cfg["mtm_q"])
                keep = keep & ~(hidp.gather(1, b["pid"]) & nd_tok)
            for k in ("kid", "pid", "ty"):
                b[k] = b[k] * keep
            b["f"], b["z"] = b["f"] * keep[..., None], b["z"] * keep[..., None]
            b["zok"], b["mask"] = b["zok"] & keep, b["mask"] & keep
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(b)
                logit = model.phen_logits(h)
                if mtm:
                    lm = model.mtm_logits(h)
                if with_sup:   # the hidden-family view is also a (diagnosis-dropout) view for the risk heads
                    logH = model.decode(h, self.dom[part] if self.dom is not None else None,
                                        return_log=True, per_expert=True, full=True,
                                        groups=self.grp_M is not None)
            if with_sup:
                sup = sup + self.sup_loss(logH, part, len(idx))
            y = hid[:, :D].float()
            valid = (hid | ~present)[:, :D]
            inc_mode = self.cfg.get("phen_inc", "neg")
            if inc_mode != "neg":   # families first recorded within 365 d after this row's cutoff (training labels)
                allh = [float(x) for x in HORIZONS] + [float(x) for x in (self.cfg.get("late") or [])]
                k365 = allh.index(float(self.cfg.get("phen_inc_h") or 365))   # horizon that defines "incident"
                inc = (self.y[part][:, :, k365] > 0) & (self.m[part][:, :, k365] > 0) & ~present[:, :D]
                if inc_mode == "skip":      # not a negative for "phenotype present"
                    valid = valid & ~inc
                else:                       # "pos": counted as present-but-uncoded
                    y, valid = torch.maximum(y, inc.float()), valid | inc
            valid = valid.float()
            l_ph = (torch.nn.functional.binary_cross_entropy_with_logits(
                logit.float(), y, reduction="none") * valid).sum()
            bp = float(self.cfg.get("phen_mix", 1.0))
            if bp < 1 and model.K > 1:   # every tower's own share of the phenotype logit is scored as well
                W = model.width
                l_own = sum((torch.nn.functional.binary_cross_entropy_with_logits(
                    model.phen_share(k, h[:, k * W:(k + 1) * W]), y, reduction="none") * valid).sum()
                    for k in range(model.K)) / model.K
                l_ph = bp * l_ph + (1 - bp) * l_own
            tot = tot + l_ph
            if mtm:
                vm = ((hidp | ~pres) & self.nd_parent).float()
                mt = mt + (torch.nn.functional.binary_cross_entropy_with_logits(
                    lm, hidp.float(), reduction="none") * vm).sum()
        return tot / len(idx), sup, mt / len(idx)

    @torch.no_grad()
    def predict(self, model, store, demo, idx: np.ndarray, bs: int = 1024, full: bool = False, tta: int = 0):
        """tta > 0: the same network is also evaluated on `tta` random token-dropout views of each
        record and the log cumulative hazards are averaged (single model, several views)."""
        model.eval()
        out, dout, perm_back = [], [], []
        for a in range(0, len(idx), bs):
            ii = torch.from_numpy(idx[a:a + bs]).to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, i2 = self.encode(model, store, demo, ii)
                if tta:
                    logH = model.decode(h, return_log=True).float()
                    for _ in range(tta):
                        h, i3 = self.encode(model, store, demo, ii, aug=True)
                        assert torch.equal(i2, i3)
                        logH = logH + model.decode(h, return_log=True).float()
                    r = -torch.expm1(-torch.exp(logH / (tta + 1)))
                else:
                    r = model.decode(h)
            ii = i2
            r = r.float()
            perm_back.append(ii)
            out.append((r[:, :-1] if full else r[:, :-1, -1]).cpu().numpy())
            dout.append(r[:, -1].cpu().numpy())
        # rows were re-ordered inside each batch (length groups): restore the caller's order
        got = torch.cat(perm_back).cpu().numpy()
        pos = np.empty(int(got.max()) + 1, np.int64); pos[got] = np.arange(len(got))
        back = pos[idx]
        return np.concatenate(out)[back], np.concatenate(dout)[back]

    def load_soft(self, f=None):
        """Teacher targets of the rows this model trains on: log hazard increments [rows, D+1, n_h]
        (mean over the listed teacher runs) from cross-fitted copies of the network (run_teach).
        f: CV fold of this model (None: full-data model). Kept on the CPU, indexed per step."""
        tag = "full" if f is None else f"f{f}"
        names = [n for n in str(self.cfg["soft"]).split(",") if n]

        def mean_of(suffix):
            acc = None
            for n in names:
                a = np.load(ROOT / "soft" / f"{n}_{tag}{suffix}.npy").astype(np.float32)
                acc = a if acc is None else acc + a
            return acc / len(names)

        if self.cfg.get("distill", 0.0) > 0:
            acc = mean_of("")
            assert acc.shape == (len(self.y), len(self.diseases) + 1, self.y.shape[2]), acc.shape
            self.soft = torch.from_numpy(acc.astype(np.float16))
            print(f"teacher targets {names} [{tag}]: rows covered {int(np.isfinite(acc[:, 0, 0]).sum())} of {len(acc)}", flush=True)
        if self.cfg.get("xdom", 0.0) > 0:       # ICD-10-domain targets of the real rows (see _xdom)
            acc = mean_of(".x10")
            assert acc.shape == (self.tr.n, len(self.diseases) + 1, self.y.shape[2]), acc.shape
            self.soft10 = torch.from_numpy(acc.astype(np.float16))
            print(f"cross-domain teacher targets {names} [{tag}]: real rows covered "
                  f"{int(np.isfinite(acc[:, 0, 0]).sum())} of {len(acc)}", flush=True)

    @torch.no_grad()
    def predict_logdH(self, model, rows: np.ndarray, bs: int = 1024, zero_dom: bool = False) -> np.ndarray:
        """Log hazard increments [n, D+1, n_h] of the combined output for training rows (ascending
        row ids), under each row's own training label domain (the quantity the interval likelihood
        scores). Used to label rows a teacher copy was not trained on.
        zero_dom: under the ICD-10 real-row label domain instead (no nuisance offset; the domain
        of validation / test patients) -> cross-domain targets for ICD-9-era rows."""
        assert (np.diff(rows) > 0).all()
        model.eval()
        out = []
        for a in range(0, len(rows), bs):
            ii = torch.from_numpy(rows[a:a + bs]).to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, i2 = self.encode(model, self.tr_store, self.tr_demo, ii)
                era = self.dom[i2] if self.dom is not None else None
                if zero_dom and era is not None:
                    era = torch.zeros_like(era)
                logH = model.decode(h, era, return_log=True, full=True).float()
            d = (logH[..., 1:] - logH[..., :-1]).clamp(min=1e-6)
            logdH = torch.cat([logH[..., :1], logH[..., 1:] + torch.log(-torch.expm1(-d))], -1)
            out.append(logdH[torch.argsort(i2)].cpu().numpy().astype(np.float16))
        return np.concatenate(out)

    def score(self, split: Split, idx: np.ndarray, p365: np.ndarray) -> dict:
        return panel_of(split, idx, p365)

    def fit(self, train_idx: np.ndarray, eval_idx: np.ndarray | None, tag: str = ""):
        cfg = self.cfg
        torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
        model = self.make_model(train_idx)
        if cfg.get("stream_seed") is not None:   # diagnostic: same initialisation, different batch / dropout stream
            torch.manual_seed(int(cfg["stream_seed"])); np.random.seed(int(cfg["stream_seed"]))
        decay, no_decay = [], []
        for n_, p_ in model.named_parameters():
            (no_decay if p_.ndim < 2 or "norm" in n_ or "grp_gamma" in n_ else decay).append(p_)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.98))
        steps_per_epoch = len(train_idx) // cfg["batch"]
        total = steps_per_epoch * cfg["epochs"]
        warm = max(1, int(cfg["warmup"] * total))
        # optional phase 0: `pre_ep` epochs of the masked-diagnosis phenotype task alone (same network,
        # same optimiser, constant learning rate after warm-up); the supervised schedule follows
        pre_steps = int(cfg.get("pre_ep", 0)) * steps_per_epoch if cfg["phen"] > 0 else 0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, max(0, s - pre_steps) / total))))
        ema = copy.deepcopy(model).eval() if cfg["ema"] else None
        if ema is not None:
            ema_params, model_params = list(ema.parameters()), list(model.parameters())
        # online self-distillation (selfd): the EMA copy of this run supplies soft targets (see loss)
        online = float(cfg.get("selfd", 0.0)) > 0 or float(cfg.get("xkd", 0.0)) > 0
        self.teacher = ema if online else None
        assert not (online and ema is None), "selfd / xkd need the EMA weights"
        tr_idx_t = torch.from_numpy(train_idx).to(self.dev)
        if self.use_pseudo:   # pseudo-index rows of the same training patients only
            ps_idx_t = torch.from_numpy(train_idx[self.pseudo_has[train_idx]] + self.tr.n).to(self.dev)
        # rows for the masked-diagnosis phenotype task: full histories, optionally also first-stay ones
        ph_idx_t = torch.cat([tr_idx_t, ps_idx_t]) if (self.use_pseudo and cfg["phen_src"] == "both") else tr_idx_t
        va_all = np.arange(self.va.n)
        hist, step = [], 0
        if pre_steps:
            model.train()
            t0, tot_ph = time.time(), torch.zeros((), device=self.dev)
            for _ in range(pre_steps):
                pick = ph_idx_t[torch.randint(len(ph_idx_t), (cfg["pre_batch"],), device=self.dev)]
                loss = self.phen_loss(model, pick)[0]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                tot_ph += loss.detach()
                if ema is not None:
                    d = min(cfg["ema"], (1 + step) / (10 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, model_params, 1 - d)
            print(tag, json.dumps({"pre_ep": cfg["pre_ep"], "phen_loss": round(float(tot_ph) / pre_steps, 4),
                                   "sec": round(time.time() - t0, 1)}), flush=True)
        for ep in range(cfg["stop_ep"] or cfg["epochs"]):   # stop_ep: CV-selected early stop on the same schedule
            model.train()
            # tower_streams: every expert tower draws its own mini-batch stream (own permutation of the
            # training rows, own pseudo-index rows); all towers still encode every row of the step
            # (the shared phenotype head / link and the joint term need them), but a tower's own
            # likelihood term only scores its own rows -> the towers' sampling noise is decorrelated
            n_str = model.K if (cfg.get("tower_streams") and model.K > 1) else 1
            blists = [self.tr_store.bucketed(tr_idx_t, cfg["batch"], cfg["bucket"]) for _ in range(n_str)]
            tot, t0 = torch.zeros((), device=self.dev), time.time()
            tot_ph = torch.zeros((), device=self.dev)
            tot_mt = torch.zeros((), device=self.dev)
            for bi in range(len(blists[0])):
                parts, own = [], []
                for k in range(n_str):
                    idx = blists[k][bi]
                    if self.use_pseudo:
                        pick = torch.randint(len(ps_idx_t), (cfg["pseudo_batch"],), device=self.dev)
                        idx = torch.cat([idx, ps_idx_t[pick]])
                    parts.append(idx)
                    own.append(torch.full_like(idx, k))
                self.prog = min(1.0, step / max(1, total))

                def step_loss():        # the whole objective of this step (same order of random draws as ever)
                    if cfg.get("tower_streams") == "split":
                        loss = self.loss_split(model, parts)
                    else:
                        idx = parts[0] if n_str == 1 else torch.cat(parts)
                        loss = self.loss(model, idx, None if n_str == 1 else torch.cat(own))
                    l_ph = l_mt = None
                    if cfg["phen"] > 0:
                        pick = ph_idx_t[torch.randint(len(ph_idx_t), (cfg["phen_batch"],), device=self.dev)]
                        l_ph, l_sup, l_mt = self.phen_loss(model, pick, cfg["phen_main"] > 0)
                        loss = loss + cfg["phen"] * l_ph + cfg["phen_main"] * l_sup + cfg.get("mtm", 0.0) * l_mt
                    return loss, l_ph, l_mt

                rho = float(cfg.get("sam", 0.0))
                if rho > 0:
                    rng = torch.cuda.get_rng_state(self.dev)
                loss, l_ph, l_mt = step_loss()
                if l_ph is not None:
                    tot_ph += l_ph.detach()
                    tot_mt += l_mt.detach()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if rho > 0:
                    # sharpness-aware update: the step uses the gradient taken at the weights moved by
                    # rho along the normalised gradient (same rows, same dropout / token masks)
                    with torch.no_grad():
                        ps = [p_ for p_ in model.parameters() if p_.grad is not None]
                        gn = torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in ps)).clamp(min=1e-12)
                        eps = [p_.grad * (rho / gn) for p_ in ps]
                        for p_, e_ in zip(ps, eps):
                            p_.add_(e_)
                    torch.cuda.set_rng_state(rng, self.dev)
                    loss2 = step_loss()[0]
                    opt.zero_grad(set_to_none=True)
                    loss2.backward()
                    with torch.no_grad():
                        for p_, e_ in zip(ps, eps):
                            p_.sub_(e_)
                    if step % 200 == 0:
                        print(tag, f"sam step {step}: |g| {float(gn):.3f} loss {float(loss):.4f} -> {float(loss2):.4f}", flush=True)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                tot += loss.detach()
                if ema is not None:
                    d = min(cfg["ema"], (1 + step) / (10 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, model_params, 1 - d)
            rec = {"ep": ep + 1, "loss": float(tot) / steps_per_epoch, "sec": round(time.time() - t0, 1)}
            if self.nxt_Y is not None:
                rec["nxt_loss"] = float(self._nxt)      # last step of the epoch (unweighted, nats per pseudo row)
            if cfg["phen"] > 0:
                rec["phen_loss"] = float(tot_ph) / steps_per_epoch
                if cfg.get("mtm", 0.0) > 0:
                    rec["mtm_loss"] = float(tot_mt) / steps_per_epoch
            if (ep + 1) % cfg["eval_every"] == 0 or ep + 1 == (cfg["stop_ep"] or cfg["epochs"]):
                em = ema if ema is not None else model
                pv, _ = self.predict(em, self.va_store, self.va_demo, va_all)
                sv = summarize(self.score(self.va, va_all, pv))
                rec.update(val_r5=sv["r5"], val_auc=sv["auc"], val_ap=sv["ap"])
                if eval_idx is not None and len(eval_idx):
                    pf, _ = self.predict(em, self.tr_store, self.tr_demo, eval_idx)
                    sf = summarize(self.score(self.tr, eval_idx, pf), min_pos=10)
                    rec.update(fold_r5=sf["r5"], fold_auc=sf["auc"], fold_ap=sf["ap"])
                    rec["_pf"] = pf.astype(np.float32)
                rec["_pv"] = pv.astype(np.float32)
                if cfg.get("tta", 0) and ep + 1 >= 2:
                    rec["_pv_tta"] = self.predict(em, self.va_store, self.va_demo, va_all, tta=cfg["tta"])[0].astype(np.float32)
                    if eval_idx is not None and len(eval_idx):
                        rec["_pf_tta"] = self.predict(em, self.tr_store, self.tr_demo, eval_idx, tta=cfg["tta"])[0].astype(np.float32)
            hist.append(rec)
            print(tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in rec.items() if not k.startswith("_")}), flush=True)
        self.teacher = None
        return (ema if ema is not None else model), hist


def mps_env() -> dict:
    """Use the user-level CUDA MPS daemon (if one is running) so fold processes share the GPU."""
    import os
    import subprocess
    env = dict(os.environ)
    pipe = "/tmp/mps"
    if Path(pipe).is_dir() and subprocess.run(["pgrep", "-f", "nvidia-cuda-mps-control"],
                                              capture_output=True).returncode == 0:
        env["CUDA_MPS_PIPE_DIRECTORY"] = pipe
        env["CUDA_MPS_LOG_DIRECTORY"] = "/tmp/mps-log"
    return env


def fold_split(era10: np.ndarray, folds: np.ndarray, f: int, era_mode: str):
    held = np.flatnonzero(era10 & (folds == f))
    train_idx = np.flatnonzero(~(era10 & (folds == f)))
    if era_mode == "icd10only":
        train_idx = train_idx[era10[train_idx]]
    return train_idx, held


def run_fold(cfg: dict, name: str, f: int, dump: Path) -> None:
    """Worker: train one fold model, dump its per-epoch out-of-fold and validation 365-day risks."""
    T = Trainer(cfg)
    if cfg.get("distill", 0.0) > 0 or cfg.get("xdom", 0.0) > 0:
        T.load_soft(f)
    train_idx, held = fold_split(T.tr.era10, T.folds, f, cfg["era_mode"])
    s10, s9 = float(cfg.get("sub10", 1.0)), float(cfg.get("sub9", 1.0))
    if s10 < 1 or s9 < 1:   # learning-curve diagnostic: keep a fixed random share of the training patients per coding era
        u = np.random.default_rng(777).random(T.tr.n)
        train_idx = train_idx[np.where(T.tr.era10[train_idx], u[train_idx] < s10, u[train_idx] < s9)]
        print(f"[{name} f{f}] sub10 {s10} sub9 {s9}: {int(T.tr.era10[train_idx].sum())} ICD-10-era + "
              f"{int((~T.tr.era10[train_idx]).sum())} ICD-9-era training patients", flush=True)
    _, hist = T.fit(train_idx, held, tag=f"[{name} f{f}]")
    recs = [r for r in hist if "_pf" in r]
    extra = {}
    if any("_pf_tta" in r for r in recs):     # paired test-time-augmentation predictions (epochs >= 2)
        extra = {"pf_tta": np.stack([r.get("_pf_tta", r["_pf"]) for r in recs]),
                 "pv_tta": np.stack([r.get("_pv_tta", r["_pv"]) for r in recs])}
    np.savez(dump, held=held, eps=np.asarray([r["ep"] for r in recs]),
             pf=np.stack([r["_pf"] for r in recs]), pv=np.stack([r["_pv"] for r in recs]), **extra)
    Path(str(dump) + ".json").write_text(json.dumps(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in hist]))


def inner_groups(era10: np.ndarray, folds: np.ndarray, folds2: np.ndarray, f: int, K: int):
    """Cross-fitting groups of the teacher copies. f < 0 (full-data student): the K hash folds,
    every training row available. Student of CV fold f: its held-out rows (ICD-10 era, fold f) are
    available to no teacher; the K-1 other folds are the groups, and the ICD-9-era rows of fold f
    (which that student trains on) are spread over them by a second hash (folds2 in 0..K-2)."""
    grp = folds.copy()
    if f < 0:
        return grp, np.ones(len(folds), bool)
    others = np.asarray([g for g in range(K) if g != f])
    sel = folds == f
    grp[sel] = others[folds2[sel]]
    return grp, ~(era10 & sel)


def run_teacher(cfg: dict, name: str, f: int, g: int, dump: Path) -> None:
    """Worker: train one teacher copy without group g (and without the held-out rows of CV fold
    f), then label the rows of group g (and their pseudo-index rows) it has never seen.
    g = -2 (diagnostic "in-sample" teachers): train on every available row and label the same rows."""
    import os
    assert cfg["era_mode"] != "icd10only" and not cfg.get("xdom")
    # a teacher that is itself distilled ("generation 2") is only defined for in-sample teachers:
    # its own targets must cover exactly the rows it trains on
    assert g == -2 or not cfg.get("distill")
    T = Trainer(cfg)
    if cfg.get("distill", 0.0) > 0:
        T.load_soft(None if f < 0 else f)
    grp, avail = inner_groups(T.tr.era10, T.folds, fold_of(T.tr.ids, cfg["folds"] - 1), f, cfg["folds"])
    if g == -2:
        train_idx = held = np.flatnonzero(avail)
        mon = np.flatnonzero(~avail)                # the student's held-out fold (monitoring only)
    else:
        train_idx = np.flatnonzero(avail & (grp != g))
        held = np.flatnonzero(avail & (grp == g))
        mon = held[T.tr.era10[held]]
    model, hist = T.fit(train_idx, mon if len(mon) else None, tag=f"[{name} t{f}_{g}]")
    rows = np.concatenate([held, held[T.pseudo_has[held]] + T.tr.n]) if T.use_pseudo else held
    q = T.predict_logdH(model, rows)
    q10 = T.predict_logdH(model, held, zero_dom=True)       # real rows under the ICD-10 label domain
    part = Path(str(dump) + ".part.npz")
    np.savez(part, rows=rows, logdH=q, n_rows=len(T.y), n_train=len(train_idx),
             rows10=held, logdH10=q10, n_real=T.tr.n)
    os.replace(part, dump)


def run_teach(cfg: dict, name: str, mode: str) -> None:
    """Cross-fitted teacher copies of the network -> out-of-fold targets for the training rows:
    `soft/<name>_f<f>.npy` for the student of CV fold f (mode "cv": K x (K-1) copies, nested so
    that no copy sees the student's held-out fold) or `soft/<name>_full.npy` for the full-data
    student (mode "full": K copies). Only training-partition rows and labels are involved."""
    import os
    import subprocess
    t0 = time.time()
    K = cfg["folds"]
    outer = [-1] if mode in ("full", "insfull") else list(range(K))
    groups = (lambda f: [-2]) if mode.startswith("ins") else (lambda f: [g for g in range(K) if g != f])
    jobs = [(f, g) for f in outer for g in groups(f)]
    tmp = ROOT / "tmp" / name
    tmp.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "soft").mkdir(exist_ok=True)
    env = mps_env()
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS_FOLD", "2")
    over = {k: v for k, v in cfg.items() if DEFAULT.get(k) != v}
    sig = tmp / "cfg.json"
    if not (sig.exists() and json.loads(sig.read_text()) == over):
        for p in tmp.glob("t_*.npz"):
            p.unlink()
        sig.write_text(json.dumps(over))
    tag = lambda f: "full" if f < 0 else f"f{f}"
    done = {f for f in outer if (ROOT / "soft" / f"{name}_{tag(f)}.npy").exists()}
    todo = [(f, g) for f, g in jobs if f not in done and not (tmp / f"t_{f}_{g}.npz").exists()]
    n_tow = int(cfg.get("experts", 1)) if cfg.get("towers") else 1
    par = int(os.environ.get("NDP_PAR", 5 if n_tow <= 2 else 3))
    codes = []
    for a in range(0, len(todo), par):
        procs = []
        for f, g in todo[a:a + par]:
            log = open(ROOT / "logs" / f"{name}.t{f}_{g}.log", "w")
            procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--name", name, "--set",
                                           json.dumps(over), f"--tjob={f}:{g}", "--dump", str(tmp / f"t_{f}_{g}.npz")],
                                          stdout=log, stderr=subprocess.STDOUT, env=env))
        codes += [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"teacher workers failed: {codes}; see logs/{name}.t*.log")
    for f in outer:
        if f in done:
            continue
        files = [tmp / f"t_{f}_{g}.npz" for g in groups(f)]
        parts = [np.load(p) for p in files]
        S = np.full((int(parts[0]["n_rows"]),) + parts[0]["logdH"].shape[1:], np.nan, np.float16)
        for d in parts:
            assert not np.isfinite(S[d["rows"], 0, 0]).any()
            S[d["rows"]] = d["logdH"]
        out = ROOT / "soft" / f"{name}_{tag(f)}.npy"
        S10 = np.full((int(parts[0]["n_real"]),) + parts[0]["logdH10"].shape[1:], np.nan, np.float16)
        for d in parts:
            S10[d["rows10"]] = d["logdH10"]
        out10 = ROOT / "soft" / f"{name}_{tag(f)}.x10.npy"       # written first: the main file marks completion
        np.save(str(out10) + ".part.npy", S10)
        os.replace(str(out10) + ".part.npy", out10)
        del S10
        np.save(str(out) + ".part.npy", S)
        os.replace(str(out) + ".part.npy", out)
        print(f"[{name}] {out.name}: {int(np.isfinite(S[:, 0, 0]).sum())} of {len(S)} rows labelled", flush=True)
        for p in files:
            p.unlink()
    out = {"name": name, "kind": "teach-" + mode, "cfg": over, "minutes": round((time.time() - t0) / 60, 1)}
    with open(ROOT / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print("RESULT", json.dumps(out), flush=True)


def panel_of(split: Split, idx: np.ndarray, p365: np.ndarray) -> dict:
    L = split.lab
    return fast_panel(L["y"][idx, :, -1], L["mask"][idx, :, -1], p365, L["complete_year"][idx],
                      split.excl[idx], split.panel_cols, split.panel_codes)


def run_cv(cfg: dict, name: str) -> dict:
    """K fold workers in parallel (one process each), then pooled out-of-fold scoring."""
    import os
    import subprocess
    t0 = time.time()
    K = cfg["folds"]
    run_folds = cfg["run_folds"] or list(range(K))
    tmp = ROOT / "tmp" / name
    tmp.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    env = mps_env()
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS_FOLD", "2")
    over = {k: v for k, v in cfg.items() if DEFAULT.get(k) != v}
    # fold dumps of an interrupted run with the identical configuration are reused (a crashed
    # worker, e.g. GPU out of memory, then only costs its own fold)
    sig = tmp / "cfg.json"
    same = sig.exists() and json.loads(sig.read_text()) == over
    if not same:
        for f in run_folds:
            (tmp / f"f{f}.npz").unlink(missing_ok=True)
        sig.write_text(json.dumps(over))
    todo = [f for f in run_folds if not (tmp / f"f{f}.npz").exists()]
    if len(todo) < len(run_folds):
        print(f"[{name}] reusing fold dumps {sorted(set(run_folds) - set(todo))}", flush=True)
    n_tow = int(cfg.get("experts", 1)) if cfg.get("towers") else 1
    if cfg.get("tower_streams") is True:  # K mini-batches per step: memory of a model with K x the towers
        n_tow *= n_tow
    par = int(os.environ.get("NDP_PAR", 5 if n_tow <= 2 else 4 if n_tow == 3 else 3))   # ~12 GB per tower-pair worker on the 80 GB card
    codes = []
    for a in range(0, len(todo), par):
        procs = []
        for f in todo[a:a + par]:
            log = open(ROOT / "logs" / f"{name}.f{f}.log", "w")
            procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--name", name, "--set",
                                           json.dumps(over), "--fold", str(f), "--dump", str(tmp / f"f{f}.npz")],
                                          stdout=log, stderr=subprocess.STDOUT, env=env))
        codes += [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"fold workers failed: {codes}; see logs/{name}.f*.log")
    man = json.loads(Path("/workspace/data/manifest.json").read_text())
    tr = Split(ROOT / "cache/train", man["scored_diseases"])
    va = Split(ROOT / "cache/val", man["scored_diseases"])
    dumps = [np.load(tmp / f"f{f}.npz") for f in run_folds]
    eps = [int(e) for e in dumps[0]["eps"]]
    curve = []
    va_all = np.arange(va.n)
    for i, ep in enumerate(eps):
        idx = np.concatenate([d["held"] for d in dumps])
        pred = np.concatenate([d["pf"][i] for d in dumps])
        pan = panel_of(tr, idx, pred)
        s_all, s17 = summarize(pan), summarize(pan, codes=TEST17)
        vs = [summarize(panel_of(va, va_all, d["pv"][i])) for d in dumps]
        vens = summarize(panel_of(va, va_all, np.mean([d["pv"][i] for d in dumps], 0)))
        curve.append({"ep": ep, "cv_r5": s_all["r5"], "cv_k": s_all["k"], "cv17_r5": s17["r5"],
                      "cv17_auc": s17["auc"], "cv17_ap": s17["ap"], "cv17_r1": s17["r1"],
                      "val_r5": float(np.mean([v["r5"] for v in vs])), "val_auc": float(np.mean([v["auc"] for v in vs])),
                      "val_ap": float(np.mean([v["ap"] for v in vs])), "val_r5_foldens": vens["r5"],
                      "per": {c: round(e.get("r5", float("nan")), 4) for c, e in pan.items()}})
        al = all_disease(tr.lab["y"][idx, :, -1], tr.lab["mask"][idx, :, -1], pred, tr.lab["complete_year"][idx])
        curve[-1].update(all_r5=al["r5"], all_auc=al["auc"], all_k=al["k"])
        if "pf_tta" in dumps[0].files:
            t17 = summarize(panel_of(tr, idx, np.concatenate([d["pf_tta"][i] for d in dumps])), codes=TEST17)
            tv = [summarize(panel_of(va, va_all, d["pv_tta"][i])) for d in dumps]
            curve[-1].update(tta17_r5=t17["r5"], tta17_auc=t17["auc"], tta17_ap=t17["ap"],
                             tta_val_r5=float(np.mean([v["r5"] for v in tv])))
    best = max(curve, key=lambda c: c["cv17_r5"])
    last = curve[-1]
    rnd = lambda c: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k != "per"}
    out = {"name": name, "kind": "cv", "cfg": over, "folds": run_folds,
           "minutes": round((time.time() - t0) / 60, 1),
           "last": rnd(last), "best_ep": rnd(best), "curve": [rnd(c) for c in curve], "per_last": last["per"]}
    with open(ROOT / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    # keep the final-epoch out-of-fold / validation risks for later aggregate error analysis
    keep = ROOT / "oof"
    keep.mkdir(exist_ok=True)
    np.savez_compressed(keep / f"{name}.npz", idx=np.concatenate([d["held"] for d in dumps]),
                        pf=np.concatenate([d["pf"][-1] for d in dumps]).astype(np.float16),
                        pv=np.mean([d["pv"][-1] for d in dumps], 0).astype(np.float16),
                        # per-fold-model validation risks: single-model validation metrics (valcmp --single)
                        pvf=np.stack([d["pv"][-1] for d in dumps]).astype(np.float16))
    if "pf_tta" in dumps[0].files:           # same models, test-time-augmented views: oof/<name>_tta.npz
        np.savez_compressed(keep / f"{name}_tta.npz", idx=np.concatenate([d["held"] for d in dumps]),
                            pf=np.concatenate([d["pf_tta"][-1] for d in dumps]).astype(np.float16),
                            pv=np.mean([d["pv_tta"][-1] for d in dumps], 0).astype(np.float16))
    for f in run_folds:
        (tmp / f"f{f}.npz").unlink(missing_ok=True)
    print("RESULT", json.dumps({k: out[k] for k in ("name", "cfg", "minutes", "last", "best_ep")}), flush=True)
    return out


def run_full(cfg: dict, name: str, out_dir: Path) -> dict:
    """Train one model on the whole training partition (all folds) and save the EMA weights.
    Validation is only scored for the record; nothing is selected or fitted on it here."""
    t0 = time.time()
    T = Trainer(cfg)
    if cfg.get("distill", 0.0) > 0 or cfg.get("xdom", 0.0) > 0:
        T.load_soft(None)
    train_idx = np.arange(T.tr.n)
    if cfg["era_mode"] == "icd10only":
        train_idx = train_idx[T.tr.era10[train_idx]]
    model, hist = T.fit(train_idx, None, tag=f"[{name} full]")
    out_dir.mkdir(parents=True, exist_ok=True)
    mcfg = dict(cfg); mcfg["n_era"] = 0          # the era offset (if any) is a training-only nuisance term
    mcfg["n_grp"] = 0 if T.grp_M is None else int(T.grp_M.shape[1])
    mcfg["n_par"] = int(T.par_idx.max()) if cfg.get("mag_par", False) else 0
    mcfg["nxt"], mcfg["n_nxt"] = 0.0, 0         # training-only auxiliary head, not shipped
    state = {k: v for k, v in model.state_dict().items() if "head.era" not in k and not k.startswith("nxt.")}
    torch.save({"state": state, "cfg": mcfg, "diseases": T.diseases, "n_vocab": T.n_vocab,
                "n_pvocab": T.n_pvocab, "horizons": list(HORIZONS)}, out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    curve = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("_")}
             for r in hist]
    out = {"name": name, "kind": "full", "cfg": {k: v for k, v in cfg.items() if DEFAULT.get(k) != v},
           "minutes": round((time.time() - t0) / 60, 1), "last": curve[-1], "curve": curve}
    with open(ROOT / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print("RESULT", json.dumps({k: out[k] for k in ("name", "cfg", "minutes", "last")}), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", default="{}", help="JSON overrides of DEFAULT")
    ap.add_argument("--full", type=Path, default=None,
                    help="train on the whole training partition and save model.pt/config.json here")
    ap.add_argument("--fold", type=int, default=None, help="(worker) train this fold only")
    ap.add_argument("--dump", type=Path, default=None, help="(worker) where to dump fold predictions")
    ap.add_argument("--teach", choices=["cv", "full", "ins", "insfull"], default=None,
                    help="train cross-fitted teacher copies and write soft/<name>_*.npy (targets for `distill`); "
                         "ins / insfull: diagnostic in-sample teachers (label their own training rows)")
    ap.add_argument("--tjob", default=None, help="(worker) teacher job 'f:g'")
    a = ap.parse_args()
    cfg = dict(DEFAULT); cfg.update(json.loads(a.set))
    if a.full is not None:
        import os
        os.environ.update({k: v for k, v in mps_env().items() if k.startswith("CUDA_MPS")})
        run_full(cfg, a.name, a.full)
    elif a.tjob is not None:
        f_, g_ = (int(x) for x in a.tjob.split(":"))
        run_teacher(cfg, a.name, f_, g_, a.dump)
    elif a.teach is not None:
        run_teach(cfg, a.name, a.teach)
    elif a.fold is not None:
        run_fold(cfg, a.name, a.fold, a.dump)
    else:
        run_cv(cfg, a.name)
