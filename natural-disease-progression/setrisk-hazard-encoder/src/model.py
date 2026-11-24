"""Set-of-summary-tokens patient encoder with a magnitude x time-shape cumulative-hazard head."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

NUMF = 16
NH = 13


class TokenEmbed(nn.Module):
    """code + parent(hierarchy) + type embeddings, type-slotted numeric projection, and an
    optional per-code piecewise-linear value embedding (interpolated knot embeddings)."""

    def __init__(self, n_vocab: int, n_pvocab: int, d: int, num_slot: torch.Tensor, cfg: dict,
                 alias: torch.Tensor | None = None):
        super().__init__()
        self.d = d
        self.use_alias = bool(cfg.get("alias", False)) and alias is not None
        if self.use_alias:   # raw ICD-9 code -> candidate ICD-10 categories (shared embeddings)
            self.register_buffer("alias", alias.long(), persistent=False)
            self.register_buffer("alias_n", (alias > 0).sum(1, keepdim=True).clamp(min=1).float(), persistent=False)
        self.code = nn.Embedding(n_vocab, d, padding_idx=0)
        self.parent = nn.Embedding(n_pvocab, d, padding_idx=0) if cfg.get("parent", True) else None
        self.type_emb = nn.Embedding(5, d, padding_idx=0)
        self.num = nn.Linear(NUMF * 4, d)
        self.knots = int(cfg.get("ple_knots", 9))
        self.use_ple = bool(cfg.get("ple", True))
        if self.use_ple:
            self.register_buffer("num_slot", num_slot.long(), persistent=False)
            n_slot = int(num_slot.max()) + 1
            self.val = nn.Embedding(n_slot * self.knots, d)
            nn.init.normal_(self.val.weight, std=0.02)
            self.stat_gate = nn.Parameter(torch.ones(4, d))
        self.drop_code = float(cfg.get("code_dropout", 0.0))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.code.weight, std=0.05)
        with torch.no_grad():
            self.code.weight[0].zero_()

    def forward(self, b: dict) -> torch.Tensor:
        ty = b["ty"]
        if self.use_alias:
            # effective table: an ICD-9 code's embedding = own vector + mean of its ICD-10 category vectors
            w = self.code.weight
            table = w + w[self.alias].sum(1) / self.alias_n
            x = F.embedding(b["kid"], table) + self.type_emb(ty)
        else:
            ce = self.code(b["kid"])
            if self.training and self.drop_code > 0:   # hierarchical back-off: the token keeps its parent,
                keep = torch.rand(b["kid"].shape, device=ce.device) >= self.drop_code   # type and values
                ce = ce * keep[..., None]
            x = ce + self.type_emb(ty)
        if self.parent is not None:
            x = x + self.parent(b["pid"])
        slot = F.one_hot((ty - 1).clamp(min=0), 4).to(b["f"].dtype)          # [B,L,4]
        fs = (slot[..., :, None] * b["f"][..., None, :]).flatten(2)          # [B,L,4*NUMF]
        x = x + self.num(fs)
        if self.use_ple:
            s = self.num_slot[b["kid"]]                                       # [B,L]
            z = b["z"][..., [0, 2, 3, 4]].clamp(-2.999, 2.999)                # last,min,max,mean
            pos = (z + 3.0) / 6.0 * (self.knots - 1)
            lo = pos.floor().long().clamp(max=self.knots - 2)
            w = (pos - lo).unsqueeze(-1)
            base = (s * self.knots)[..., None]
            e = (1 - w) * self.val(base + lo) + w * self.val(base + lo + 1)   # [B,L,4,d]
            e = (e * self.stat_gate).sum(2)
            x = x + e * (b["zok"] & (s > 0))[..., None]
        x = x + self.out(x)
        return self.norm(x) * b["mask"][..., None]


class Block(nn.Module):
    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class Pool(nn.Module):
    """Per-modality masked means + global max + learned-query attention pooling."""

    def __init__(self, d: int, n_query: int, heads: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_query, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n_query = n_query
        self.out_dim = d * (4 + 1 + n_query) + 4

    def forward(self, x, b):
        m, ty = b["mask"], b["ty"]
        parts = []
        cnts = []
        for t in (1, 2, 3, 4):
            mt = (ty == t)[..., None].to(x.dtype)
            c = mt.sum(1)
            parts.append((x * mt).sum(1) / c.clamp(min=1))
            cnts.append(torch.log1p(c) / 4)
        parts.append(x.masked_fill(~m[..., None], -1e4).max(1).values * m.any(1, keepdim=True))
        q = self.q[None].expand(x.shape[0], -1, -1)
        pad = ~m
        pad = pad & ~(pad.all(1, keepdim=True))   # never mask a whole row
        a = self.attn(q, x, x, key_padding_mask=pad, need_weights=False)[0]
        parts.append(a.flatten(1))
        parts.append(torch.cat(cnts, 1))
        return torch.cat(parts, 1)


class LabelAttn(nn.Module):
    """Label-wise attention decoder: every output (disease / death) owns a query that attends over
    the encoded token set; its attended value vector gives a disease-specific additive term on the
    log 365-day hazard (zero-initialised, so the model starts from the pooled-trunk solution)."""

    def __init__(self, d: int, n_out: int, d_k: int = 64, d_v: int = 64, drop: float = 0.0):
        super().__init__()
        self.key = nn.Linear(d, d_k)
        self.val = nn.Sequential(nn.Linear(d, d_v), nn.SiLU())
        self.q = nn.Parameter(torch.randn(n_out, d_k) * 0.05)
        self.out = nn.Parameter(torch.zeros(n_out, d_v))
        self.scale = d_k ** -0.5
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        logits = torch.einsum("bld,jd->bjl", self.key(x), self.q.to(x.dtype)) * self.scale
        a = logits.masked_fill(~mask[:, None, :], -1e4).softmax(-1)          # [B,J,L]
        att = torch.einsum("bjl,blv->bjv", a, self.drop(self.val(x)) * mask[..., None])
        return (att * self.out[None].to(att.dtype)).sum(-1)                  # [B,J]


class HazardHead(nn.Module):
    """risk_j(t_k | x) = 1 - exp(-exp(a_j(x)) * F_jk(x)); a_j is the log 365-day cumulative hazard
    and F_j. a learned, patient-specific distribution of that hazard over the 13 intervals."""

    def __init__(self, d_in: int, n_out: int, rank: int, prior_logit: torch.Tensor | None = None,
                 n_era: int = 0, late: tuple = (), n_grp: int = 0, dom_rank: int = 0,
                 mag_rank: int = 0, n_par: int = 0):
        super().__init__()
        self.n_out = n_out
        # group factors (`grp`): the last n_grp outputs are hazards of coarse events ("first new
        # record of any scored disease", "... of any disease of ICD chapter c"), trained on their own
        # (much more frequent) targets. Their centred log hazards enter the log hazard of every
        # member disease through learned coefficients: a disease-level hazard is modelled as a
        # deviation from the general and the chapter-level propensity.
        self.n_grp = int(n_grp)
        if self.n_grp:
            self.grp_gamma = nn.Parameter(torch.zeros(n_out - self.n_grp, self.n_grp))
            self.register_buffer("grp_M", torch.zeros(n_out - self.n_grp, self.n_grp))
        # `late`: training-only follow-up horizons beyond 365 d (days). The same patient-specific
        # hazard curve is continued over them; exp(a) stays the 365-day cumulative hazard.
        late = tuple(float(x) for x in (late or ()))
        n_h = NH + len(late)
        # `mag_rank` r > 0: low-rank read-out — the log 365-day hazards of all outcomes are linear in
        # r shared risk factors u(x) = U h(x) instead of owning a free d_in-dimensional read-out each
        # (an outcome with a few dozen events cannot determine 512 weights).
        self.mag_rank = int(mag_rank)
        if self.mag_rank:
            self.mag_u = nn.Linear(d_in, self.mag_rank, bias=False)
            self.mag = nn.Linear(self.mag_rank, n_out)
        else:
            self.mag = nn.Linear(d_in, n_out)
        # `n_par` > 0: hierarchical read-out — outcome j also receives the read-outs of its ICD-10
        # chapter and of its two-character block (`par_idx`, filled by the trainer; index n_par = none):
        # a_j(x) = (w_j + w_block(j) + w_chapter(j)) . h(x). Sibling categories pool their events.
        self.n_par = int(n_par)
        if self.n_par:
            self.mag_par = nn.Linear(d_in, self.n_par, bias=False)
            nn.init.zeros_(self.mag_par.weight)
            self.register_buffer("par_idx", torch.full((n_out, 2), self.n_par, dtype=torch.long))
        self.shape_base = nn.Parameter(torch.zeros(n_out, n_h))
        self.shape_u = nn.Linear(d_in, rank, bias=False)
        self.shape_v = nn.Parameter(torch.zeros(rank, n_out, n_h))
        nn.init.normal_(self.shape_v, std=0.01)
        nn.init.normal_(self.mag.weight, std=0.4 / self.mag_rank ** 0.5 if self.mag_rank else 0.01)
        with torch.no_grad():
            if prior_logit is not None:
                self.mag.bias.copy_(prior_logit)
            else:
                self.mag.bias.fill_(-5.0)
            # interval lengths: 12 x 30 days + 5 days (+ the late follow-up intervals)
            edges = [365.0] + list(late)
            base = torch.log(torch.tensor([30.0] * 12 + [5.0] + [b - a for a, b in zip(edges, edges[1:])]) / 365.0)
            self.shape_base.copy_(base[None].expand(n_out, -1))
        # training-only nuisance offsets per label domain (ICD-9-era under-recording, pseudo-index
        # selection): additive on the log hazard and on the time-shape logits; never used at inference
        self.era = nn.Parameter(torch.zeros(n_era, n_out)) if n_era else None
        self.era_shape = nn.Parameter(torch.zeros(n_era, n_out, n_h)) if n_era else None
        # `dom_rank` r > 0: the nuisance domains may also deviate from the target-domain log hazard
        # in a patient-specific way, a_j(x) += sum_r u_er(x) v_erj (zero-initialised, low rank);
        # like the constant offsets it exists during training only (parameter names start with
        # `era`, which the checkpoint writer drops).
        self.era_rank = int(dom_rank) if n_era else 0
        if self.era_rank:
            self.era_u = nn.Linear(d_in, n_era * self.era_rank, bias=False)
            self.era_v = nn.Parameter(torch.zeros(n_era, self.era_rank, n_out))

    def forward(self, h, era=None, return_log=False, extra=None, full=False):
        a = self.mag(self.mag_u(h) if self.mag_rank else h).float()
        if self.n_par:
            g = F.pad(self.mag_par(h).float(), (0, 1))            # last column: "no parent" = 0
            a = a + g[:, self.par_idx[:, 0]] + g[:, self.par_idx[:, 1]]
        if self.n_grp:
            J = self.n_out - self.n_grp
            g = a[:, J:] - self.mag.bias[J:].float()              # centred group log hazards [B,G]
            a = torch.cat([a[:, :J] + g @ (self.grp_gamma * self.grp_M).t(), a[:, J:]], 1)
        if extra is not None:
            extra = extra.float()
            a = a + (F.pad(extra, (0, self.n_out - extra.shape[1])) if extra.shape[1] < self.n_out else extra)
        s = self.shape_base[None] + torch.einsum("br,rjk->bjk", self.shape_u(h).float(), self.shape_v)
        if self.era is not None and era is not None:
            era = era.float()                  # [B, n_era] domain indicators
            a = a + era @ self.era
            if self.era_rank:
                u = self.era_u(h).float().view(h.shape[0], -1, self.era_rank)       # [B, E, r]
                a = a + torch.einsum("be,ber,erj->bj", era, u, self.era_v)
            s = s + torch.einsum("be,ejk->bjk", era, self.era_shape)
        a = a.clamp(-18, 4)
        if not full:                           # the 13 official horizons only (inference)
            s = s[..., :NH]
        # cumulative allocation, normalised so that F(365 d) = 1; later horizons continue above 1
        logF = torch.logcumsumexp(s, -1) - torch.logsumexp(s[..., :NH], -1, keepdim=True)
        logH = a[..., None] + logF            # log cumulative hazard
        if return_log:
            return logH
        return -torch.expm1(-torch.exp(logH))


def _build_expert(m: nn.Module, d: int, n_out: int, cfg: dict, prior_logit) -> None:
    """Attach one expert (pooling -> residual trunk -> hazard head) to module `m`."""
    m.pool = Pool(d, int(cfg.get("n_query", 4)), int(cfg.get("heads", 4)))
    width = int(cfg.get("width", 512))
    drop = float(cfg.get("drop", 0.2))
    # `phen_attn_in`: the token-level phenotype detectors (one output per disease family, see
    # SetRisk.phen_la) are also an input of the trunk, next to the pooled token set.
    n_in = m.pool.out_dim + 64 + ((n_out - 1 - int(cfg.get("n_grp", 0))) if cfg.get("phen_attn_in", False) else 0)
    m.trunk_in = nn.Sequential(nn.LayerNorm(n_in), nn.Dropout(float(cfg.get("in_drop", 0.1))),
                               nn.Linear(n_in, width), nn.SiLU())
    m.res = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                         nn.Dropout(drop), nn.Linear(width, width))
                           for _ in range(int(cfg.get("res_blocks", 1)))])
    m.final = nn.Sequential(nn.LayerNorm(width), nn.Dropout(drop))
    m.head = HazardHead(width, n_out, int(cfg.get("shape_rank", 8)), prior_logit,
                        n_era=int(cfg.get("n_era", 0)), late=tuple(cfg.get("late") or ()),
                        n_grp=int(cfg.get("n_grp", 0)),
                        dom_rank=int(cfg.get("dom_rank", 0)) if int(cfg.get("n_era", 0)) else 0,
                        mag_rank=int(cfg.get("mag_rank", 0)), n_par=int(cfg.get("n_par", 0)))
    # `mag_tie`: input-output tying — the read-out of disease j gets a component M e_j, where e_j is
    # the *input* embedding of the diagnosis token of category j in this expert's encoder: diseases
    # the encoder represents alike as history share their read-out direction (learned similarity).
    if cfg.get("mag_tie", False):
        m.tie_proj = nn.Linear(width, d, bias=False)
        nn.init.zeros_(m.tie_proj.weight)


def _expert_encode(m: nn.Module, x, b, demo, det=None):
    parts = [m.pool(x, b), demo] if det is None else [m.pool(x, b), demo, det.to(demo.dtype)]
    h = m.trunk_in(torch.cat(parts, 1))
    for r in m.res:
        h = h + r(h)
    return m.final(h)


class Expert(nn.Module):
    """One internal expert: its own pooling queries, trunk and cumulative-hazard head, reading the
    shared token encoder. All experts are trained jointly in one graph (shared encoder gradients)."""

    def __init__(self, d: int, n_out: int, cfg: dict, prior_logit, enc_args=None):
        super().__init__()
        _build_expert(self, d, n_out, cfg, prior_logit)
        if enc_args is not None:   # `towers`: the expert also owns its token embedding, set encoder
            n_vocab, n_pvocab, num_slot, alias = enc_args             # and demographic MLP
            self.embed = TokenEmbed(n_vocab, n_pvocab, d, num_slot, cfg, alias)
            self.blocks = nn.ModuleList([Block(d, int(cfg.get("heads", 4)), float(cfg.get("attn_drop", 0.1)))
                                         for _ in range(int(cfg.get("layers", 2)))])
            self.demo = nn.Sequential(nn.Linear(int(cfg.get("n_demo", 8)), 64), nn.SiLU(), nn.Linear(64, 64))


class SetRisk(nn.Module):
    def __init__(self, n_vocab, n_pvocab, n_dis, num_slot, cfg: dict, prior_logit=None, alias=None):
        super().__init__()
        d = int(cfg.get("d", 192))
        self.cfg = cfg
        self.embed = TokenEmbed(n_vocab, n_pvocab, d, num_slot, cfg, alias)
        self.blocks = nn.ModuleList([Block(d, int(cfg.get("heads", 4)), float(cfg.get("attn_drop", 0.1)))
                                     for _ in range(int(cfg.get("layers", 2)))])
        nd = int(cfg.get("n_demo", 8))
        self.demo = nn.Sequential(nn.Linear(nd, 64), nn.SiLU(), nn.Linear(64, 64))
        width = int(cfg.get("width", 512))
        self.n_dis = n_dis
        n_out = n_dis + 1 + int(cfg.get("n_grp", 0))               # diseases, death, group factors
        _build_expert(self, d, n_out, cfg, prior_logit)            # expert 0 (legacy parameter names)
        self.K = int(cfg.get("experts", 1))
        enc_args = (n_vocab, n_pvocab, num_slot, alias) if cfg.get("towers", False) else None
        self.experts = nn.ModuleList([Expert(d, n_out, cfg, prior_logit, enc_args) for _ in range(self.K - 1)])
        self.width = width
        if cfg.get("mag_tie", False):       # vocabulary ids of the 'D:<category>' tokens (filled by the trainer)
            self.register_buffer("tie_kid", torch.zeros(n_dis, dtype=torch.long))
        # masked-diagnosis "phenotype" head: P(disease family j is in the record | record with j's
        # codes hidden). Auxiliary training target; with phen_link its logit also enters the hazard.
        self.phen = nn.Linear(width * self.K, n_dis) if float(cfg.get("phen", 0.0)) > 0 else None
        self.phen_gamma = (nn.Parameter(torch.zeros(n_dis + 1))
                           if self.phen is not None and cfg.get("phen_link", False) else None)
        if self.phen is not None:
            nn.init.normal_(self.phen.weight, std=0.01)
            nn.init.constant_(self.phen.bias, -4.0)
        # masked-token head: which lab items / drug products were hidden from the record? Scored
        # against the (tied) parent-code embedding table, so the auxiliary task trains the embeddings.
        self.mtm_proj = nn.Linear(width * self.K, d) if float(cfg.get("mtm", 0.0)) > 0 else None
        self.mtm_bias = nn.Parameter(torch.full((n_pvocab,), -5.0)) if self.mtm_proj is not None else None
        if self.mtm_proj is not None:
            nn.init.zeros_(self.mtm_proj.weight)
            nn.init.zeros_(self.mtm_proj.bias)
        # next-stay content head (training-only auxiliary target of the pseudo-index rows; see train.py)
        self.nxt = (nn.Linear(width * self.K, int(cfg["n_nxt"]))
                    if float(cfg.get("nxt", 0.0)) > 0 and int(cfg.get("n_nxt", 0)) > 0 else None)
        if self.nxt is not None:
            nn.init.normal_(self.nxt.weight, std=0.01)
        self.label_attn = (LabelAttn(d, n_dis + 1, int(cfg.get("la_dk", 64)), int(cfg.get("la_dv", 64)),
                                     float(cfg.get("la_drop", 0.1))) if cfg.get("label_attn", False) else None)
        # optional token-level phenotype detector: every disease family owns an attention query over
        # the encoded token set; its output is added to the phenotype logit (and so reaches the hazard
        # through phen_link). Trained by the abundant masked-diagnosis targets.
        self.phen_la = (LabelAttn(d, n_dis, int(cfg.get("la_dk", 64)), int(cfg.get("la_dv", 64)),
                                  float(cfg.get("la_drop", 0.1)))
                        if self.phen is not None and cfg.get("phen_attn", False) else None)
        assert self.label_attn is None or self.phen_la is None
        # `phen_attn: "all"`: every further expert tower owns such a detector over its own encoded
        # tokens; the phenotype logit receives the mean of the towers' detector outputs.
        if self.phen_la is not None and cfg.get("phen_attn") == "all" and enc_args is not None and self.K > 1:
            self.phen_la_x = nn.ModuleList([LabelAttn(d, n_dis, int(cfg.get("la_dk", 64)), int(cfg.get("la_dv", 64)),
                                                      float(cfg.get("la_drop", 0.1))) for _ in range(self.K - 1)])

    def _tokens(self, m: nn.Module, b: dict):
        p = float(self.cfg.get("tower_drop", 0.0))
        if self.training and p > 0:          # every tower sees its own random subset of the token set
            keep = torch.rand(b["mask"].shape, device=b["mask"].device) >= p
            b = dict(b)
            for k in ("kid", "pid", "ty"):
                b[k] = b[k] * keep
            b["f"], b["z"] = b["f"] * keep[..., None], b["z"] * keep[..., None]
            b["zok"], b["mask"] = b["zok"] & keep, b["mask"] & keep
        x = m.embed(b)
        pad = ~b["mask"]
        pad = pad & ~(pad.all(1, keepdim=True))
        for blk in m.blocks:
            x = blk(x, pad)
        return x * b["mask"][..., None], m.demo(b["demo"]), b

    def encode(self, b: dict) -> torch.Tensor:
        x, demo, b0 = self._tokens(self, b)
        det_in = bool(self.cfg.get("phen_attn_in", False)) and self.phen_la is not None
        pla = self.phen_la(x, b0["mask"]) if self.phen_la is not None else None
        h = _expert_encode(self, x, b0, demo, pla if det_in else None)
        if self.K > 1:                       # [B, K*width]: the experts' trunk vectors side by side
            hs, plas = [h], [pla]
            for i, m in enumerate(self.experts):   # an expert reads the shared token encoder or its own tower
                xk, dk, bk = self._tokens(m, b) if hasattr(m, "embed") else (x, demo, b0)
                pk = self.phen_la_x[i](xk, bk["mask"]) if hasattr(self, "phen_la_x") else None
                hs.append(_expert_encode(m, xk, bk, dk, (pla if pk is None else pk) if det_in else None))
                plas.append(pk)
            h = torch.cat(hs, 1)
            if hasattr(self, "phen_la_x"):   # phenotype logit: mean of the towers' detector outputs
                pla = sum(plas) / self.K
        if self.label_attn is not None:      # carried next to the trunk vector, split again in decode()
            h = torch.cat([h, self.label_attn(x, b0["mask"]).to(h.dtype)], 1)
        if pla is not None:
            h = torch.cat([h, pla.to(h.dtype)], 1)
        return h

    def phen_logits(self, h):
        W = self.width * self.K
        out = self.phen(h[:, :W]).float()
        return out + h[:, W:].float() if self.phen_la is not None else out

    def nxt_logits(self, h):
        return self.nxt(h[:, :self.width * self.K]).float()

    def mtm_logits(self, h):
        z = self.mtm_proj(h[:, :self.width * self.K])
        return (z @ self.embed.parent.weight.t().to(z.dtype)).float() * self.embed.d ** -0.5 + self.mtm_bias

    def heads(self) -> list:
        return [self.head] + [m.head for m in self.experts]

    def tie_term(self, k: int, hk: torch.Tensor):
        """`mag_tie` component of expert k's log hazards [B, n_dis + 1] (death: 0), or None."""
        if not hasattr(self, "tie_kid"):
            return None
        m = self if k == 0 else self.experts[k - 1]
        E = (m.embed if hasattr(m, "embed") else self.embed).code.weight[self.tie_kid]       # [D, d]
        z = m.tie_proj(hk)
        return F.pad((z @ E.t().to(z.dtype)).float() * self.embed.d ** -0.5, (0, 1))

    @staticmethod
    def _add(a, b):
        return b if a is None else a if b is None else a.float() + b

    # --- per-tower training path (`tower_streams: "split"`) -------------------------------------
    # Every expert tower can be run on its own rows. The phenotype link of tower k then uses the
    # tower's own share of the joint phenotype logit: phen(x) = b + sum_k W_k h_k(x) is split as
    # phi_k = W_k h_k + b / K and tower k adds gamma * K * phi_k to its log hazard. The mean over
    # towers of the log cumulative hazards is gamma * phen(x) + mean of the heads, i.e. exactly
    # what decode() computes, so inference is unchanged.
    def encode_tower(self, k: int, b: dict) -> torch.Tensor:
        m = self if k == 0 else self.experts[k - 1]
        assert hasattr(m, "embed") and self.label_attn is None and self.phen_la is None
        x, demo, bk = self._tokens(m, b)
        return _expert_encode(m, x, bk, demo)                       # [B, width]

    def phen_share(self, k: int, hk: torch.Tensor) -> torch.Tensor:
        W = self.phen.weight[:, k * self.width:(k + 1) * self.width]
        return F.linear(hk, W.to(hk.dtype)).float() * self.K + self.phen.bias.float()

    def decode_tower(self, k: int, hk: torch.Tensor, era=None, full: bool = True) -> torch.Tensor:
        extra = None
        if self.phen_gamma is not None:
            extra = F.pad(self.phen_share(k, hk), (0, 1)) * self.phen_gamma
        extra = self._add(extra, self.tie_term(k, hk))
        return self.heads()[k](hk, era, True, extra, full)[:, :self.n_dis + 1]

    def decode(self, h, era=None, return_log=False, per_expert=False, full=False, groups=False):
        """Risk [B,J,13] (or log cumulative hazard). With K experts the prediction is the mean of
        the experts' log cumulative hazards (monotone in time because each one is);
        `per_expert=True` returns the stacked log hazards [K,B,J,13] for the training loss;
        `groups=True` keeps the group-factor outputs after the J = n_dis + 1 scored ones."""
        J = self.n_dis + 1 if not groups else None
        extra = None
        W = self.width * self.K
        if self.label_attn is not None:
            h, extra = h[:, :W], h[:, W:]
        pla = None
        if self.phen_la is not None:
            h, pla = h[:, :W], h[:, W:]
        if self.phen_gamma is not None:      # "how likely is j already present but uncoded" -> log hazard
            ph = self.phen(h).float()
            if pla is not None:
                ph = ph + pla.float()
            link = F.pad(ph, (0, 1)) * self.phen_gamma
            extra = link if extra is None else extra.float() + link
        if self.K == 1:
            out = self.head(h, era, return_log or per_expert, self._add(extra, self.tie_term(0, h)), full)[:, :J]
            return out[None] if per_expert else out
        hk = [h[:, k * self.width:(k + 1) * self.width] for k in range(self.K)]
        logH = torch.stack([hd(hk[k], era, True, self._add(extra, self.tie_term(k, hk[k])), full)
                            for k, hd in enumerate(self.heads())])[:, :, :J]
        if per_expert:
            return logH
        logH = logH.mean(0)
        return logH if return_log else -torch.expm1(-torch.exp(logH))

    def forward(self, b: dict, era=None, return_log=False):
        h = self.encode(b)
        return self.decode(h, era, return_log), h
