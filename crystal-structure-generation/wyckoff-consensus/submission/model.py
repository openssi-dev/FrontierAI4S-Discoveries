"""Decoder-only transformer over Wyckoff-orbit token sequences."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import tokens as T


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.attn_drop = dropout
        self.scale = 1.0 / math.sqrt(d // heads)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.attn_drop if self.training else 0.0
        )
        h = h.transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.proj(h))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x

    def step(self, x, cache, t):
        """Incremental (inference) update for the newest position t. x: [B, 1, d]; cache: [2, B, H, L, dh]."""
        b, _, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, 1, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        cache[0, :, :, t : t + 1] = k
        cache[1, :, :, t : t + 1] = v
        # one query against the cached keys: written out, because F.scaled_dot_product_attention is several times
        # slower for this shape (many rows, a single query position)
        w = torch.softmax((q @ cache[0, :, :, : t + 1].transpose(-1, -2)) * self.scale, dim=-1)
        h = (w.to(q.dtype) @ cache[1, :, :, : t + 1]).transpose(1, 2).reshape(b, 1, d)
        x = x + self.proj(h)
        x = x + self.ff(self.ln2(x))
        return x


def element_features():
    """Fixed periodic-table descriptors [NZ, F] (not learned, not stored in the checkpoint)."""
    import warnings

    import numpy as np
    from pymatgen.core import Element

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for z in range(1, T.NZ + 1):
            el = Element.from_Z(z)
            f = np.zeros(18 + 7 + 4 + 12 + 8, dtype=np.float32)
            f[el.group - 1] = 1.0
            f[18 + el.row - 1] = 1.0
            f[25 + "spdf".index(el.block)] = 1.0
            for ox in el.common_oxidation_states:
                if -4 <= ox <= 7:
                    f[29 + ox + 4] = 1.0
            x = el.X
            x_ok = x is not None and x == x
            radius = el.atomic_radius
            ionic = el.average_ionic_radius
            n_f = (z - 57) / 14.0 if el.is_lanthanoid else ((z - 89) / 14.0 if el.is_actinoid else 0.0)
            f[41:] = [
                (float(x) - 1.7) / 0.7 if x_ok else 0.0,
                0.0 if x_ok else 1.0,
                (float(radius) - 1.4) / 0.4 if radius is not None else 0.0,
                float(el.mendeleev_no or 50.0) / 50.0 - 1.0,
                float(np.log(float(el.atomic_mass))) / 2.0 - 2.0,
                (float(ionic) - 0.9) / 0.3 if ionic is not None else 0.0,
                n_f,
                1.0 if (el.is_lanthanoid or el.is_actinoid) else 0.0,
            ]
            rows.append(f)
    return torch.from_numpy(np.stack(rows))


class WyckoffLM(nn.Module):
    def __init__(self, d_model=512, n_layer=8, n_head=8, dropout=0.1, elem_feat=False, n_prop=0):
        super().__init__()
        self.config = dict(d_model=d_model, n_layer=n_layer, n_head=n_head, dropout=dropout, elem_feat=elem_feat,
                           n_prop=n_prop)
        self.n_prop = n_prop
        if n_prop:
            # property regression read from the hidden state at the last token of a complete sequence
            self.prop = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_prop))
            self.register_buffer("prop_mean", torch.zeros(n_prop))
            self.register_buffer("prop_std", torch.ones(n_prop))
        self.elem_feat = elem_feat
        if elem_feat:
            feats = element_features()
            self.register_buffer("feats", feats, persistent=False)
            self.ef_in = nn.Sequential(nn.Linear(feats.shape[1], d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.ef_out = nn.Sequential(nn.Linear(feats.shape[1], d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.tok = nn.Embedding(T.VOCAB, d_model)
        self.typ = nn.Embedding(T.N_TYPES, d_model)  # type of the token being fed
        self.nxt = nn.Embedding(T.N_TYPES, d_model)  # type of the token to predict
        self.pos = nn.Embedding(T.MAX_LEN, d_model)
        self.sg = nn.Embedding(231, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_head, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, T.VOCAB)
        self.apply(self._init)
        for block in self.blocks:
            nn.init.normal_(block.proj.weight, std=0.02 / math.sqrt(2 * n_layer))
            nn.init.normal_(block.ff[2].weight, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, toks, types, next_types, sg, return_hidden=False):
        """toks/types/next_types: [B, N]; sg: [B] (0 when not yet known)."""
        n = toks.shape[1]
        pos = torch.arange(n, device=toks.device)
        x = self.tok(toks) + self.typ(types) + self.nxt(next_types) + self.pos(pos)[None]
        if self.elem_feat:
            is_el = (toks >= T.A0) & (toks < T.A0 + T.NZ)
            emb = self.ef_in(self.feats)[(toks - T.A0).clamp(0, T.NZ - 1)]
            x = x + torch.where(is_el[..., None], emb, torch.zeros_like(emb))
        # the space group conditions every position from its own token onwards
        sg_emb = self.sg(sg)[:, None, :].expand(-1, n, -1)
        known = ((types == T.T_SG).cumsum(1) > 0)[..., None]
        x = x + torch.where(known, sg_emb, torch.zeros_like(sg_emb))
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        h = self.ln(x)
        logits = self.head(h)
        if self.elem_feat:
            extra = h @ self.ef_out(self.feats).t().to(h.dtype)
            logits = torch.cat(
                [logits[..., : T.A0], logits[..., T.A0 : T.A0 + T.NZ] + extra, logits[..., T.A0 + T.NZ :]], dim=-1
            )
        if return_hidden:
            return logits, h
        return logits

    def new_cache(self, batch, device, dtype=torch.bfloat16, length=T.MAX_LEN):
        d = self.config["d_model"]
        h = self.config["n_head"]
        return torch.zeros((len(self.blocks), 2, batch, h, length, d // h), device=device, dtype=dtype)

    def step(self, tok, typ, nxt, sg, t, cache):
        """Logits for the token after position t, feeding only the newest token (key/value cache).

        tok/typ/nxt/sg: [B]; t: int position of the fed token; cache from new_cache()."""
        x = self.tok(tok) + self.typ(typ) + self.nxt(nxt) + self.pos.weight[t][None]
        if self.elem_feat:
            is_el = (tok >= T.A0) & (tok < T.A0 + T.NZ)
            emb = self.ef_in(self.feats)[(tok - T.A0).clamp(0, T.NZ - 1)]
            x = x + torch.where(is_el[:, None], emb, torch.zeros_like(emb))
        x = x + torch.where((sg > 0)[:, None], self.sg(sg), torch.zeros_like(x))
        x = x[:, None, :]
        for i, block in enumerate(self.blocks):
            x = block.step(x.to(cache.dtype), cache[i], t)
        h = self.ln(x[:, 0])
        logits = self.head(h)
        if self.elem_feat:
            extra = h @ self.ef_out(self.feats).t().to(h.dtype)
            logits = torch.cat(
                [logits[..., : T.A0], logits[..., T.A0 : T.A0 + T.NZ] + extra, logits[..., T.A0 + T.NZ :]], dim=-1
            )
        return logits

    def predict_props(self, h_last):
        """h_last: [B, d] hidden state at the final lattice token -> de-standardised properties [B, n_prop]."""
        return self.prop(h_last).float() * self.prop_std + self.prop_mean


def type_mask_table(device):
    """[N_TYPES, VOCAB] additive mask restricting logits to the token range of a type."""
    mask = torch.full((T.N_TYPES, T.VOCAB), float("-inf"))
    for t, (lo, hi) in T.TYPE_RANGE.items():
        mask[t, lo:hi] = 0.0
    mask[T.T_NONE, T.PAD] = 0.0
    return mask.to(device)
