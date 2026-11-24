"""PDENet: a boundary-aware ConvNeXt U-Net with FiLM conditioning for multi-PDE block-autoregressive prediction.

One network for every dataset. Input: `ctx` context frames of up to `cmax` physical channels (instance-normalized,
zero-padded channel slots), positional Fourier features, and a conditioning vector built from the case metadata.
Output: the next `n_out` frames (residual to the last context frame) plus per-channel global offset / gain heads.
Convolutions pad circularly along periodic axes and with zeros along wall/open axes.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_bc(x, p, per):
    """Pad (B, C, X, Y) by p on each side: circular where the axis is periodic, zeros otherwise."""
    if p == 0:
        return x
    px, py = per
    if px and py:
        return F.pad(x, (p, p, p, p), mode="circular")
    if px:
        x = F.pad(x, (0, 0, p, p), mode="circular")
        return F.pad(x, (p, p, 0, 0))
    if py:
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        return F.pad(x, (0, 0, p, p))
    return F.pad(x, (p, p, p, p))


def warp_bilinear(src, flow, per):
    """Backward warp. src: (B, C, X, Y); flow: (B, K, C, 2, X, Y) displacement in grid cells. Returns (B, K, C, X, Y)
    with out[x] = src[x - flow[x]] (bilinear; indices wrap along periodic axes and are clamped otherwise)."""
    B, K, C, _, X, Y = flow.shape
    gx = torch.arange(X, device=src.device, dtype=flow.dtype)[:, None] - flow[:, :, :, 0]
    gy = torch.arange(Y, device=src.device, dtype=flow.dtype)[None, :] - flow[:, :, :, 1]
    if not per[0]:
        gx = gx.clamp(0, X - 1)
    if not per[1]:
        gy = gy.clamp(0, Y - 1)
    x0f, y0f = torch.floor(gx), torch.floor(gy)
    wx, wy = gx - x0f, gy - y0f
    x0, y0 = x0f.long(), y0f.long()
    x1, y1 = x0 + 1, y0 + 1
    if per[0]:
        x0, x1 = x0 % X, x1 % X
    else:
        x1 = x1.clamp(max=X - 1)
    if per[1]:
        y0, y1 = y0 % Y, y1 % Y
    else:
        y1 = y1.clamp(max=Y - 1)
    flat = src.reshape(B, 1, C, X * Y).expand(B, K, C, X * Y)

    def tap(ix, iy):
        return torch.gather(flat, 3, (ix * Y + iy).reshape(B, K, C, X * Y)).reshape(B, K, C, X, Y)

    return (tap(x0, y0) * (1 - wx) + tap(x1, y0) * wx) * (1 - wy) + (tap(x0, y1) * (1 - wx) + tap(x1, y1) * wx) * wy


class LayerNorm2d(nn.Module):
    """Channel LayerNorm for NCHW tensors."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c)); self.bias = nn.Parameter(torch.zeros(c)); self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class Block(nn.Module):
    """ConvNeXt block with FiLM: dw kxk -> LN -> FiLM -> 1x1 (x4) -> GELU -> 1x1, residual."""

    def __init__(self, c, cond_dim, k=7, mult=4, ls_init=1e-2, dil=1):
        super().__init__()
        self.k, self.dil = k, int(dil)
        self.dw = nn.Conv2d(c, c, k, groups=c, dilation=self.dil)
        self.norm = nn.LayerNorm(c, eps=1e-6)
        self.film = nn.Linear(cond_dim, 2 * c)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.pw1 = nn.Linear(c, mult * c)
        self.pw2 = nn.Linear(mult * c, c)
        self.gamma = nn.Parameter(torch.full((c,), ls_init))

    def forward(self, x, z, per):
        y = self.dw(pad_bc(x, self.dil * (self.k // 2), per))
        y = y.permute(0, 2, 3, 1)
        y = self.norm(y)
        g, b = self.film(z).chunk(2, dim=-1)
        y = y * (1 + g[:, None, None, :]) + b[:, None, None, :]
        y = self.pw2(F.gelu(self.pw1(y)))
        y = (y * self.gamma).permute(0, 3, 1, 2)
        return x + y


class AttnBlock(nn.Module):
    """Global self-attention over the coarsest grid (no positional embedding; convolutions carry locality)."""

    def __init__(self, c, cond_dim, heads=8, ls_init=1e-2):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(c, eps=1e-6)
        self.film = nn.Linear(cond_dim, 2 * c)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
        self.gamma = nn.Parameter(torch.full((c,), ls_init))

    def forward(self, x, z, per):
        B, C, H, W = x.shape
        y = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        y = self.norm(y)
        g, b = self.film(z).chunk(2, dim=-1)
        y = y * (1 + g[:, None, :]) + b[:, None, :]
        q, k, v = self.qkv(y).reshape(B, H * W, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(B, H * W, C)
        y = self.proj(y) * self.gamma
        return x + y.reshape(B, H, W, C).permute(0, 3, 1, 2)


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm = LayerNorm2d(cin)
        self.conv = nn.Conv2d(cin, cout, 2, stride=2)

    def forward(self, x):
        return self.conv(self.norm(x))


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm = LayerNorm2d(cin)
        self.conv = nn.ConvTranspose2d(cin, cout, 2, stride=2)

    def forward(self, x):
        return self.conv(self.norm(x))


class PDENet(nn.Module):
    def __init__(self, cmax=12, ctx=4, n_out=4, widths=(48, 96, 192, 384, 768), enc_depths=(2, 2, 2, 2),
                 dec_depths=(2, 2, 2, 2), mid_depth=4, mid_attn=2, cond_in=64, n_datasets=32, cond_dim=256,
                 n_pos=12, kernel=7, heads=8, stride=0, warp=0.0, patch=1, head=64, aug_extra=None,
                 ls_init=1e-2, ls_coarse=0.0, mid_norm="", mid_fp32=False, glob_norm=False, dil=None):
        super().__init__()
        self.aug_extra = aug_extra or {}                 # symmetry operations this network was trained with on top of sym.AUG
        self.stride = stride or n_out                    # frames kept and fed back per call in a rollout
        self.warp = float(warp)                          # > 0: transport head, flow scale in grid cells
        self.cfg = dict(cmax=cmax, ctx=ctx, n_out=n_out, widths=list(widths), enc_depths=list(enc_depths),
                        dec_depths=list(dec_depths), mid_depth=mid_depth, mid_attn=mid_attn, cond_in=cond_in,
                        n_datasets=n_datasets, cond_dim=cond_dim, n_pos=n_pos, kernel=kernel, heads=heads)
        if self.aug_extra:
            self.cfg["aug_extra"] = self.aug_extra
        # E26 options. ls_init: layer-scale start value of every residual branch; ls_coarse > 0 overrides it for the
        # coarsest encoder / decoder stage and the bottleneck. mid_norm = "post": the bottleneck stream is re-normalised
        # after every bottleneck block (bounded stream; the global head then reads normalised features).
        # mid_fp32: the bottleneck runs in float32.
        self.mid_norm, self.mid_fp32 = mid_norm, bool(mid_fp32)
        if ls_init != 1e-2:
            self.cfg["ls_init"] = ls_init
        if ls_coarse:
            self.cfg["ls_coarse"] = ls_coarse
        if mid_norm:
            self.cfg["mid_norm"] = mid_norm
        if mid_fp32:
            self.cfg["mid_fp32"] = True
        if glob_norm:                                    # global head reads LayerNorm-ed pooled features (scale-free)
            self.cfg["glob_norm"] = True
            self.glob_ln = nn.LayerNorm(widths[-1])
        self.glob_norm = bool(glob_norm)
        # E49 option. dil: list of [level, block index, dilation]; that block of the encoder and of the decoder stage
        # uses a dilated depthwise convolution (longer reach at the same cost). Absent = every block undilated.
        dmap = {(int(l), int(j)): int(d) for l, j, d in (dil or [])}
        if dmap:
            self.cfg["dil"] = [[l, j, d] for (l, j), d in sorted(dmap.items())]
        lsc = ls_coarse or ls_init
        self.patch = int(patch)
        if self.patch > 1:                               # trunk works on 2x2 patches; light full-resolution head
            self.cfg.update(patch=self.patch, head=head)
        self.cmax, self.ctx, self.n_out, self.n_pos = cmax, ctx, n_out, n_pos
        nl = len(widths) - 1
        # conditioning
        self.ds_emb = nn.Embedding(n_datasets, cond_dim)
        self.cond_mlp = nn.Sequential(nn.Linear(cond_in, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.cond_out = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        # trunk
        cin = ctx * cmax + (ctx - 1) * cmax + n_pos      # frames, frame differences, positional features
        if self.patch > 1:
            assert self.patch == 2
            self.stem = nn.Conv2d(cin, widths[0], 4, stride=2)           # on the input padded by 1 -> (X/2, Y/2)
            self.skip_in = nn.Conv2d(cin, head, 3)                      # full-resolution path around the trunk
            self.up_out = nn.ConvTranspose2d(widths[0], head, 2, stride=2)
        else:
            self.stem = nn.Conv2d(cin, widths[0], 3)
        self.enc = nn.ModuleList([nn.ModuleList([Block(widths[i], cond_dim, kernel, ls_init=lsc if i == nl - 1 else ls_init,
                                                       dil=dmap.get((i, j), 1))
                                                 for j in range(enc_depths[i])]) for i in range(nl)])
        self.down = nn.ModuleList([Down(widths[i], widths[i + 1]) for i in range(nl)])
        mid = []
        for j in range(mid_depth):
            mid.append(Block(widths[-1], cond_dim, kernel, ls_init=lsc))
            if j < mid_attn:
                mid.append(AttnBlock(widths[-1], cond_dim, heads, ls_init=lsc))
        self.mid = nn.ModuleList(mid)
        if mid_norm == "post":
            self.mid_post = nn.ModuleList([LayerNorm2d(widths[-1]) for _ in mid])
        elif mid_norm:
            raise ValueError(mid_norm)
        self.up = nn.ModuleList([Up(widths[i + 1], widths[i]) for i in range(nl)])
        self.fuse = nn.ModuleList([nn.Conv2d(2 * widths[i], widths[i], 1) for i in range(nl)])
        self.dec = nn.ModuleList([nn.ModuleList([Block(widths[i], cond_dim, kernel, ls_init=lsc if i == nl - 1 else ls_init,
                                                       dil=dmap.get((i, j), 1))
                                                 for j in range(dec_depths[i])]) for i in range(nl)])
        self.out_norm = LayerNorm2d(widths[0])
        self.out = nn.Conv2d(head if self.patch > 1 else widths[0], n_out * cmax, 3)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        if self.warp > 0:
            # transport head: one displacement field per (output frame, channel); the prediction starts from the last
            # frame moved along it instead of from the last frame itself. Zero init = no displacement.
            self.flow = nn.Conv2d(widths[0], n_out * cmax * 2, 3)
            nn.init.zeros_(self.flow.weight); nn.init.zeros_(self.flow.bias)
        # global heads: per (frame, channel) offset and log-gain from pooled coarse features
        self.glob = nn.Sequential(nn.Linear(widths[-1] + cond_dim, 512), nn.SiLU(), nn.Linear(512, 2 * n_out * cmax))
        nn.init.zeros_(self.glob[-1].weight); nn.init.zeros_(self.glob[-1].bias)

    def _mid(self, h, z, per):
        if self.mid_norm == "post":
            for b, n in zip(self.mid, self.mid_post):
                h = n(b(h, z, per))
        else:
            for b in self.mid:
                h = b(h, z, per)
        return h

    def forward(self, x, ds, cond, pos, per, nch=0, aux=False):
        """x: (B, ctx, cmax, X, Y) instance-normalized frames; ds: (B,) long; cond: (B, cond_in);
        pos: (1 or B, n_pos, X, Y); per: (periodic_x, periodic_y).
        Returns (B, n_out, cmax, X, Y): normalized predictions of the next n_out frames."""
        B, T, C, X, Y = x.shape
        last = x[:, -1]
        diffs = (x[:, 1:] - x[:, :-1]).reshape(B, (T - 1) * C, X, Y)
        h = torch.cat([x.reshape(B, T * C, X, Y), diffs, pos.expand(B, -1, -1, -1).to(x.dtype)], dim=1)
        h = h.contiguous(memory_format=torch.channels_last)
        z = self.cond_out(self.cond_mlp(cond) + self.ds_emb(ds))
        h0 = pad_bc(h, 1, per)
        h = self.stem(h0)
        skips = []
        for blocks, down in zip(self.enc, self.down):
            for b in blocks:
                h = b(h, z, per)
            skips.append(h)
            h = down(h)
        if self.mid_fp32:
            with torch.autocast("cuda", enabled=False):
                h = self._mid(h.float(), z.float(), per)
        else:
            h = self._mid(h, z, per)
        hm = h.float().mean(dim=(2, 3))
        if self.glob_norm:
            hm = self.glob_ln(hm)
        g = self.glob(torch.cat([hm, z.float()], dim=-1)).reshape(B, 2, self.n_out, C)
        for i in reversed(range(len(self.up))):
            h = self.up[i](h)
            h = self.fuse[i](torch.cat([h, skips[i]], dim=1))
            for b in self.dec[i]:
                h = b(h, z, per)
        h = self.out_norm(h)
        if self.patch > 1:
            h = F.gelu(self.up_out(h) + self.skip_in(h0))
        hp = pad_bc(h, 1, per)
        o = self.out(hp).float().reshape(B, self.n_out, C, X, Y)
        off, lg = g[:, 0], g[:, 1].clamp(-4, 4)
        base = last.float()[:, None]
        fl = None
        if self.warp > 0:
            n = nch or C
            with torch.autocast("cuda", enabled=False):          # displacements need more than bf16 precision
                fl = self.flow(hp.float()).reshape(B, self.n_out, C, 2, X, Y)[:, :, :n] * self.warp
                moved = warp_bilinear(last.float()[:, :n], fl, per)
            base = moved if n == C else torch.cat([moved, base.expand(-1, self.n_out, -1, -1, -1)[:, :, n:]], dim=2)
        y = base + off[..., None, None] + torch.exp(lg)[..., None, None] * o
        return (y, fl) if aux else y


def pos_features(X, Y, per, n_pos=12, device="cpu"):
    """Positional features (1, n_pos, X, Y): sin/cos of harmonics 1, 2, 4 along each axis. On a non-periodic axis the
    harmonics are taken over the half period so that they are not periodic across the boundary."""
    feats = []
    for n, p, ax in ((X, per[0], 0), (Y, per[1], 1)):
        t = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
        for k in (1, 2, 4)[: n_pos // 4]:
            w = 2 * math.pi * k * t if p else math.pi * k * t
            for f in (torch.sin(w), torch.cos(w)):
                feats.append(f[:, None].expand(X, Y) if ax == 0 else f[None, :].expand(X, Y))
    return torch.stack(feats, 0)[None]
