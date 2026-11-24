"""A universal coarse spatial interaction forecast, learned from scratch."""
import torch
from torch import nn
import torch.nn.functional as F
from model import MAXC, METADIM, DATASETS

GRID = (4, 16)


def interaction(x):
    return x - x.mean(-1, keepdim=True) - x.mean(-2, keepdim=True) + x.mean((-2, -1), keepdim=True)


class CoarseForecast(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.ds = nn.Embedding(len(DATASETS) + 1, 24)
        self.net = nn.Sequential(
            nn.Linear(METADIM + 24 + MAXC * (11 + 4 * GRID[0] * GRID[1]) + 6, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, MAXC * GRID[0] * GRID[1]),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, means, variances, md, ids, horizon, mask=None, grids=None):
        b, t, c = means.shape
        assert t == 4 and c <= MAXC and grids is not None
        last = means[:, -1]
        scale = (variances.mean(1) + means.var(1, unbiased=False)).sqrt().clamp_min(1e-3)
        relative = ((means - last[:, None]) / scale[:, None]).clamp(-100, 100)
        logvar = torch.log1p(variances.clamp_min(0) / scale[:, None].square())
        if mask is None:
            mask = torch.ones_like(last)
        centered = (grids - means[:, :, :, None, None]) / scale[:, None, :, None, None]
        features = torch.cat([
            F.pad(relative, (0, MAXC-c)).flatten(1),
            F.pad(logvar, (0, MAXC-c)).flatten(1),
            F.pad(torch.asinh(last), (0, MAXC-c)),
            F.pad(torch.log(scale) * mask / 5, (0, MAXC-c)),
            F.pad(mask, (0, MAXC-c)),
            F.pad(centered.clamp(-100, 100), (0, 0, 0, 0, 0, MAXC-c)).flatten(1),
        ], 1)
        h = horizon.float().reshape(-1, 1) / 30
        time = torch.cat([h, h.square(), torch.log1p(h*30)/4,
                          torch.sin(h), torch.cos(h), torch.exp(-h)], 1)
        delta = self.net(torch.cat([features, md, self.ds(ids), time], 1)).reshape(b, MAXC, *GRID)[:, :c]
        future = grids[:, -1] + scale[:, :, None, None] * delta * h[:, :, None, None]
        return interaction(future)


@torch.no_grad()
def forecast_coarse(model, context, md, ids, steps):
    x = context.double()
    mean = x.mean((-2, -1)).float()
    variance = x.var((-2, -1), unbiased=False).float()
    grid = F.adaptive_avg_pool2d(x, GRID).float()
    horizons = torch.arange(1, steps+1, device=context.device)
    return model(mean[None].expand(steps, -1, -1),
                 variance[None].expand(steps, -1, -1),
                 md.expand(steps, -1), ids.expand(steps), horizons,
                 grids=grid[None].expand(steps, -1, -1, -1, -1))


def resize_axis(x, size, axis, periodic):
    old = x.shape[axis]
    position = (torch.arange(size, device=x.device, dtype=x.dtype) + .5) * old / size - .5
    left = position.floor().long()
    weight = position - left
    a, b = (left.remainder(old), (left+1).remainder(old)) if periodic else (left.clamp(0, old-1), (left+1).clamp(0, old-1))
    shape = [1] * x.ndim
    shape[axis] = size
    return x.index_select(axis, a) * (1-weight.reshape(shape)) + x.index_select(axis, b) * weight.reshape(shape)


@torch.no_grad()
def correct_coarse(prediction, forecast, weight, bc):
    raw = prediction.double()
    current = interaction(F.adaptive_avg_pool2d(raw, GRID))
    future = torch.where(torch.isfinite(forecast), forecast.double(), current)
    difference = interaction(future - current)
    difference = resize_axis(difference, raw.shape[-2], -2, bc[0])
    difference = resize_axis(difference, raw.shape[-1], -1, bc[1])
    # Preserve all existing global means and axis profiles exactly in real arithmetic.
    return (raw + weight * interaction(difference)).float()
