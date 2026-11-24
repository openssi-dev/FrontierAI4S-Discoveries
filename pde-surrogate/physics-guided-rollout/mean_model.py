"""Shared context-statistic forecast; all parameters learned from random initialization."""
import torch
from torch import nn
import torch.nn.functional as F
from model import MAXC, METADIM, DATASETS


class MeanForecast(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.covariates = nn.Linear(4*MAXC*MAXC,width,bias=False)
        nn.init.zeros_(self.covariates.weight)
        self.ds = nn.Embedding(len(DATASETS) + 1, 24)
        self.net = nn.Sequential(
            nn.Linear(METADIM + 24 + MAXC * (11 + 4*2*16) + 6, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, MAXC*33),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, means, variances, md, ids, horizon, mask=None, profiles=None, covariances=None):
        # One independently specified horizon per row. All supplied statistics
        # describe only the four context frames; no inference-time fitting.
        b, t, c = means.shape
        assert t == 4 and c <= MAXC
        last = means[:, -1]
        scale = (variances.mean(1) + means.var(1, unbiased=False)).sqrt().clamp_min(1e-3)
        relative = (means - last[:, None]) / scale[:, None]
        relative = relative.clamp(-100, 100)
        logvar = torch.log1p(variances.clamp_min(0) / scale[:, None].square())
        if mask is None:
            mask = torch.ones_like(last)
        assert profiles is not None
        last_profiles=profiles[:,-1]
        profiles=(profiles-means[:,:,:,None,None])/scale[:,None,:,None,None]
        profiles=F.pad(profiles.clamp(-100,100),(0,0,0,0,0,MAXC-c)).flatten(1)
        features = torch.cat([
            F.pad(relative, (0, MAXC-c)).flatten(1),
            F.pad(logvar, (0, MAXC-c)).flatten(1),
            F.pad(torch.asinh(last), (0, MAXC-c)),
            F.pad(torch.log(scale)*mask/5, (0, MAXC-c)),
            F.pad(mask, (0, MAXC-c)),
            profiles,
        ], 1)
        h = horizon.float().reshape(-1, 1) / 30
        time = torch.cat([h, h.square(), torch.log1p(h*30)/4,
                          torch.sin(h), torch.cos(h), torch.exp(-h)], 1)
        hidden=self.net[0](torch.cat([features,md,self.ds(ids),time],1))
        if covariances is not None:
            covariance=covariances/scale[:,None,:,None]/scale[:,None,None,:]
            covariance=F.pad(covariance.clamp(-100,100),(0,MAXC-c,0,MAXC-c)).flatten(1)
            hidden=hidden+self.covariates(covariance)
        delta=self.net[1:](hidden).reshape(b,MAXC,33)[:,:c]
        future_mean=last+scale*delta[:,:,0]*h
        future_profiles=last_profiles+scale[:,:,None,None]*delta[:,:,1:].reshape(b,c,2,16)*h[:,:,None,None]
        future_profiles=future_profiles-future_profiles.mean(-1,keepdim=True)+future_mean[:,:,None,None]
        return future_mean,future_profiles


@torch.no_grad()
def forecast_statistics(model, context, md, ids, steps):
    mean = context.double().mean((-2, -1)).float()
    variance = context.double().var((-2, -1), unbiased=False).float()
    profx=F.adaptive_avg_pool2d(context.double(),(16,1)).squeeze(-1)
    profy=F.adaptive_avg_pool2d(context.double(),(1,16)).squeeze(-2)
    profiles=torch.stack([profx,profy],-2).float()
    flattened=context.double().flatten(-2)
    centered=flattened-flattened.mean(-1,keepdim=True)
    covariance=(centered@centered.transpose(-2,-1)/centered.shape[-1]).float()
    horizons = torch.arange(1, steps+1, device=context.device)
    return model(mean[None].expand(steps, -1, -1),
                 variance[None].expand(steps, -1, -1),
                 md.expand(steps, -1), ids.expand(steps), horizons,
                 profiles=profiles[None].expand(steps,-1,-1,-1,-1),
                 covariances=covariance[None].expand(steps,-1,-1,-1))


@torch.no_grad()
def forecast_means(model,context,md,ids,steps):
    return forecast_statistics(model,context,md,ids,steps)[0]

def interpolate_profile(profile,size,periodic):
    position=(torch.arange(size,device=profile.device,dtype=profile.dtype)+.5)*16/size-.5
    left=position.floor().long();weight=position-left
    if periodic:
        i=left.remainder(16);j=(left+1).remainder(16)
    else:
        i=left.clamp(0,15);j=(left+1).clamp(0,15)
    output=profile[...,i]*(1-weight)+profile[...,j]*weight
    return output-output.mean(-1,keepdim=True)

@torch.no_grad()
def correct_statistics(prediction,means,profiles,mean_weight,profile_weight,bc):
    raw=prediction.double();center=raw.mean((-2,-1))
    means=torch.where(torch.isfinite(means),means.double(),center)
    output=raw+mean_weight*(means-center)[:,:,None,None]
    if profile_weight:
        current_x=F.adaptive_avg_pool2d(raw,(16,1)).squeeze(-1)
        current_y=F.adaptive_avg_pool2d(raw,(1,16)).squeeze(-2)
        current=torch.stack([current_x,current_y],-2)
        forecast=torch.where(torch.isfinite(profiles),profiles.double(),current)
        difference=(forecast-forecast.mean(-1,keepdim=True))-(current-current.mean(-1,keepdim=True))
        dx=interpolate_profile(difference[:,:,0],raw.shape[-2],bc[0])
        dy=interpolate_profile(difference[:,:,1],raw.shape[-1],bc[1])
        output=output+profile_weight*(dx[:,:,:,None]+dy[:,:,None,:])
    return output.float()
