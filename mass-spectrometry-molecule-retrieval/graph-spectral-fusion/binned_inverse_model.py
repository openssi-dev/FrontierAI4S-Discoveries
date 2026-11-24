"""Owned formula-free inverse encoder on absolute/precursor-loss spectrum grids."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def configure_numerics():
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def normalized_fp(x,morgan_weight=.7):
    return torch.cat([F.normalize(x[...,:4096],dim=-1)*math.sqrt(morgan_weight),F.normalize(x[...,4096:],dim=-1)*math.sqrt(1-morgan_weight)],dim=-1)

def augment(peaks,meta):
    peaks=peaks.clone();meta=meta.clone();energy=torch.rand(len(meta),device=meta.device)<.25;instrument=torch.rand(len(meta),device=meta.device)<.05;meta[energy,3]=0;meta[energy,4]=1;meta[instrument,2]=2
    common=torch.randn((len(meta),1),device=meta.device)*5e-6;independent=torch.randn_like(peaks[:,:,0])*1e-6;peaks[:,:,0]*=1+common+independent;meta[:,0]*=1+common[:,0];peaks[:,0,0]=meta[:,0];keep=torch.rand_like(peaks[:,:,1])>.1;keep[:,0]=True;peaks[:,:,1]*=keep*torch.exp(torch.randn_like(peaks[:,:,1])*.1);peaks[:,0,1]=2
    return peaks,meta,torch.stack([energy,instrument],-1)

def binned_spectrum(peaks,meta,bins=4096,width=.5):
    mass=peaks[:,:,0].float();intensity=peaks[:,:,1].float();loss=meta[:,None,0].float()-mass;valid=(mass>0)&(intensity>0)&(mass<meta[:,None,0]-.5);valid[:,0]=False;amplitude=intensity.clamp_min(0).sqrt();channels=[]
    for coordinate in [mass,loss]:
        eligible=valid&(coordinate>=0)&(coordinate<bins*width);index=torch.floor(coordinate/width).long().clamp(0,bins-1);values=torch.zeros((len(peaks),bins),device=peaks.device,dtype=torch.float32);weighted=amplitude*eligible
        for column in range(peaks.shape[1]):values.scatter_add_(1,index[:,column:column+1],weighted[:,column:column+1])
        channels.append(F.normalize(values,dim=-1))
    return torch.stack(channels,1)

class Downsample(nn.Module):
    def __init__(self,channels_in,channels_out,dropout):
        super().__init__();self.main=nn.Sequential(nn.Conv1d(channels_in,channels_out,5,stride=2,padding=2),nn.GroupNorm(8,channels_out),nn.GELU(),nn.Dropout(dropout),nn.Conv1d(channels_out,channels_out,5,padding=2),nn.GroupNorm(8,channels_out));self.skip=nn.Conv1d(channels_in,channels_out,1,stride=2)
    def forward(self,x):return F.gelu(self.main(x)+self.skip(x))

class BinnedInverse(nn.Module):
    def __init__(self,spectrum_bins=4096,bin_width=.5,channels=(32,64,128,192,256),pooled_bins=64,hidden=768,dropout=.1,fingerprint_size=6144,condition_features=8):
        super().__init__();channels=list(channels);self.config=dict(spectrum_bins=spectrum_bins,bin_width=bin_width,channels=channels,pooled_bins=pooled_bins,hidden=hidden,dropout=dropout,fingerprint_size=fingerprint_size,condition_features=condition_features);self.bins=spectrum_bins;self.bin_width=bin_width;self.stem=nn.Sequential(nn.Conv1d(2,channels[0],9,stride=2,padding=4),nn.GroupNorm(8,channels[0]),nn.GELU());self.blocks=nn.Sequential(*[Downsample(a,b,dropout) for a,b in zip(channels,channels[1:])]);self.pool=nn.AdaptiveAvgPool1d(pooled_bins);self.spectrum=nn.Linear(channels[-1]*pooled_bins,hidden);self.condition=nn.Linear(condition_features,hidden);self.out=nn.Sequential(nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,fingerprint_size))
    def forward(self,peaks,meta):
        grids=binned_spectrum(peaks,meta,self.bins,self.bin_width);conditions=torch.cat([torch.stack([meta[:,0]/1000,meta[:,3]/100,meta[:,4]],-1),F.one_hot(meta[:,1].long(),2).float(),F.one_hot(meta[:,2].long(),3).float()],-1);x=self.pool(self.blocks(self.stem(grids))).flatten(1);return self.out(self.spectrum(x)+self.condition(conditions))

def training_loss(logits,target,groups):
    logits=logits.float();target=target.float();prob=logits.sigmoid();weight=target+(1-target)*prob.detach().pow(4);values=F.binary_cross_entropy_with_logits(logits,target,weight=weight,reduction='none');bce=.5*(values[:,:4096].mean()+values[:,4096:].mean());pred=normalized_fp(prob);targ=normalized_fp(target);cosine=1-(pred*targ).sum(-1).mean();scores=pred@targ.T/.08;positive=groups[:,None]==groups[None,:];contrast=(torch.logsumexp(scores,1)-torch.logsumexp(scores.masked_fill(~positive,float('-inf')),1)).mean();return bce+cosine+.1*contrast,dict(bce=bce.detach(),cosine=cosine.detach(),contrastive=contrast.detach())
