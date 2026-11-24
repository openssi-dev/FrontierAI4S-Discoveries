"""Owned direct fingerprint-to-spectrum MLP; candidate-derived mass only."""
import math
import torch
from torch import nn
from torch.nn import functional as F
ION_H=1.007276466621
ION_NA=22.989218

def fingerprint_vector(bits,idf):
    x=bits.float()*idf.float()
    return torch.cat([F.normalize(x[...,:4096],dim=-1)*math.sqrt(.7),F.normalize(x[...,4096:],dim=-1)*math.sqrt(.3)],dim=-1)

def spectrum_target(peaks,meta,bins=4096,width=.5):
    mass=peaks[:,:,0].float();intensity=peaks[:,:,1].float();eligible=(mass>0)&(intensity>0)&(mass<meta[:,None,0]-.5)&(mass<bins*width);eligible[:,0]=False
    index=torch.floor(mass/width).long().clamp(0,bins-1);target=torch.zeros((len(peaks),bins),device=peaks.device,dtype=torch.float32);amplitude=intensity.clamp_min(0).sqrt()*eligible
    for column in range(peaks.shape[1]):target.scatter_add_(1,index[:,column:column+1],amplitude[:,column:column+1])
    valid=target.square().sum(-1)>0
    return F.normalize(target,dim=-1),valid

def augment_meta(meta):
    meta=meta.clone();mask_energy=torch.rand(len(meta),device=meta.device)<.25;mask_instrument=torch.rand(len(meta),device=meta.device)<.05;meta[mask_energy,3]=0;meta[mask_energy,4]=1;meta[mask_instrument,2]=2
    return meta,torch.stack([mask_energy,mask_instrument],-1)

class Residual(nn.Module):
    def __init__(self,width,expansion,dropout):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*expansion),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*expansion,width))
    def forward(self,x):return x+self.net(x)

class DirectForward(nn.Module):
    def __init__(self,fingerprint_size=6144,width=1024,residual_blocks=3,expansion=2,dropout=.1,spectrum_bins=4096,bin_width=.5,condition_features=9):
        super().__init__();self.config=dict(fingerprint_size=fingerprint_size,width=width,residual_blocks=residual_blocks,expansion=expansion,dropout=dropout,spectrum_bins=spectrum_bins,bin_width=bin_width,condition_features=condition_features);self.bins=spectrum_bins;self.bin_width=bin_width
        self.fingerprint=nn.Linear(fingerprint_size,width);self.condition=nn.Linear(condition_features,width);self.input_norm=nn.LayerNorm(width);self.blocks=nn.ModuleList([Residual(width,expansion,dropout) for _ in range(residual_blocks)]);self.output_norm=nn.LayerNorm(width);self.forward_head=nn.Linear(width,spectrum_bins);self.reverse_head=nn.Linear(width,spectrum_bins);self.gate=nn.Linear(width,1);nn.init.constant_(self.forward_head.bias,-4.);nn.init.constant_(self.reverse_head.bias,-4.);nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias);self.register_buffer('axis',torch.arange(spectrum_bins),persistent=False)
    def forward(self,fingerprint,neutral_mass,meta):
        precursor=neutral_mass.float()+torch.where(meta[:,1]>0,ION_NA,ION_H);adduct=F.one_hot(meta[:,1].long(),2).float();instrument=F.one_hot(meta[:,2].long(),3).float();condition=torch.cat([torch.stack([meta[:,0]/1000,precursor/1000,meta[:,3]/100,meta[:,4]],-1),adduct,instrument],-1);x=F.gelu(self.input_norm(self.fingerprint(fingerprint)+self.condition(condition)))
        for block in self.blocks:x=block(x)
        x=self.output_norm(x);f=F.softplus(self.forward_head(x).float());r=F.softplus(self.reverse_head(x).float());gate=self.gate(x).float().sigmoid();last=torch.floor(precursor/self.bin_width).long();reverse_index=last[:,None]-self.axis[None,:];valid=(reverse_index>=0)&(reverse_index<self.bins);reverse=r.gather(1,reverse_index.clamp(0,self.bins-1))*valid;forward=f*(self.axis[None,:]<=last[:,None]);prediction=gate*forward+(1-gate)*reverse
        return F.normalize(prediction,dim=-1)

def retrieval_loss(positive,negative,target,valid_target,valid_negative):
    pos=(positive.float()*target).sum(-1);neg=(negative.float()*target).sum(-1);cosine=((1-pos)*valid_target).sum()/valid_target.sum().clamp_min(1);mask=valid_target&valid_negative;ranking=(F.softplus((neg-pos)/.05)*mask).sum()/mask.sum().clamp_min(1);loss=cosine+.1*ranking
    return loss,dict(cosine=cosine.detach(),ranking=ranking.detach(),positive_similarity=(pos*valid_target).sum().detach()/valid_target.sum().clamp_min(1),negative_similarity=(neg*mask).sum().detach()/mask.sum().clamp_min(1),valid_target_fraction=valid_target.float().mean(),valid_negative_fraction=mask.float().mean())
