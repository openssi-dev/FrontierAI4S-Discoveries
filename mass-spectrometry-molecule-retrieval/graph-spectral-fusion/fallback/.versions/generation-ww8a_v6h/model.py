"""Formula-free mass/neutral-loss peak transformer predicting molecular fingerprints."""
import math
import torch
from torch import nn
from torch.nn import functional as F
FP_SIZE=6144

class AttentionBlock(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__(); self.heads=heads; self.dropout=dropout
        self.norm1=nn.LayerNorm(width); self.qkv=nn.Linear(width,width*3); self.proj=nn.Linear(width,width)
        self.norm2=nn.LayerNorm(width); self.ff=nn.Sequential(nn.Linear(width,width*4),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*4,width))
    def forward(self,x,valid):
        b,t,d=x.shape; q,k,v=self.qkv(self.norm1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        out=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:],dropout_p=self.dropout if self.training else 0.)
        x=x+F.dropout(self.proj(out.transpose(1,2).reshape(b,t,d)),p=self.dropout,training=self.training)
        return x+F.dropout(self.ff(self.norm2(x)),p=self.dropout,training=self.training)

class PeakFingerprint(nn.Module):
    def __init__(self,width=384,layers=4,heads=8,dropout=0.1,frequencies=64,max_peaks=64,**kwargs):
        super().__init__(); self.config=dict(width=width,layers=layers,heads=heads,dropout=dropout,frequencies=frequencies,max_peaks=max_peaks)
        self.register_buffer('freq',torch.logspace(-2.5,2.5,frequencies)*2*math.pi)
        self.mass_bins=nn.Embedding(2049,width); self.loss_bins=nn.Embedding(2049,width)
        self.numeric=nn.Sequential(nn.Linear(frequencies*4+12,width),nn.GELU(),nn.Linear(width,width))
        self.adduct=nn.Embedding(2,width); self.instrument=nn.Embedding(3,width)
        self.conditions=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width))
        self.cls=nn.Parameter(torch.randn(width)*.02); self.input_norm=nn.LayerNorm(width)
        self.layers=nn.ModuleList([AttentionBlock(width,heads,dropout) for _ in range(layers)])
        self.out_norm=nn.LayerNorm(width*2)
        self.decoder=nn.Sequential(nn.Linear(width*2,1024),nn.GELU(),nn.Dropout(dropout),nn.Linear(1024,FP_SIZE))
    def forward(self,peaks,meta):
        # Trigonometric features must remain float32 even under AMP.
        mass=peaks[:,:,0].float(); inten=peaks[:,:,1].float(); prec=meta[:,0,None].float()
        loss=prec-mass; valid=inten>0
        if self.training:
            valid=valid & (torch.rand_like(inten)>.10); valid[:,0]=True
            inten=inten*torch.exp(torch.randn_like(inten)*.1); inten[:,0]=2.
        with torch.autocast(device_type=peaks.device.type,enabled=False):
            phase=mass[:,:,None]*self.freq; lphase=loss[:,:,None]*self.freq
            scalar=torch.stack([mass/1000,loss/1000,mass/(prec+1e-6),loss/(prec+1e-6),
                torch.sqrt(inten.clamp(min=0)),inten,torch.log1p(inten*100)/5,
                mass/1.00048-torch.round(mass/1.00048),loss/1.00048-torch.round(loss/1.00048),
                mass-torch.round(mass),loss-torch.round(loss),(inten>1.5).float()],dim=-1)
            numeric=torch.cat([phase.sin(),phase.cos(),lphase.sin(),lphase.cos(),scalar],dim=-1)
        x=self.numeric(numeric)+self.mass_bins(mass.long().clamp(0,2048))+self.loss_bins(loss.long().clamp(0,2048))
        energy=meta[:,3].float()/100; missing=meta[:,4].float()
        c=torch.stack([meta[:,0]/1000,energy,energy.square().clamp(max=100),energy.sin(),energy.cos(),missing],dim=-1)
        cond=self.adduct(meta[:,1].long())+self.instrument(meta[:,2].long())+self.conditions(c)
        x=x+cond[:,None,:]; x[:,0]=x[:,0]+self.cls
        x=self.input_norm(x)
        for layer in self.layers: x=layer(x,valid)
        weight=torch.sqrt(inten.clamp(min=0))*valid; weight[:,0]=0
        avg=(x*weight[:,:,None]).sum(1)/weight.sum(1,keepdim=True).clamp(min=1)
        return self.decoder(self.out_norm(torch.cat([x[:,0],avg],dim=-1)))

def normalized_fp(x,morgan_weight=0.7):
    return torch.cat([F.normalize(x[...,:4096],dim=-1)*math.sqrt(morgan_weight),F.normalize(x[...,4096:],dim=-1)*math.sqrt(1-morgan_weight)],dim=-1)

def training_loss(logits,target,groups):
    logits=logits.float(); target=target.float(); prob=logits.sigmoid()
    bce=.5*(F.binary_cross_entropy_with_logits(logits[:,:4096],target[:,:4096])+F.binary_cross_entropy_with_logits(logits[:,4096:],target[:,4096:]))
    pred=normalized_fp(prob); targ=normalized_fp(target)
    cos=1-(pred*targ).sum(-1).mean()
    scores=pred@targ.T/.08
    positive=groups[:,None]==groups[None,:]
    contrast=(torch.logsumexp(scores,dim=1)-torch.logsumexp(scores.masked_fill(~positive,float('-inf')),dim=1)).mean()
    return bce+cos+.1*contrast,{'bce':bce.detach(),'cosine':cos.detach(),'contrastive':contrast.detach()}
