"""Shared metadata-conditioned convolutional operator, trained from scratch."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DATASETS=['ape2d/burgers','ape2d/decay_turb','ape2d/diff','ape2d/fisher','ape2d/gs_alpha','ape2d/gs_beta','ape2d/gs_delta','ape2d/gs_epsilon','ape2d/gs_gamma','ape2d/gs_iota','ape2d/gs_kappa','ape2d/gs_theta','ape2d/kdv','ape2d/kolm_flow','ape2d/ks','ape2d/sh','pdearena/navier_stokes_2d','well/active_matter','well/turbulent_radiative_layer_2D']
CONSTANTS=['Viscosity','Viscosity X','Viscosity Y','Diffusivity','Reactivity','Feed Rate','Kill Rate','Critical Number','Domain Extent','tcool','L','zeta','alpha','buoyancy_y']
MAXC=11

def metadata(meta,dataset):
 vals=[math.log(max(float(meta.get('dt',1)),1e-12))/5]
 vals += [math.log(max(float(v),1e-12))/5 for v in meta.get('domain_extent',[1,1])]
 bc=meta.get('boundary_conditions',['periodic']*4)
 vals += [float(b=='periodic') for b in bc]+[float(b=='wall') for b in bc]
 const=meta.get('constants',{})
 for k in CONSTANTS:
  v=float(const.get(k,0)); vals += [math.copysign(math.log1p(abs(v)*100),v)/8,float(k in const)]
 return np.array(vals,np.float32),DATASETS.index(dataset)+1 if dataset in DATASETS else 0,(bc[0]=='periodic',bc[2]=='periodic')

METADIM=3+8+2*len(CONSTANTS)

def pad(x,n,bc):
 x=F.pad(x,(n,n,0,0),mode='circular' if bc[1] else 'replicate')
 return F.pad(x,(0,0,n,n),mode='circular' if bc[0] else 'replicate')

class Block(nn.Module):
 def __init__(self,c,cond):
  super().__init__(); self.dw=nn.Conv2d(c,c,5,groups=c); self.norm=nn.LayerNorm(c); self.fc1=nn.Linear(c,2*c);self.fc2=nn.Linear(2*c,c)
  self.film=nn.Linear(cond,2*c); nn.init.zeros_(self.film.weight);nn.init.zeros_(self.film.bias)
  self.scale=nn.Parameter(torch.ones(c)*0.1)
 def forward(self,x,e,bc):
  h=self.dw(pad(x,2,bc)).permute(0,2,3,1);h=self.norm(h)
  g,b=self.film(e).chunk(2,-1);h=h*(1+g[:,None,None,:])+b[:,None,None,:]
  h=self.fc2(F.gelu(self.fc1(h)))*self.scale
  return x+h.permute(0,3,1,2)

class GlobalMix(nn.Module):
 def __init__(self,width,cond=192,latent=24,modes_x=32,modes_y=96):
  super().__init__();self.latent=latent;self.mx=modes_x;self.my=modes_y
  self.input=nn.Conv2d(width,latent,1);self.output=nn.Conv2d(latent,width,1)
  self.weight=nn.Parameter(torch.randn(2,latent,modes_x,modes_y,2)*0.5)
  self.condition=nn.Linear(cond,latent*2);nn.init.zeros_(self.condition.weight);nn.init.zeros_(self.condition.bias)
  nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
 def forward(self,x,e,bc):
  h,w=x.shape[-2:];q=self.input(x)
  # Even extensions impose the same zero-normal-gradient convention as replicated padding.
  if not bc[0]:q=torch.cat([q,q.flip(-2)],-2)
  if not bc[1]:q=torch.cat([q,q.flip(-1)],-1)
  xf=torch.fft.rfft2(q.float(),norm='ortho');yf=torch.zeros_like(xf)
  nx=min(self.mx,q.shape[-2]//2);ny=min(self.my,xf.shape[-1])
  weight=torch.view_as_complex(self.weight.contiguous());gate=torch.view_as_complex(self.condition(e).float().reshape(len(e),self.latent,2).contiguous())[:, :, None, None]
  yf[:,:,:nx,:ny]=xf[:,:,:nx,:ny]*weight[0,:,:nx,:ny]*(1+gate)
  yf[:,:,-nx:,:ny]=xf[:,:,-nx:,:ny]*weight[1,:,-nx:,:ny]*(1+gate)
  z=torch.fft.irfft2(yf,s=q.shape[-2:],norm='ortho')[:,:,:h,:w]
  return self.output(F.gelu(z))

class Operator(nn.Module):
 def __init__(self,width=48,depth=2):
  super().__init__(); self.width=width;self.depth=depth;d=192;ws=[width,width*2,width*4,width*6]
  self.ds=nn.Embedding(len(DATASETS)+1,32)
  self.meta=nn.Sequential(nn.Linear(METADIM+32+MAXC*3,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
  self.stem=nn.Conv2d(4*MAXC+2,ws[0],3);self.global_mix=GlobalMix(ws[0],d)
  self.guide_stem=nn.Conv2d(MAXC,ws[0],1,bias=False);nn.init.zeros_(self.guide_stem.weight)
  self.latent_head=nn.Conv2d(ws[0],2,1);nn.init.zeros_(self.latent_head.weight);nn.init.zeros_(self.latent_head.bias)
  self.enc=nn.ModuleList([nn.ModuleList([Block(c,d) for _ in range(depth)]) for c in ws])
  self.down=nn.ModuleList([nn.Conv2d(ws[i],ws[i+1],2,stride=2) for i in range(3)])
  self.up=nn.ModuleList([nn.Conv2d(ws[i+1]+ws[i],ws[i],1) for i in range(3)])
  self.dec=nn.ModuleList([nn.ModuleList([Block(c,d) for _ in range(depth)]) for c in ws[:-1]])
  self.head=nn.Conv2d(ws[0],MAXC,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(20270314)
   self.latent_head8=nn.Conv2d(ws[0],2,1)
   nn.init.zeros_(self.latent_head8.weight);nn.init.zeros_(self.latent_head8.bias)
 def forward(self,x,md,ids,bc=(True,True),guidance=None,return_latent=False):
  # Reversible feature normalization is computed from supplied states, with fixed learned parameters.
  b,t,c,h,w=x.shape
  mean=x[:,-1].mean((-2,-1),keepdim=True)
  std=x.std((1,3,4),unbiased=False).clamp_min(1e-3)[:,:,None,None]
  z=(x-mean[:,None])/std[:,None]
  mask=torch.ones(b,c,device=x.device)
  sm=torch.cat([torch.asinh(mean.flatten(1)),torch.log(std.flatten(1))/5,mask],1)
  if c<MAXC:
   sm=torch.cat([F.pad(torch.asinh(mean.flatten(1)),(0,MAXC-c)),F.pad(torch.log(std.flatten(1))/5,(0,MAXC-c)),F.pad(mask,(0,MAXC-c))],1)
   z=F.pad(z,(0,0,0,0,0,MAXC-c))
  e=self.meta(torch.cat([md,self.ds(ids),sm],1))
  coords=torch.stack(torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij'))
  coords=coords*torch.tensor([not bc[0],not bc[1]],device=x.device)[:,None,None]
  z=torch.cat([z.reshape(b,t*MAXC,h,w),coords[None].expand(b,-1,-1,-1)],1)
  # Pad arbitrary sizes to the network stride.
  ph,pw=max(32,((h+7)//8)*8)-h,max(32,((w+7)//8)*8)-w
  if ph or pw:z=F.pad(z,(0,pw,0,ph),mode='replicate')
  z=self.stem(pad(z,1,bc))
  if guidance is not None:
   gm,gp=guidance
   gm=torch.where(torch.isfinite(gm),gm,mean.flatten(1))
   gp=torch.where(torch.isfinite(gp),gp,gm[:,:,None,None])
   def axis_profile(values,length,periodic):
    bins=values.shape[-1];position=(torch.arange(length,device=x.device,dtype=torch.float32)+.5)*bins/length-.5
    lower=position.floor().long();weight=position-lower
    i=lower.remainder(bins) if periodic else lower.clamp(0,bins-1)
    j=(lower+1).remainder(bins) if periodic else (lower+1).clamp(0,bins-1)
    result=values[...,i]*(1-weight)+values[...,j]*weight
    return result-result.mean(-1,keepdim=True)
   gx=axis_profile(gp[:,:,0],h,bc[0]);gy=axis_profile(gp[:,:,1],w,bc[1])
   field=gm[:,:,None,None]+gx[:,:,:,None]+gy[:,:,None,:]
   hint=((field-mean)/std).clamp(-100,100)
   if c<MAXC:hint=F.pad(hint,(0,0,0,0,0,MAXC-c))
   if ph or pw:hint=F.pad(hint,(0,pw,0,ph),mode='replicate')
   z=z+self.guide_stem(hint)
  z=z+self.global_mix(z,e,bc);skips=[]
  for i,blocks in enumerate(self.enc):
   for block in blocks:z=block(z,e,bc)
   if i<3:skips.append(z);z=self.down[i](z)
  for i in range(2,-1,-1):
   z=F.interpolate(z,size=skips[i].shape[-2:],mode='bilinear',align_corners=False)
   z=self.up[i](torch.cat([z,skips[i]],1))
   for block in self.dec[i]:z=block(z,e,bc)
  delta=self.head(z)[:,:c,:h,:w].float()
  latent=F.adaptive_avg_pool2d(self.latent_head(z)[:,:,:h,:w].float(),(16,16))
  output=x[:,-1]+std*delta
  latent8=F.adaptive_avg_pool2d(self.latent_head8(z)[:,:,:h,:w].float(),(16,16))
  return (output,torch.cat([latent,latent8],1)) if return_latent else output
