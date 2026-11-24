"""Metadata-parameterized Fourier update written independently in this session.

The fixed differential operators supply a physics branch of the shared neural
surrogate. No trajectories or solver parameter fitting are accessed at inference.
"""
import math
import torch
from numerics import resample

SUPPORTED={'Diffusion','Fisher-KPP','Gray Scott','Swift-Hohenberg','Kuramoto-Sivashinsky','Korteweg-de-Vries','Burgers','Navier-Stokes: Decaying Turbulence','Navier-Stokes: Kolmogorov Flow'}

def eligible(meta,c):
 name=str(meta.get('pde',''))
 nc=2 if name in {'Burgers','Korteweg-de-Vries','Gray Scott'} else 1
 needed={'Diffusion':['Viscosity X','Viscosity Y'],'Fisher-KPP':['Diffusivity','Reactivity'],'Gray Scott':['Feed Rate','Kill Rate'],'Swift-Hohenberg':['Reactivity','Critical Number'],'Kuramoto-Sivashinsky':[],'Korteweg-de-Vries':['Viscosity'],'Burgers':['Viscosity'],'Navier-Stokes: Decaying Turbulence':['Viscosity'],'Navier-Stokes: Kolmogorov Flow':['Viscosity']}
 return name in SUPPORTED and all(k in meta.get('constants',{}) for k in needed.get(name,[])) and c==nc and all(str(b)=='periodic' for b in meta.get('boundary_conditions',[]))

def phi(z,n):
 near=z.abs()<0.5;safe=torch.where(near,torch.ones_like(z),z)
 v=torch.expm1(safe)
 for j in range(1,n):v=v-safe**j/math.factorial(j)
 v=v/safe**n;zs=torch.where(near,z,torch.zeros_like(z));series=torch.zeros_like(z)
 for j in range(16):series=series+zs**j/math.factorial(n+j)
 return torch.where(near,series,v)

class SpectralUpdate:
 def __init__(self,meta,shape,device,cuda_graph=True,gs_scale=1,gs_dt=2.,gs_order=4,gs_double=False,advection_scale=1,advection_double=False):
  advective=meta['pde'] in {'Burgers','Navier-Stokes: Kolmogorov Flow'}
  scale=gs_scale if meta['pde']=='Gray Scott' else advection_scale if advective else 1
  self.order=4;self.original_shape=shape;self.fine=scale>1;self.initialized=False
  self.double=gs_double if meta['pde']=='Gray Scott' else advection_double if advective else False
  self.real_dtype=torch.float64 if self.double else torch.float32
  self.complex_dtype=torch.complex128 if self.double else torch.complex64
  if self.fine:shape=tuple(int(scale*s) for s in shape)
  self.name=name=str(meta['pde']);self.shape=shape;self.p=p=meta['constants'];nx,ny=shape;lx,ly=meta['domain_extent'];dt=float(meta['dt'])
  kx=2*math.pi*torch.fft.fftfreq(nx,d=lx/nx,device=device,dtype=torch.float64)[:,None];ky=2*math.pi*torch.fft.rfftfreq(ny,d=ly/ny,device=device,dtype=torch.float64)[None,:]
  self.kx=kx.to(self.real_dtype);self.ky=ky.to(self.real_dtype);k2=kx*kx+ky*ky;self.k2=k2.to(self.real_dtype)
  self.mask=(torch.fft.fftfreq(nx,device=device).abs()[:,None]<1/3)&(torch.fft.rfftfreq(ny,device=device)[None,:].abs()<1/3)
  fx=torch.fft.fftfreq(nx,device=device,dtype=torch.float64)[:,None];fy=torch.fft.rfftfreq(ny,device=device,dtype=torch.float64)[None,:]
  self.observation=(torch.sinc(fx)/torch.sinc(fx/8)*torch.sinc(fy)/torch.sinc(fy/8)).to(self.real_dtype)
  if self.fine:
   ox,oy=self.original_shape;fx=torch.fft.fftfreq(ox,device=device,dtype=torch.float64)[:,None];fy=torch.fft.rfftfreq(oy,device=device,dtype=torch.float64)[None,:];self.observation=(torch.sinc(fx)/torch.sinc(fx/8)*torch.sinc(fy)/torch.sinc(fy/8)).to(self.real_dtype)
  if name=='Diffusion':L=-p['Viscosity X']*kx*kx-p['Viscosity Y']*ky*ky;dm=dt
  elif name=='Fisher-KPP':L=-p['Diffusivity']*k2+p['Reactivity'];dm=dt;self.order=2
  elif name=='Gray Scott':L=torch.stack([-2e-5*k2-p['Feed Rate'],-1e-5*k2-p['Feed Rate']-p['Kill Rate']]);dm=gs_dt;self.order=gs_order
  elif name=='Swift-Hohenberg':L=p['Reactivity']-(p['Critical Number']-k2)**2;dm=.1;self.order=2
  elif name=='Kuramoto-Sivashinsky':L=k2-kx**4-ky**4;dm=.1;self.order=2
  elif name=='Korteweg-de-Vries':L=-p['Viscosity']*k2+1j*(kx**3+ky**3);dm=.01;self.order=2
  elif name=='Burgers':L=-p['Viscosity']*k2;dm=.0005
  elif 'Navier-Stokes' in name:L=-p['Viscosity']*k2-(0.2 if 'Kolmogorov' in name else 0);dm=dt/128
  else:raise ValueError(name)
  self.force=0
  if 'Kolmogorov' in name:
   yy=torch.arange(ny,device=device,dtype=self.real_dtype)*ly/ny+7/16*ly/self.original_shape[1] if self.fine else (torch.arange(ny,device=device)+7/16)*ly/ny
   self.force=torch.fft.rfft2((-4*torch.cos(4*yy)).expand(nx,ny))
  self.substeps=max(1,math.ceil(dt/dm));h=dt/self.substeps;z=L*h
  cast=lambda v:v.to(self.complex_dtype if v.is_complex() else self.real_dtype)
  self.e=cast(torch.exp(z));self.e2=cast(torch.exp(z/2));self.q=cast(h/2*phi(z/2,1));ph1,ph2,ph3=phi(z,1),phi(z,2),phi(z,3)
  self.etd1=cast(h*ph1);self.etd2=cast(h*ph2)
  self.f1=cast(h*(ph1-3*ph2+4*ph3));self.f2=cast(h*(ph2-2*ph3));self.f3=cast(h*(-ph2+4*ph3))
  self.graph=None
  if cuda_graph and torch.device(device).type=='cuda' and name!='Diffusion':
   nc=2 if name in {'Burgers','Korteweg-de-Vries','Gray Scott'} else 1
   self.buffer=torch.zeros((nc,nx,ny//2+1),device=device,dtype=self.complex_dtype)
   try:
    def body():self.buffer.copy_(self.substep(self.buffer))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
     for _ in range(3):body()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):body()
    self.graph=graph
   except RuntimeError:
    self.graph=None
 def fft(self,x):return torch.fft.rfft2(x)
 def ifft(self,v):return torch.fft.irfft2(v,s=self.shape)
 def nonlinear(self,v):
  name=self.name;u=self.ifft(v)
  if name=='Fisher-KPP':n=-self.p['Reactivity']*u*u
  elif name=='Gray Scott':
   uvv=u[0]*u[1].square();n=torch.stack([self.p['Feed Rate']-uvv,uvv])
  elif name=='Swift-Hohenberg':n=u*u-u*u*u
  elif name=='Kuramoto-Sivashinsky':
   dx=self.ifft(1j*self.kx*v);dy=self.ifft(1j*self.ky*v);n=-.5*(dx*dx+dy*dy);n=n-n.mean((-2,-1),keepdim=True)
  elif name in {'Burgers','Korteweg-de-Vries'}:
   dx=self.ifft(1j*self.kx*v);dy=self.ifft(1j*self.ky*v);n=(6 if name=='Korteweg-de-Vries' else -1)*(u[0]*dx+u[1]*dy)
  elif 'Navier-Stokes' in name:
   inv=torch.where(self.k2==0,0,1/self.k2.clamp_min(1e-20));vx=self.ifft(1j*self.ky*inv*v);vy=self.ifft(-1j*self.kx*inv*v)
   dx=self.ifft(1j*self.kx*v);dy=self.ifft(1j*self.ky*v);n=vx*dx+vy*dy
  else:n=torch.zeros_like(u)
  return self.fft(n)*self.mask+self.force
 @torch.no_grad()
 def step(self,u):
  if self.fine:
   if not self.initialized:
    latent=torch.fft.irfft2(torch.fft.rfft2(u.to(self.real_dtype))/self.observation,s=self.original_shape);v=self.fft(resample(latent,self.shape));self.initialized=True
   else:v=self.internal
  else:v=self.fft(u.to(self.real_dtype))/self.observation
  if self.name=='Diffusion':return self.ifft(self.e*v*self.observation)
  if self.graph is not None:
   self.buffer.copy_(v)
   for _ in range(self.substeps):self.graph.replay()
   v=self.buffer
  else:
   for _ in range(self.substeps):v=self.substep(v)
  if self.fine:
   self.internal=v
   low=resample(self.ifft(v),self.original_shape)
   return torch.fft.irfft2(torch.fft.rfft2(low)*self.observation,s=self.original_shape).float()
  return self.ifft(v*self.observation).float()
 def substep(self,v):
  if self.order==2:
   nv=self.nonlinear(v);stage=self.e*v+self.etd1*nv;return stage+self.etd2*(self.nonlinear(stage)-nv)
  nv=self.nonlinear(v);a=self.e2*v+self.q*nv;na=self.nonlinear(a);b=self.e2*v+self.q*na;nb=self.nonlinear(b);c=self.e2*a+self.q*(2*nb-nv)
  return self.e*v+self.f1*nv+2*self.f2*(na+nb)+self.f3*self.nonlinear(c)
