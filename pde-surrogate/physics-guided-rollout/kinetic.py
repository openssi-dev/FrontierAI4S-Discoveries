from state_basis import eighth_increment
"""Portable, fixed-parameter angular moment operator; PyTorch JIT accelerates inference."""
import math
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
torch._C._jit_set_texpr_fuser_enabled(False)
torch._C._jit_override_can_fuse_on_cpu(False)
torch._C._jit_override_can_fuse_on_gpu(False)
torch._C._jit_set_profiling_executor(False)

@torch.jit.script
def flow(s:torch.Tensor,psi:torch.Tensor,kx:torch.Tensor,ky:torch.Tensor,inv:torch.Tensor,mask:torch.Tensor,alpha:float,zeta:float,iterations:int,nx:int,ny:int)->Tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
 c=s[0].real;q=s[1].real*.5;r=s[1].imag*.5;sr=s[2].real;si=s[2].imag
 base0=2*alpha*q-.8*zeta*((c-sr)*q-si*r);base1=alpha*r-.4*zeta*((c+sr)*r-si*q);pc=.1*c.mean();ps=psi
 for _ in range(iterations):
  e0=torch.fft.irfft2(-kx*ky*ps,s=[nx,ny]);e1=torch.fft.irfft2(.5*(kx*kx-ky*ky)*ps,s=[nx,ny])
  sig0=base0+.4*((c+sr)*e0+si*e1);sig1=base1+.2*(si*e0+(c-sr)*e1)
  sf=torch.fft.rfft2(torch.stack([sig0,sig1]));raw=(kx*ky*sf[0]+(ky*ky-kx*kx)*sf[1])*inv*inv*mask
  ps=(raw+pc*ps)/(1+pc)
 vel=torch.fft.irfft2(torch.stack([1j*ky*ps,-1j*kx*ps]),s=[nx,ny]);e0=torch.fft.irfft2(-kx*ky*ps,s=[nx,ny]);e1=torch.fft.irfft2(.5*(kx*kx-ky*ky)*ps,s=[nx,ny]);om=torch.fft.irfft2((kx*kx+ky*ky)*ps,s=[nx,ny])
 return vel,e0,e1,om,ps

@torch.jit.script
def rhs(v:torch.Tensor,psi:torch.Tensor,kx:torch.Tensor,ky:torch.Tensor,khx:torch.Tensor,khy:torch.Tensor,inv:torch.Tensor,mask:torch.Tensor,maskh:torch.Tensor,an:torch.Tensor,alpha:float,zeta:float,iterations:int,nx:int,ny:int)->Tuple[torch.Tensor,torch.Tensor]:
 s=torch.fft.ifft2(v);vel,e0,e1,om,ps=flow(s,psi,khx,khy,inv,maskh,alpha,zeta,iterations,nx,ny)
 dx=torch.fft.ifft2(1j*kx*v);dy=torch.fft.ifft2(1j*ky*v);out=-vel[0]*dx-vel[1]*dy
 A=e1+zeta*s[1].imag;B=-e0-zeta*s[1].real
 out=out+1j*an*.5*om*s
 out[:-1]=out[:-1]+.5j*an[:-1]*(A-1j*B)*s[1:]
 out[1:]=out[1:]+.5j*an[1:]*(A+1j*B)*s[:-1]
 out[0]=out[0].real.to(out.dtype)
 nf=torch.fft.fft2(out)*mask;nf[0,0,0].zero_()
 return nf,ps

@torch.jit.script
def integrate(v:torch.Tensor,psi:torch.Tensor,kx:torch.Tensor,ky:torch.Tensor,khx:torch.Tensor,khy:torch.Tensor,inv:torch.Tensor,mask:torch.Tensor,maskh:torch.Tensor,an:torch.Tensor,e:torch.Tensor,e2:torch.Tensor,q:torch.Tensor,f1:torch.Tensor,f2:torch.Tensor,f3:torch.Tensor,alpha:float,zeta:float,iterations:int,substeps:int,nx:int,ny:int)->Tuple[torch.Tensor,torch.Tensor]:
 ps=psi
 for _ in range(substeps):
  nv,ps=rhs(v,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  a=e2*v+q*nv;na,ps=rhs(a,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  b=e2*v+q*na;nb,ps=rhs(b,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  cc=e2*a+q*(2*nb-nv);nc,ps=rhs(cc,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  v=e*v+f1*nv+2*f2*(na+nb)+f3*nc
 return v,ps

def resample_axis(x,n,axis):
 old=x.shape[axis]
 if old==n:return x
 real=not x.is_complex();xf=torch.fft.fft(x,dim=axis);shape=list(x.shape);shape[axis]=n;y=torch.zeros(shape,device=x.device,dtype=xf.dtype);nn=min(old,n);nyq=nn//2+1
 sl=[slice(None)]*x.ndim;sl[axis]=slice(0,nyq);y[tuple(sl)]=xf[tuple(sl)]
 neg=nn-nyq
 if neg:
  sl[axis]=slice(-neg,None);y[tuple(sl)]=xf[tuple(sl)]
 if nn%2==0:
  sl[axis]=nn//2
  if n<old:
   sr=sl.copy();sr[axis]=-nn//2;y[tuple(sl)]+=xf[tuple(sr)]
  elif old<n:
   y[tuple(sl)]*=.5;sr=sl.copy();sr[axis]=-nn//2;y[tuple(sr)]=y[tuple(sl)]
 out=torch.fft.ifft(y,dim=axis)*(n/old)
 return out.real if real else out

def resample(x,shape):return resample_axis(resample_axis(x,shape[0],-2),shape[1],-1)

def phi(z,n):
 near=z.abs()<.5;safe=torch.where(near,torch.ones_like(z),z);v=torch.expm1(safe)
 for j in range(1,n):v=v-safe**j/math.factorial(j)
 v=v/safe**n;zs=torch.where(near,z,torch.zeros_like(z));series=torch.zeros_like(z)
 for j in range(16):series+=zs**j/math.factorial(n+j)
 return torch.where(near,series,v)

from fused_ops import fusion_available

@torch.jit.script
def _fused_rhs(v:torch.Tensor,psi:torch.Tensor,kx:torch.Tensor,ky:torch.Tensor,khx:torch.Tensor,khy:torch.Tensor,inv:torch.Tensor,mask:torch.Tensor,maskh:torch.Tensor,an:torch.Tensor,alpha:float,zeta:float,iterations:int,nx:int,ny:int)->Tuple[torch.Tensor,torch.Tensor]:
 s=torch.fft.ifft2(v);vel,e0,e1,om,ps=flow(s,psi,khx,khy,inv,maskh,alpha,zeta,iterations,nx,ny)
 dx=torch.fft.ifft2(1j*kx*v);dy=torch.fft.ifft2(1j*ky*v)
 out=torch.ops.pde_surrogate_e149.pointwise(s,dx,dy,vel,e0,e1,om,an,zeta)
 nf=torch.fft.fft2(out)*mask;nf[0,0,0].zero_()
 return nf,ps

@torch.jit.script
def _fused_integrate(v:torch.Tensor,psi:torch.Tensor,kx:torch.Tensor,ky:torch.Tensor,khx:torch.Tensor,khy:torch.Tensor,inv:torch.Tensor,mask:torch.Tensor,maskh:torch.Tensor,an:torch.Tensor,e:torch.Tensor,e2:torch.Tensor,q:torch.Tensor,f1:torch.Tensor,f2:torch.Tensor,f3:torch.Tensor,alpha:float,zeta:float,iterations:int,substeps:int,nx:int,ny:int)->Tuple[torch.Tensor,torch.Tensor]:
 ps=psi
 for _ in range(substeps):
  nv,ps=_fused_rhs(v,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  a=e2*v+q*nv;na,ps=_fused_rhs(a,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  b=e2*v+q*na;nb,ps=_fused_rhs(b,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  cc=e2*a+q*(2*nb-nv);nc,ps=_fused_rhs(cc,ps,kx,ky,khx,khy,inv,mask,maskh,an,alpha,zeta,iterations,nx,ny)
  v=e*v+f1*nv+2*f2*(na+nb)+f3*nc
 return v,ps

class _MomentOperator:
 def __init__(self,meta,context,modes=40,resolution=128,iterations=6,init='bingham',spatial_mask=True,cuda_graph=False,fused_moment_rhs=False):
  self.device=context.device;self.original_shape=context.shape[-2:];self.shape=(min(resolution,context.shape[-2]),min(resolution,context.shape[-1]));self.nx,self.ny=self.shape;self.M=modes;self.iterations=iterations
  self.fused_moment_rhs=bool(fused_moment_rhs and self.device.type=='cuda' and fusion_available())
  self._integrator=_fused_integrate if self.fused_moment_rhs else integrate
  self.context=resample(context,self.shape);x=self.context[0];self.alpha=float(meta['constants']['alpha']);self.zeta=float(meta['constants']['zeta']);L=float(meta['constants']['L']);dt=float(meta['dt']);device=self.device
  self.kx=2*math.pi*torch.fft.fftfreq(self.nx,d=L/self.nx,device=device)[:,None];self.ky=2*math.pi*torch.fft.fftfreq(self.ny,d=L/self.ny,device=device)[None,:];self.khx=self.kx;self.khy=2*math.pi*torch.fft.rfftfreq(self.ny,d=L/self.ny,device=device)[None,:]
  self.inv=torch.where(self.khx**2+self.khy**2==0,0,1/(self.khx**2+self.khy**2).clamp_min(1e-20))
  self.mask=(torch.fft.fftfreq(self.nx,device=device).abs()[:,None]<1/3)&(torch.fft.fftfreq(self.ny,device=device).abs()[None,:]<1/3)
  self.maskh=(torch.fft.fftfreq(self.nx,device=device).abs()[:,None]<1/3)&(torch.fft.rfftfreq(self.ny,device=device).abs()[None,:]<1/3)
  if not spatial_mask:self.mask=torch.ones_like(self.mask);self.maskh=torch.ones_like(self.maskh)
  self.substeps=max(8,math.ceil(dt*2*modes*(self.zeta+abs(self.alpha))/2));h=dt/self.substeps;self.an=(2*torch.arange(modes+1,device=device))[:,None,None].float()
  lin=-.05*(self.kx.double()**2+self.ky.double()**2)[None]-.05*self.an.double()**2;z=h*lin
  self.e=torch.exp(z).float();self.e2=torch.exp(z/2).float();self.q=(h/2*phi(z/2,1)).float();p1,p2,p3=phi(z,1),phi(z,2),phi(z,3);self.f1=(h*(p1-3*p2+4*p3)).float();self.f2=(h*(p2-2*p3)).float();self.f3=(h*(-p2+4*p3)).float()
  c=x[0];f2=(x[3]-x[6])+1j*(x[4]+x[5]);state=torch.zeros((modes+1,self.nx,self.ny),device=device,dtype=torch.complex64);state[0]=c;state[1]=f2
  if init=='bingham':
   table=torch.as_tensor(np.load(Path(__file__).with_name('bingham_table.npy')),device=device)
   mu=(f2.abs()/c.clamp_min(1e-8)).clamp(0,1-1e-6);pos=(-torch.log1p(-mu)).clamp_max(12)*(table.shape[1]-1)/12;i=pos.long().clamp_max(table.shape[1]-2);w=pos-i;ang=torch.angle(f2)
   for j in range(2,modes+1):
    ratio=table[j,i]*(1-w)+table[j,i+1]*w;state[j]=c*ratio*torch.exp(1j*j*ang)
  self.v=torch.fft.fft2(state);uh=torch.fft.rfft2(x[1:3]);self.psi=(1j*self.khx*uh[1]-1j*self.khy*uh[0])*self.inv
  self.graph=None
  if cuda_graph and self.device.type=='cuda':
   vb=self.v.clone();pb=self.psi.clone()
   def body():
    with torch.jit.optimized_execution(False):
     vn,pn=self._integrator(self.v,self.psi,self.kx,self.ky,self.khx,self.khy,self.inv,self.mask,self.maskh,self.an,self.e,self.e2,self.q,self.f1,self.f2,self.f3,self.alpha,self.zeta,self.iterations,1,self.nx,self.ny)
    self.v.copy_(vn);self.psi.copy_(pn)
   stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
   with torch.cuda.stream(stream):
    for _ in range(3):body()
   torch.cuda.current_stream().wait_stream(stream);self.v.copy_(vb);self.psi.copy_(pb);torch.cuda.synchronize()
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):body()
   self.v.copy_(vb);self.psi.copy_(pb);self.graph=graph
 @torch.no_grad()
 def advance(self):
  if self.graph is not None:
   for _ in range(self.substeps):self.graph.replay()
   return
  with torch.jit.optimized_execution(False):
   self.v,self.psi=self._integrator(self.v,self.psi,self.kx,self.ky,self.khx,self.khy,self.inv,self.mask,self.maskh,self.an,self.e,self.e2,self.q,self.f1,self.f2,self.f3,self.alpha,self.zeta,self.iterations,self.substeps,self.nx,self.ny)
 @torch.no_grad()
 def observe(self,x):
  s=torch.fft.ifft2(self.v);s[0]=x[0];s[1]=(x[3]-x[6])+1j*(x[4]+x[5]);self.v.copy_(torch.fft.fft2(s));uh=torch.fft.rfft2(x[1:3]);self.psi.copy_((1j*self.khx*uh[1]-1j*self.khy*uh[0])*self.inv)
 @torch.no_grad()
 def decode(self):
  s=torch.fft.ifft2(self.v)
  with torch.jit.optimized_execution(False):
   vel,e0,e1,_,pn=flow(s,self.psi,self.khx,self.khy,self.inv,self.maskh,self.alpha,self.zeta,self.iterations,self.nx,self.ny)
  self.psi.copy_(pn)
  c=s[0].real;q=s[1].real*.5;r=s[1].imag*.5
  y=torch.stack([c,vel[0],vel[1],c*.5+q,r,r,c*.5-q,e0,e1,e1,-e0]);return resample(y,self.original_shape)
 @torch.no_grad()
 def rollout(self,steps,guard=False):
  for j in range(1,4):
   self.advance()
   if guard and not torch.isfinite(self.v).all():return self.context.new_empty((0,11,*self.original_shape))
   self.observe(self.context[j])
  out=[]
  for _ in range(steps):
   self.advance();y=self.decode()
   if guard:
    finite=torch.isfinite(y).all();positive=(y[0]>0).all();moment=((y[3]-y[6]).square()+4*y[4].square()<=1.21*y[0].square()).all()
    if not (finite and positive and moment):break
   out.append(y)
  return torch.stack(out) if out else self.context.new_empty((0,11,*self.original_shape))

"""Fixed linear Stokes observation layer for physical hidden moments, no parameter fitting."""
import torch

class _FlowObservedOperator(_MomentOperator):
 def __init__(self,meta,context,observer_weight=1.,observer_ridge=.01,observer_iterations=12,**kwargs):
  super().__init__(meta,context,**kwargs);self.observer_weight=observer_weight;self.observer_ridge=observer_ridge;self.observer_iterations=observer_iterations;self.observer_stats=[]
  self.r0=self.khx*self.khy*self.inv*self.maskh;self.r1=.5*(self.khy.square()-self.khx.square())*self.inv*self.maskh
 def observe(self,x):
  super().observe(x)
  s=torch.fft.ifft2(self.v);c=x[0];f2=s[1];q=.5*f2.real;r=.5*f2.imag;e0=x[7];e1=x[8]
  a=.8*self.zeta*q+.4*e0;b=.8*self.zeta*r+.4*e1
  const0=2*self.alpha*q-.8*self.zeta*c*q+.4*c*e0;const1=self.alpha*r-.4*self.zeta*c*r+.2*c*e1
  def R(z,m):return torch.fft.irfft2(torch.fft.rfft2(z)*m,s=self.shape)
  def A(z):return R(a*z[0]+b*z[1],self.r0)+R(-b*z[0]+a*z[1],self.r1)
  def AT(z):
   u=R(z,self.r0);v=R(z,self.r1);return torch.stack([a*u-b*v,b*u+a*v])
  obs=torch.fft.irfft2((self.khx.square()+self.khy.square())*self.psi*self.maskh,s=self.shape);prior=torch.stack([s[2].real,s[2].imag]);residual=obs-R(const0,self.r0)-2*R(const1,self.r1)-A(prior)
  ridge=(.25*(a.square()+b.square()).mean()*self.observer_ridge).clamp_min(1e-8)
  solution=torch.zeros_like(residual);rr=residual.clone();direction=rr.clone();norm=rr.square().sum()
  for _ in range(self.observer_iterations):
   action=A(AT(direction))+ridge*direction;alpha=norm/(direction*action).sum().clamp_min(1e-20);solution=solution+alpha*direction;rr=rr-alpha*action;nextnorm=rr.square().sum();direction=rr+nextnorm/norm.clamp_min(1e-20)*direction;norm=nextnorm
  correction=AT(solution)*self.observer_weight;estimate=prior+correction;f4=estimate[0]+1j*estimate[1]
  # Necessary Toeplitz moment positivity: |F4-F2^2/c| <= c-|F2|^2/c.
  center=f2.square()/c.clamp_min(1e-8);radius=(c-f2.abs().square()/c.clamp_min(1e-8)).clamp_min(0);delta=f4-center;f4=center+delta*torch.minimum(torch.ones_like(radius),radius/delta.abs().clamp_min(1e-10))
  after=residual-A(torch.stack([f4.real,f4.imag])-prior);self.observer_stats.append({'before':float(residual.square().mean().sqrt()),'after':float(after.square().mean().sqrt()),'correction_rms':float(correction.square().mean().sqrt())});s[2]=f4;self.v.copy_(torch.fft.fft2(s))

"""Geometric transport of latent angular moments when observed low moments arrive."""
from pathlib import Path
import numpy as np,torch

class KineticOperator(_FlowObservedOperator):
 def __init__(self,meta,context,transport='phase',**kwargs):
  super().__init__(meta,context,**kwargs);self.transport=transport;self.table=torch.as_tensor(np.load(Path(__file__).with_name('bingham_table.npy')),device=context.device)
 def ratios(self,mu):
  pos=(-torch.log1p(-mu.clamp(0,1-1e-6))).clamp_max(12)*(self.table.shape[1]-1)/12;i=pos.long().clamp_max(self.table.shape[1]-2);w=pos-i;rows=torch.arange(self.M+1,device=mu.device)[:,None,None];return self.table[rows,i]*(1-w)+self.table[rows,i+1]*w
 def observe(self,x):
  s=torch.fft.ifft2(self.v);c0=s[0].real.clamp_min(1e-8);c1=x[0].clamp_min(1e-8);old=s[1];new=(x[3]-x[6])+1j*(x[4]+x[5]);mu0=old.abs()/c0;mu1=new.abs()/c1
  confidence=(torch.minimum(mu0,mu1)/.1).clamp_max(1);angle=torch.angle(new*old.conj())*confidence
  gain=(c1/c0)[None]*torch.exp(1j*(self.an*.5)*angle)
  if self.transport=='bingham':
   rat0=self.ratios(mu0);rat1=self.ratios(mu1);ratio=(rat1/rat0.clamp_min(1e-8)).clamp(.5,2.);gain=gain*(1+confidence[None]*(ratio-1))
  s[2:]=s[2:]*gain[2:];self.v.copy_(torch.fft.fft2(s));super().observe(x)

"""Append to a fixed moment operator to integrate three hidden-state quadrature nodes."""
_EncodedMomentOperator = KineticOperator

class KineticOperator(_EncodedMomentOperator):
 def __init__(self,meta,context,quadrature_scale=0.,quadrature_seed=20261026,latent_scale=.01,latent_coefficients=None,**kwargs):
  super().__init__(meta,context,**kwargs)
  self.quadrature_scale=float(quadrature_scale);self.quadrature_seed=int(quadrature_seed)
  self.quadrature_length=float(meta['constants']['L'])/30
  self.latent_scale=float(latent_scale);self.latent_coefficients=latent_coefficients
 @torch.no_grad()
 def rollout(self,steps,guard=False):
  if self.quadrature_scale<=0 and self.latent_coefficients is None:return super().rollout(steps,guard)
  for j in range(1,4):
   self.advance()
   if guard and not torch.isfinite(self.v).all():return self.context.new_empty((0,11,*self.original_shape))
   self.observe(self.context[j])
  initial=self.v.clone();psi=self.psi.clone();state=torch.fft.ifft2(initial)
  if self.latent_coefficients is not None:
   values=resample(self.latent_coefficients[:2].to(self.device),self.shape)
   concentration=state[0].real.clamp_min(1e-8);alignment=(state[1].abs()/concentration).clamp(0,1)
   direction=torch.complex(torch.tanh(values[0]),torch.tanh(values[1]))
   state[3]=state[3]+self.latent_scale*concentration*alignment.pow(3)*direction
   values8=resample(self.latent_coefficients[2:4].to(self.device),self.shape)
   state[4]=state[4]+eighth_increment(state,values8,self.latent_scale)
  rng=torch.Generator(device=self.device);rng.manual_seed(self.quadrature_seed)
  noise=torch.randn(self.shape,device=self.device,generator=rng)
  filt=torch.exp(-.5*(self.khx.square()+self.khy.square())*self.quadrature_length**2)
  noise=torch.fft.irfft2(torch.fft.rfft2(noise)*filt,s=self.shape)
  scale=noise.std() if noise.numel()>1 else noise.new_tensor(1.)
  noise=noise/scale.clamp_min(1e-12)
  forecasts=[]
  for sign in [0.,-1.,1.]:
   s=state.clone();s[2:]*=torch.exp(1j*(self.an[2:]*.5)*noise[None]*(sign*self.quadrature_scale))
   c=s[0].real.clamp_min(1e-8);center=s[1].square()/c;radius=(c-s[1].abs().square()/c).clamp_min(0)
   delta=s[2]-center;s[2]=center+delta*torch.minimum(torch.ones_like(radius),radius/delta.abs().clamp_min(1e-10))
   self.v.copy_(torch.fft.fft2(s));self.psi.copy_(psi);out=[]
   for _ in range(steps):
    self.advance();y=self.decode()
    if guard:
     finite=torch.isfinite(y).all();positive=(y[0]>0).all();moment=((y[3]-y[6]).square()+4*y[4].square()<=1.21*y[0].square()).all()
     if not (finite and positive and moment):break
    out.append(y)
   forecasts.append(torch.stack(out) if out else self.context.new_empty((0,11,*self.original_shape)))
  used=min(len(y) for y in forecasts)
  return (forecasts[0][:used]+forecasts[1][:used]+forecasts[2][:used])/3



# Independent-stream quadrature: unchanged one-node arithmetic and guards.
_SequentialQuadratureOperator = KineticOperator

class KineticOperator(_SequentialQuadratureOperator):
 def __init__(self,meta,context,stream_quadrature=False,**kwargs):
  super().__init__(meta,context,**kwargs)
  self._quadrature_streams=[];self._quadrature_operators=[]
  if stream_quadrature and self.device.type=='cuda' and (self.quadrature_scale>0 or self.latent_coefficients is not None):
   base_kwargs={key:value for key,value in kwargs.items() if key not in ['quadrature_scale','quadrature_seed','latent_scale','latent_coefficients']}
   self._quadrature_operators=[_EncodedMomentOperator(meta,context,**base_kwargs) for _ in range(2)]
   self._quadrature_streams=[torch.cuda.Stream(device=self.device) for _ in range(3)]
 @torch.no_grad()
 def rollout(self,steps,guard=False):
  if not self._quadrature_streams:return super().rollout(steps,guard)
  for j in range(1,4):
   self.advance()
   if guard and not torch.isfinite(self.v).all():return self.context.new_empty((0,11,*self.original_shape))
   self.observe(self.context[j])
  initial=self.v.clone();psi=self.psi.clone();state=torch.fft.ifft2(initial)
  if self.latent_coefficients is not None:
   values=resample(self.latent_coefficients[:2].to(self.device),self.shape)
   concentration=state[0].real.clamp_min(1e-8);alignment=(state[1].abs()/concentration).clamp(0,1)
   direction=torch.complex(torch.tanh(values[0]),torch.tanh(values[1]))
   state[3]=state[3]+self.latent_scale*concentration*alignment.pow(3)*direction
   values8=resample(self.latent_coefficients[2:4].to(self.device),self.shape)
   state[4]=state[4]+eighth_increment(state,values8,self.latent_scale)
  rng=torch.Generator(device=self.device);rng.manual_seed(self.quadrature_seed)
  noise=torch.randn(self.shape,device=self.device,generator=rng)
  filt=torch.exp(-.5*(self.khx.square()+self.khy.square())*self.quadrature_length**2)
  noise=torch.fft.irfft2(torch.fft.rfft2(noise)*filt,s=self.shape)
  scale=noise.std() if noise.numel()>1 else noise.new_tensor(1.)
  noise=noise/scale.clamp_min(1e-12)
  operators=[self]+self._quadrature_operators
  for operator,sign in zip(operators,[0.,-1.,1.]):
   s=state.clone();s[2:]*=torch.exp(1j*(self.an[2:]*.5)*noise[None]*(sign*self.quadrature_scale))
   c=s[0].real.clamp_min(1e-8);center=s[1].square()/c;radius=(c-s[1].abs().square()/c).clamp_min(0)
   delta=s[2]-center;s[2]=center+delta*torch.minimum(torch.ones_like(radius),radius/delta.abs().clamp_min(1e-10))
   operator.v.copy_(torch.fft.fft2(s));operator.psi.copy_(psi)
  main=torch.cuda.current_stream(self.device)
  for stream in self._quadrature_streams:stream.wait_stream(main)
  forecasts=[[],[],[]]
  for _ in range(steps):
   values=[];flags=[]
   for stream,operator in zip(self._quadrature_streams,operators):
    with torch.cuda.stream(stream):
     operator.advance();y=operator.decode();values.append(y)
     if guard:
      finite=torch.isfinite(y).all();positive=(y[0]>0).all();moment=((y[3]-y[6]).square()+4*y[4].square()<=1.21*y[0].square()).all()
      flags.append((finite,positive,moment))
   for stream in self._quadrature_streams:main.wait_stream(stream)
   if guard and not all(bool(finite and positive and moment) for finite,positive,moment in flags):break
   for out,value in zip(forecasts,values):
    value.record_stream(main);out.append(value)
  forecasts=[torch.stack(out) if out else self.context.new_empty((0,11,*self.original_shape)) for out in forecasts]
  used=min(len(y) for y in forecasts)
  return (forecasts[0][:used]+forecasts[1][:used]+forecasts[2][:used])/3
