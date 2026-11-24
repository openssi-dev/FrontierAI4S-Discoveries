"""Fixed MAC-grid buoyant-fluid update, independently implemented in PyTorch."""
import math
import torch
import torch.nn.functional as F

def eligible(meta,channels):
 return channels==3 and str(meta.get('pde',''))=='Navier-Stokes: buoyant smoke (PDEArena)' and list(meta.get('fields',[]))==['u','vx','vy'] and 'buoyancy_y' in meta.get('constants',{})

class ArenaOperator:
 def __init__(self,meta,x):
  self.n,self.m=x.shape[-2:];self.device=x.device;self.dtype=torch.float64;x=x.to(self.dtype)
  self.hx=float(meta['domain_extent'][0])*(self.n-1)/self.n**2;self.hy=float(meta['domain_extent'][1])*(self.m-1)/self.m**2
  self.interval=float(meta['dt'])*13/14;self.substeps=max(1,math.ceil(self.interval/1.5000001));self.dt=self.interval/self.substeps;self.nu=.01;self.buoyancy=float(meta['constants']['buoyancy_y'])
  self.c=x[0].clone();self.u=F.pad(x[1],(0,0,0,1));self.v=F.pad(x[2],(0,1,0,0));device=self.device;dtype=self.dtype
  ix=torch.arange(self.n,device=device,dtype=dtype);iy=torch.arange(self.m,device=device,dtype=dtype)
  self.eig=(2*torch.cos(math.pi*ix/self.n)-2)[:,None]/self.hx**2+(2*torch.cos(math.pi*iy/self.m)-2)[None,:]/self.hy**2;self.eig[0,0]=1
  self.cx=(2/self.n)**.5*torch.cos(math.pi/self.n*ix[:,None]*(ix[None,:]+.5));self.cy=(2/self.m)**.5*torch.cos(math.pi/self.m*iy[:,None]*(iy[None,:]+.5));self.cx[0]*=2**-.5;self.cy[0]*=2**-.5
  self.coords={}
  for name,shape,offset in [('c',(self.n,self.m),(.5,.5)),('u',(self.n+1,self.m),(0.,.5)),('v',(self.n,self.m+1),(.5,0.))]:
   xx,yy=torch.meshgrid((torch.arange(shape[0],device=device,dtype=dtype)+offset[0])*self.hx,(torch.arange(shape[1],device=device,dtype=dtype)+offset[1])*self.hy,indexing='ij');self.coords[name]=(xx,yy,offset)
 def sample(self,f,xx,yy,offset,mode='border'):
  grid=torch.stack([2*(yy/self.hy-offset[1])/(f.shape[1]-1)-1,2*(xx/self.hx-offset[0])/(f.shape[0]-1)-1],-1)
  return F.grid_sample(f[None,None],grid[None],mode='bilinear',padding_mode=mode,align_corners=True)[0,0]
 def advect(self,f,name):
  xx,yy,off=self.coords[name];u=self.sample(self.u,xx,yy,(0,.5));v=self.sample(self.v,xx,yy,(.5,0));return self.sample(f,xx-self.dt*u,yy-self.dt*v,off,'border' if name=='c' else 'zeros')
 def diffuse(self,f):
  z=F.pad(f,(1,1,1,1));return f+self.dt*self.nu*((z[2:,1:-1]+z[:-2,1:-1]-2*f)/self.hx**2+(z[1:-1,2:]+z[1:-1,:-2]-2*f)/self.hy**2)
 def project(self,u,v):
  u[0].zero_();u[-1].zero_();v[:,0].zero_();v[:,-1].zero_();div=(u[1:]-u[:-1])/self.hx+(v[:,1:]-v[:,:-1])/self.hy
  ph=(self.cx@div@self.cy.T)/self.eig;ph[0,0].zero_();p=self.cx.T@ph@self.cy
  u[1:-1]-=(p[1:]-p[:-1])/self.hx;v[:,1:-1]-=(p[:,1:]-p[:,:-1])/self.hy;return u,v
 @torch.no_grad()
 def advance(self):
  for _ in range(self.substeps):
   c=self.advect(self.c,'c');u=self.advect(self.u,'u');v=self.advect(self.v,'v');v[:,1:-1]+=self.dt*self.buoyancy*.5*(c[:,1:]+c[:,:-1]);u=self.diffuse(u);v=self.diffuse(v);self.u,self.v=self.project(u,v);self.c=c
  return torch.stack([self.c,self.u[:-1],self.v[:,:-1]]).float()

 def step(self,x):
  return self.advance()
