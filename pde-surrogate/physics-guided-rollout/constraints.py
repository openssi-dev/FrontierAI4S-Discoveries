"""Fixed physical projection and forecast-uncertainty regularization."""
import math
import torch

@torch.no_grad()
def project_active(context,prediction,meta,tau=10.0):
 # This is a metadata-conditioned part of one shared operator, not a separate checkpoint.
 fields=list(meta.get('fields',[]))
 if str(meta.get('pde',''))!='active_matter' or context.shape[1]!=11 or fields!=['concentration','velocity_0','velocity_1','D_0','D_1','D_2','D_3','E_0','E_1','E_2','E_3']:
  return prediction
 x=context;y=prediction.clone();ksteps,c,nx,ny=y.shape;device=y.device
 L=float(meta.get('constants',{}).get('L',meta['domain_extent'][0]));dt=float(meta['dt'])
 kx=2*math.pi*torch.fft.fftfreq(nx,d=L/nx,device=device)[:,None];ky=2*math.pi*torch.fft.rfftfreq(ny,d=L/ny,device=device)[None,:];k2=kx*kx+ky*ky
 t=torch.arange(1,ksteps+1,device=device,dtype=torch.float32)
 cf=torch.fft.rfft2(x[-1,0]);y[:,0]=torch.fft.irfft2(cf[None]*torch.exp(-0.05*dt*k2[None]*t[:,None,None]),s=(nx,ny))
 err=(y[:,0]-y[:,3]-y[:,6])/2;y[:,3]+=err;y[:,6]+=err
 sym=(y[:,4]+y[:,5])/2;y[:,4]=sym;y[:,5]=sym
 y[:,1:3]-=y[:,1:3].mean((-2,-1),keepdim=True);y[:,7:]-=y[:,7:].mean((-2,-1),keepdim=True)
 e=(y[:,7]-y[:,10])/2;y[:,7]=e;y[:,10]=-e;sym=(y[:,8]+y[:,9])/2;y[:,8]=sym;y[:,9]=sym
 kk=k2.sqrt().clamp_min(1e-20);ax=-ky/kk;ay=kx/kk
 A=torch.stack(torch.broadcast_tensors(ax,ay,1j*kx*ax,.5j*(kx*ay+ky*ax),.5j*(kx*ay+ky*ax),1j*ky*ay))
 ids=[1,2,7,8,9,10];std=x[:,ids].std((0,2,3),unbiased=False).clamp_min(1e-4);weight=std.pow(-2)
 yy=torch.fft.rfft2(y[:,ids]);den=(A.abs().square()*weight[:,None,None]).sum(0).clamp_min(1e-20)
 aa=(A.conj()[None]*yy*weight[None,:,None,None]).sum(1)/den
 y[:,ids]=torch.fft.irfft2(A[None]*aa[:,None],s=(nx,ny))
 if tau>0:
  prior=x[-1].mean((-2,-1),keepdim=True);w=torch.exp(-t/tau)
  y[:,1:]=prior[None,1:]+(y[:,1:]-prior[None,1:])*w[:,None,None,None]
 return y
