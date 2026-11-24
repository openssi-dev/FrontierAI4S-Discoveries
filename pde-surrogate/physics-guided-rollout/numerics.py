"""Portable periodic Fourier resampling with even-Nyquist handling."""
import torch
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

