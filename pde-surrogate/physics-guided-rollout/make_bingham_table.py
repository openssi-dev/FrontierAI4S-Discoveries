import numpy as np
from scipy.special import ive
from pathlib import Path
s=np.linspace(0,12,8193);mu=-np.expm1(-s);r=mu[1:];k=np.where(r<.53,2*r+r**3+5*r**5/6,np.where(r<.85,-.4+1.39*r+.43/(1-r),1/(r**3-4*r**2+3*r)))
for _ in range(6):
 z=ive(1,k)/ive(0,k);k=np.maximum(k+(r-z)/np.maximum(1-z*z-z/k,1e-14),1e-10)
t=np.zeros((65,len(s)),np.float32);t[0]=1
for j in range(1,65):t[j,1:]=ive(j,k)/ive(0,k)
np.save(Path(__file__).with_name('bingham_table.npy'),t)
