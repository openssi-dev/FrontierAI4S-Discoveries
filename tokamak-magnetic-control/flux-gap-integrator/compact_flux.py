"""Evaluate fixed flux-basis projections near the controlled boundary and critical points."""
import numpy as np
from flux_geometry import DR,DZ,CENTER,decode


class CompactGeometry:
    def __init__(self,basis,mean):
        self.basis=np.asarray(basis,np.float64);self.mean=np.asarray(mean,np.float64)
        self.centers=None;self.target_key=None;self.patch_key=None
        di,dj=np.meshgrid(np.arange(-2,3),np.arange(-2,3),indexing='ij')
        self.offset=(65*di+dj).ravel()

    def targets(self,points):
        self.target_key=points.copy()
        direction=points-CENTER;radii=np.sqrt(np.sum(direction**2,axis=1));direction/=radii[:,None]
        x=(points[:,0]-.1)/DR;y=(points[:,1]+2.2)/DZ
        i=np.minimum(np.maximum(x.astype(int),0),63);j=np.minimum(np.maximum(y.astype(int),0),63)
        a=x-i;b=y-j;idx=65*i+j
        ids=np.array([idx,idx+65,idx+1,idx+66])
        w=np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
        wr=np.array([-(1-b),1-b,-b,b])/DR
        wz=np.array([-(1-a),-a,1-a,a])/DZ
        wd=wr*direction[:,0]+wz*direction[:,1]
        self.boundary_matrix=np.concatenate((np.sum(self.basis[:,ids]*w,axis=1),
                                              np.sum(self.basis[:,ids]*wd,axis=1)),axis=1)
        self.boundary_mean=np.concatenate((np.sum(self.mean[ids]*w,axis=0),np.sum(self.mean[ids]*wd,axis=0)))
        self.radii=radii

    def patches(self):
        ids=self.centers[:,None]+self.offset
        self.patch_matrix=self.basis[:,ids.ravel()].copy()
        self.patch_mean=self.mean[ids.ravel()]
        self.patch_key=self.centers.copy()

    def initialize(self,coeff,points,xpoints):
        psi=(self.mean+coeff@self.basis).reshape(65,65)
        result=decode(psi,points,xpoints)
        if result is not None:
            cp=np.vstack((result[2][:2],result[1].reshape(2,2)))
            ij=np.rint((cp-[.1,-2.2])/[DR,DZ]).astype(int)
            self.centers=65*ij[:,0]+ij[:,1]
            self.patches()
        return result

    def __call__(self,coeff,points,xpoints):
        if self.target_key is None or not np.array_equal(points,self.target_key):self.targets(points)
        if self.centers is None:return self.initialize(coeff,points,xpoints)
        if not np.array_equal(self.centers,self.patch_key):self.patches()
        field=(self.patch_mean+coeff@self.patch_matrix).reshape(3,5,5)
        gr=(field[:,2:,1:-1]-field[:,:-2,1:-1])/(2*DR)
        gz=(field[:,1:-1,2:]-field[:,1:-1,:-2])/(2*DZ)
        minimum=np.argmin((gr*gr+gz*gz).reshape(3,9),axis=1)
        k=np.arange(3);i=minimum//3+1;j=minimum%3+1
        fR=gr[k,i-1,j-1];fZ=gz[k,i-1,j-1];f=field[k,i,j]
        fRR=(field[k,i+1,j]-2*f+field[k,i-1,j])/(DR*DR)
        fZZ=(field[k,i,j+1]-2*f+field[k,i,j-1])/(DZ*DZ)
        fRZ=(field[k,i+1,j+1]+field[k,i-1,j-1]-field[k,i-1,j+1]-field[k,i+1,j-1])/(2*DR*DZ)
        det=fRR*fZZ-.25*fRZ*fRZ
        if det[0]<=0 or np.any(det[1:]>=0):return self.initialize(coeff,points,xpoints)
        dR=-(fR*fZZ-.5*fRZ*fZ)/det;dZ=-(fZ*fRR-.5*fRZ*fR)/det
        if np.any(abs(dR)>1.5*DR) or np.any(abs(dZ)>1.5*DZ):return self.initialize(coeff,points,xpoints)
        idx=self.centers+(i-2)*65+(j-2)
        cp=np.empty((3,3));cp[:,0]=.1+(idx//65)*DR+dR;cp[:,1]=-2.2+(idx%65)*DZ+dZ
        cp[:,2]=f+.5*(fR*dR+fZ*dZ);self.centers=idx
        level=.005*cp[0,2]+.995*max(cp[1,2],cp[2,2])
        values=self.boundary_mean+coeff@self.boundary_matrix
        slope=values[32:];slope=np.where(abs(slope)>.002,slope,np.where(slope<0,-.002,.002))
        delta=np.minimum(np.maximum((values[:32]-level)/slope,-.06),.06)
        return self.radii-delta,cp[1:,:2].ravel(),cp[0]
