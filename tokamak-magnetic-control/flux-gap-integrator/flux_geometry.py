"""NumPy flux geometry, using the simulator's finite-difference critical-point convention.

The local quadratic critical-point formula follows FreeGS4E critical.py (LGPL-3.0).
This vectorized implementation contains no simulator dependency.
"""
import numpy as np

DR=1.9/64
DZ=4.4/64
CENTER=np.array([.95,0.])


def interpolate(grid, points):
    x=(points[:,0]-.1)/DR;y=(points[:,1]+2.2)/DZ
    i=np.clip(x.astype(int),0,63);j=np.clip(y.astype(int),0,63)
    a=x-i;b=y-j
    return (1-a)*((1-b)*grid[i,j]+b*grid[i,j+1])+a*((1-b)*grid[i+1,j]+b*grid[i+1,j+1])


def value_slope(grid,points,direction):
    """Fused bilinear value and exact directional derivative, avoiding full-grid gradients."""
    x=(points[:,0]-.1)/DR;y=(points[:,1]+2.2)/DZ
    i=np.minimum(np.maximum(x.astype(int),0),63)
    j=np.minimum(np.maximum(y.astype(int),0),63)
    a=x-i;b=y-j
    f00=grid[i,j];f10=grid[i+1,j];f01=grid[i,j+1];f11=grid[i+1,j+1]
    value=(1-a)*((1-b)*f00+b*f01)+a*((1-b)*f10+b*f11)
    slope=((1-b)*(f10-f00)+b*(f11-f01))*direction[:,0]/DR
    slope+=((1-a)*(f01-f00)+a*(f11-f10))*direction[:,1]/DZ
    return value,slope


def prepare_search(points,xpoints):
    z=float(np.median(points[:,1]))
    ranges=[(.76,1.24,z-.2,z+.2)]
    ranges.extend((x-.12,x+.12,y-.18,y+.18) for x,y in xpoints)
    mask=np.zeros((65,65),bool)
    for r0,r1,z0,z1 in ranges:
        i0=max(2,int((r0-.1)/DR));i1=min(63,int((r1-.1)/DR)+2)
        j0=max(2,int((z0+2.2)/DZ));j1=min(63,int((z1+2.2)/DZ)+2)
        mask[i0:i1,j0:j1]=True
    i,j=np.nonzero(mask);idx=65*i+j
    near=idx[:,None]+np.array([-66,-65,-64,-1,0,1,64,65,66])
    return i,j,near


def track_search(points):
    centers=np.rint((points-[.1,-2.2])/[DR,DZ]).astype(int)
    offsets=np.array([(i,j) for i in range(-2,3) for j in range(-2,3)])
    ij=(centers[:,None,:]+offsets).reshape(-1,2)
    ij=np.minimum(np.maximum(ij,2),62)
    idx=65*ij[:,0]+ij[:,1]
    return ij[:,0],ij[:,1],idx[:,None]+np.array([-66,-65,-64,-1,0,1,64,65,66])


def critical(psi,search=None):
    if search is None:
        gr=(psi[2:,1:-1]-psi[:-2,1:-1])/(2*DR)
        gz=(psi[1:-1,2:]-psi[1:-1,:-2])/(2*DZ)
        bp=gr*gr+gz*gz
        v=bp[1:-1,1:-1]
        good=np.ones(v.shape,bool)
        for di,dj in ((0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2)):
            good &= v<bp[di:di+61,dj:dj+61]
        i,j=np.nonzero(good);i+=2;j+=2
        fR=gr[i-1,j-1];fZ=gz[i-1,j-1]
    else:
        i,j,idx=search;flat=psi.ravel()
        gr=(flat[idx+65]-flat[idx-65])/(2*DR)
        gz=(flat[idx+1]-flat[idx-1])/(2*DZ)
        bp=gr*gr+gz*gz
        good=(bp[:,4]<np.minimum(np.minimum.reduce(bp[:,:4],axis=1),np.minimum.reduce(bp[:,5:],axis=1)))
        i=i[good];j=j[good];fR=gr[good,4];fZ=gz[good,4]
    fRR=(psi[i+1,j]-2*psi[i,j]+psi[i-1,j])/(DR*DR)
    fZZ=(psi[i,j+1]-2*psi[i,j]+psi[i,j-1])/(DZ*DZ)
    fRZ=(psi[i+1,j+1]+psi[i-1,j-1]-psi[i-1,j+1]-psi[i+1,j-1])/(2*DR*DZ)
    det=fRR*fZZ-.25*fRZ*fRZ
    safe=np.where(abs(det)>1e-16,det,1.)
    dR=-(fR*fZZ-.5*fRZ*fZ)/safe
    dZ=-(fZ*fRR-.5*fRZ*fR)/safe
    valid=(abs(det)>1e-16)&(abs(dR)<1.5*DR)&(abs(dZ)<1.5*DZ)
    pts=np.column_stack((.1+i*DR+dR,-2.2+j*DZ+dZ,psi[i,j]+.5*(fR*dR+fZ*dZ)))
    return pts[valid&(det>0)],pts[valid&(det<0)]


def decode(psi, targets, xp_targets, iterations=2, search=None):
    op,xp=critical(psi,search)
    # The control domain contains the core and its two divertor X-points.
    op=op[(op[:,0]>.5)&(op[:,0]<1.4)&(abs(op[:,1])<.6)]
    xp=xp[(xp[:,0]>.25)&(xp[:,0]<1.4)&(abs(xp[:,1])>.35)&(abs(xp[:,1])<1.8)]
    if not len(op) or not len(xp):
        return None
    axis=op[np.argmin((op[:,0]-1.05)**2+op[:,1]**2)]
    xp=xp[xp[:,2]<axis[2]]
    if not len(xp):return None
    nearest=np.argmin(np.sum((xp_targets[:,None,:]-xp[None,:,:2])**2,axis=2),axis=1)
    selected=xp[nearest]
    if np.max(np.sum((selected[:,:2]-xp_targets)**2,axis=1))>.3**2:return None
    level=.005*axis[2]+.995*max(selected[:,2])
    direction=targets-CENTER
    radii=np.linalg.norm(direction,axis=1)
    direction/=radii[:,None]
    trial=targets.copy()
    for _ in range(iterations):
        val,slope=value_slope(psi,trial,direction);val-=level
        slope=np.where(abs(slope)>.002,slope,np.where(slope<0,-.002,.002))
        trial-=np.minimum(np.maximum(val/slope,-.04),.04)[:,None]*direction
    estimate=np.linalg.norm(trial-CENTER,axis=1)
    return estimate,selected[:,:2].ravel(),axis


class FastGeometry:
    """Track the axis and two X-point grid minima between 0.5 ms samples."""
    def __init__(self):
        self.centers=None;self.targets=None
        self.offset=np.array([-66,-65,-64,-1,0,1,64,65,66])

    def _initialize(self,psi,targets,xpoints):
        result=decode(psi,targets,xpoints)
        if result is not None:
            points=np.vstack((result[2][:2],result[1].reshape(2,2)))
            ij=np.rint((points-[.1,-2.2])/[DR,DZ]).astype(int)
            self.centers=65*ij[:,0]+ij[:,1]
        return result

    def __call__(self,psi,targets,xpoints):
        if self.targets is None or not np.array_equal(targets,self.targets):
            self.targets=targets.copy();self.direction=targets-CENTER
            self.radii=np.sqrt(np.sum(self.direction**2,axis=1))
            self.direction/=self.radii[:,None]
        if self.centers is None:return self._initialize(psi,targets,xpoints)
        flat=psi.ravel();idx=self.centers[:,None]+self.offset
        gr=(flat[idx+65]-flat[idx-65])/(2*DR)
        gz=(flat[idx+1]-flat[idx-1])/(2*DZ)
        minimum=np.argmin(gr*gr+gz*gz,axis=1)
        k=np.arange(3);idx=idx[k,minimum];fR=gr[k,minimum];fZ=gz[k,minimum]
        fRR=(flat[idx+65]-2*flat[idx]+flat[idx-65])/(DR*DR)
        fZZ=(flat[idx+1]-2*flat[idx]+flat[idx-1])/(DZ*DZ)
        fRZ=(flat[idx+66]+flat[idx-66]-flat[idx-64]-flat[idx+64])/(2*DR*DZ)
        det=fRR*fZZ-.25*fRZ*fRZ
        if det[0]<=0 or np.any(det[1:]>=0):return self._initialize(psi,targets,xpoints)
        dR=-(fR*fZZ-.5*fRZ*fZ)/det;dZ=-(fZ*fRR-.5*fRZ*fR)/det
        if np.any(abs(dR)>1.5*DR) or np.any(abs(dZ)>1.5*DZ):
            return self._initialize(psi,targets,xpoints)
        self.centers=idx
        cp=np.empty((3,3));cp[:,0]=.1+(idx//65)*DR+dR;cp[:,1]=-2.2+(idx%65)*DZ+dZ
        cp[:,2]=flat[idx]+.5*(fR*dR+fZ*dZ)
        level=.005*cp[0,2]+.995*max(cp[1,2],cp[2,2])
        trial=targets.copy()
        for _ in range(2):
            val,slope=value_slope(psi,trial,self.direction);val-=level
            slope=np.where(abs(slope)>.002,slope,np.where(slope<0,-.002,.002))
            trial-=np.minimum(np.maximum(val/slope,-.04),.04)[:,None]*self.direction
        radial=self.radii+np.sum((trial-targets)*self.direction,axis=1)
        return radial,cp[1:,:2].ravel(),cp[0]
