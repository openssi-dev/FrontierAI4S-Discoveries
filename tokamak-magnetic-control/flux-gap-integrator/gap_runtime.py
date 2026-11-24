"""Fixed target descriptor map and separatrix gaps on the evaluator's grid convention."""
import numpy as np

class GapDescriptor:
    def __init__(self,path):
        d=np.load(path);self.mean=d['mean'];self.weights=d['weights']
    def __call__(self,points):
        return self.weights[0]+(points.ravel()-self.mean)@self.weights[1:]

RGRID=np.linspace(.1,2.,65);ZGRID=np.linspace(-2.2,2.2,65)

def line_gaps(line,level,axis_r):
    ia=int(np.argmin(abs(RGRID-axis_r)))
    inside=np.flatnonzero(line[:ia]<level)
    outside=np.flatnonzero(line[ia:]<level)+ia
    if not len(inside):rin=RGRID[0]
    else:
        i=int(inside[-1]);den=line[i+1]-line[i]
        rin=RGRID[i]+(level-line[i])*(RGRID[i+1]-RGRID[i])/den if abs(den)>1e-15 else np.nan
    if not len(outside):rout=RGRID[-1]
    else:
        i=int(outside[0]);den=line[i]-line[i-1]
        rout=RGRID[i-1]+(level-line[i-1])*(RGRID[i]-RGRID[i-1])/den if i and abs(den)>1e-15 else np.nan
    return np.array([rin,rout])

class GapObserver:
    def __init__(self,basis,mean,descriptor):
        self.basis=basis.reshape(-1,65,65);self.mean=mean.reshape(65,65);self.descriptor=descriptor
        self.reset()
    def reset(self):
        self.target_source=None;self.grid_index=None;self.previous=None
    def __call__(self,coeff,points,decoded,level):
        if points is not self.target_source:
            self.target=self.descriptor(points);self.target_source=points
            index=int(np.argmin(abs(ZGRID-self.target[2])))
            if index!=self.grid_index:
                self.line_basis=np.ascontiguousarray(self.basis[:,:,index]);self.line_mean=self.mean[:,index].copy();self.grid_index=index
        if decoded is not None and level is not None:
            boundary=(level-.005*decoded[2][2])/.995
            line=self.line_mean+np.asarray(coeff,np.float32)@self.line_basis
            gaps=line_gaps(line,boundary,float(decoded[2][0]))
            if np.isfinite(gaps).all():self.previous=gaps
        return self.target[:2] if self.previous is None else self.previous
