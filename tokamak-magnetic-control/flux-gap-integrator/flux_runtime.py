"""Fixed normalized-flux reconstruction for the 2 kHz controller. NumPy only."""
from pathlib import Path
from gap_runtime import GapDescriptor,GapObserver
from flux_residual_runtime import FluxResidual
from native_control import project
import numpy as np
from native_compact_flux import NativeCompactGeometry as CompactGeometry


class FluxEstimator:
    def __init__(self,path):
        d=np.load(path)
        self.sx=d['sx'];self.mu_x=d['mu_x'];self.mu_y=d['mu_y']
        self.G=d['G'];self.C=d['C'];self.var=d['var']+float(d['lam'])
        self.basis=d['basis'].astype(np.float32);self.pm=d['psi_mean'].astype(np.float32)
        self.W_all=np.linalg.solve(self.G+np.diag(self.var),self.C)
        self.residual=FluxResidual(Path(path).with_name('flux-residual.npz'))
        self.gap_observer=GapObserver(self.basis,self.pm,GapDescriptor(Path(path).with_name('gap-targets.npz')))
        self.reset()

    def reset(self):
        self.gap_observer.reset()
        self.residual.reset()
        self.keep=None;self.W=None;self.previous=None;self.geometry=CompactGeometry(self.basis,self.pm)

    def predict(self,obs,points,xpoints):
        if self.keep is None:
            keep=np.ones(513,bool);keep[:500]=obs[:500]!=0
            self.keep=np.flatnonzero(keep)
            self.W=self.W_all if keep.all() else np.linalg.solve(
                self.G[np.ix_(keep,keep)]+np.diag(self.var[keep]),self.C[keep])
            self.scale=620000/self.sx[self.keep]
            self.mx=self.mu_x[self.keep]
            self.native_keep=self.keep.astype(np.int32)
            self.native_weights=np.ascontiguousarray(self.scale[:,None]*self.W)
            self.native_bias=np.ascontiguousarray(self.mu_y-self.mx@self.W)
            self.native_coeff=np.empty_like(self.mu_y)
            self.native_args=(self.native_keep.ctypes.data,len(self.keep),self.native_weights.ctypes.data,
                              self.native_bias.ctypes.data,len(self.mu_y),self.native_coeff.ctypes.data)
        ip=max(float(obs[512]),100000.)
        project(obs.ctypes.data,*self.native_args)
        coeff=self.native_coeff.copy()
        coeff[:-1]+=self.residual(self.native_coeff,points)
        self.corrected_coeff=coeff
        decoded=self.geometry(coeff[:-1],points,xpoints)
        if decoded is None:
            # Retain the last geometric observation during a transient critical-point failure;
            # centroid and Ip control continue from their direct measurements.
            if self.previous is None:
                radii=np.linalg.norm(points-np.array([.95,0.]),axis=1)
                geometry=np.concatenate((radii,xpoints.ravel()))
            else:geometry=self.previous
        else:
            geometry=np.concatenate((decoded[0],decoded[1]));self.previous=geometry
        result=np.empty(39);result[:36]=geometry;result[38]=coeff[-1]
        result[36:38]=self.gap_observer(coeff[:-1],points,decoded,self.geometry.last_level)
        return result
