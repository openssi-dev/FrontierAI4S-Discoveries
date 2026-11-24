"""Bundled scalar implementation of the same shared virtual-circuit controller."""
import ctypes
from pathlib import Path
import numpy as np

lib=ctypes.CDLL(str(Path(__file__).with_name('control_kernel.so')))
step=lib.control_step
step.argtypes=[ctypes.c_void_p]*8
step.restype=None
project=lib.flux_project
project.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,
                 ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
project.restype=None

class NativeControllerMixin:
    def reset(self,low,high):
        super().reset(low,high)
        assert self.ncol==11
        self.native_state=np.zeros(18)
        self.native_state[12]=np.nan
        self.native_cfg=np.concatenate((self.Rc,self.Lc.ravel(),self.lo,self.hi,self.low,self.high,np.zeros(44)))
        gi=np.load(Path(__file__).with_name('gap-integral.npz'))
        self.gap_integral_params=[float(gi[k]) for k in ['gain_per_s','cap_m','gate_m','boundary_budget_m']]
        margin=np.load(Path(__file__).with_name('shape-margin.npz'))
        self.gap_integral_params += [float(margin[k]) for k in ['uncertainty_m','tolerance_m']]
        self.native_target=np.empty(38)
        self.native_gains=np.empty(20)
        self.native_operators=np.empty((4,11,38))
        self.native_ptrs=[a.ctypes.data for a in (self.native_operators,self.native_target,
                          self.native_cfg,self.native_gains,self.native_state,self.out)]

    def act(self,obs):
        obs=np.asarray(obs,dtype=np.float64)
        t=obs[513:584]
        if self.tkey is None or not np.array_equal(t[:70],self.tkey):
            self._targets(obs,t)
            self.tkey=t[:70].copy()
            tangent=np.roll(self.points,-1,axis=0)-np.roll(self.points,1,axis=0)
            normal=np.c_[-tangent[:,1],tangent[:,0]]
            normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
            direction=(self.points-np.array([.95,0.]))/self.r_t[:,None]
            self.shape_cosine=np.abs(np.sum(direction*normal,axis=1))
            self.native_cfg[190:222]=self.shape_cosine
            for mask in range(4):
                self.native_operators[mask]=self._operator(bool(mask&1),bool(mask&2))
                K=self.native_operators[mask]/self.S[:,None]
                response=np.linalg.pinv(K@self.A_all,rcond=1e-10)@K[:,36:38]
                D=self.A_all[:32]@response
                D=self.shape_cosine[:,None]*D
                Q=D.T@D/32
                self.native_cfg[178+3*mask:181+3*mask]=[Q[0,0],Q[0,1],Q[1,1]]
            self.native_target[:32]=self.r_t
            self.native_target[32:36]=self.xt
            self.native_target[36:38]=self.gap_t
            p=self.p
            self.native_gains[:]=[p[k] for k in ['k_shape','k_zt','k_ip','ki_ip','kz_p','kz_d','kz_i',
                                               'ramp','tau_c','dmax','e_clip','x_gate']]+[self.dz_dI6,self.nx]+self.gap_integral_params
            if self.native_state[15]==0:self.native_state[14]=self.z_t
        y=self.est.predict(obs,self.points,self.xpoints)
        step(obs.ctypes.data,y.ctypes.data,*self.native_ptrs)
        self.z_t=float(self.native_state[14])
        return self.out.copy()
