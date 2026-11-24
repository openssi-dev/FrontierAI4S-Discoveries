"""Compact field geometry exposing the common boundary flux for gap inference."""
import ctypes
from pathlib import Path
import numpy as np
from compact_flux import CompactGeometry
from flux_geometry import critical,prepare_search

_lib=ctypes.CDLL(str(Path(__file__).with_name('compact_kernel.so')))
_kernel=_lib.compact_geometry;_kernel.argtypes=[ctypes.c_void_p]*5;_kernel.restype=ctypes.c_int

class NativeCompactGeometry(CompactGeometry):
    def __init__(self,basis,mean):
        super().__init__(basis,mean);self.output=np.empty(40);self.target_source=None;self.last_level=None
    def _initialize_level(self,coeff,points,xpoints):
        result=self.initialize(coeff,points,xpoints)
        if result is None:return None
        psi=(self.mean+coeff@self.basis).reshape(65,65)
        _,xp=critical(psi,prepare_search(points,xpoints))
        if len(xp):
            ids=np.argmin(np.sum((result[1].reshape(2,2)[:,None,:]-xp[None,:,:2])**2,axis=2),axis=1)
            self.last_level=float(.005*result[2][2]+.995*max(xp[ids,2]))
        return result
    def __call__(self,coeff,points,xpoints):
        if points is not self.target_source:
            if self.target_key is None or not np.array_equal(points,self.target_key):self.targets(points)
            self.target_source=points
        if self.centers is None:return self._initialize_level(coeff,points,xpoints)
        if not np.array_equal(self.centers,self.patch_key):self.patches()
        field=self.patch_mean+coeff@self.patch_matrix;values=self.boundary_mean+coeff@self.boundary_matrix
        ok=_kernel(field.ctypes.data,values.ctypes.data,self.radii.ctypes.data,self.centers.ctypes.data,self.output.ctypes.data)
        if not ok:return self._initialize_level(coeff,points,xpoints)
        self.last_level=float(self.output[39])
        return self.output[:32],self.output[32:36],self.output[36:39]
