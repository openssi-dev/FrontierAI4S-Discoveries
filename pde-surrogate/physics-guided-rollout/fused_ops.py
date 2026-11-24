"""Inference-only optional CUDA pointwise op with the original CPU fallback."""
import os
import tempfile
import torch
from pointwise_reference import reference

if 'TRITON_CACHE_DIR' not in os.environ:
    os.environ['TRITON_CACHE_DIR'] = tempfile.mkdtemp(prefix='pde_moment_rhs_cache_')
os.environ.setdefault('TRITON_CACHE_MANAGER', 'adjacent_cache:AdjacentFileCacheManager')
try:
    from kernel import fused
except ImportError:
    fused = None

_calls = {'fused_cuda': 0, 'fallback_cuda': 0, 'cpu': 0}


def fusion_available():
    return fused is not None


def dispatch_statistics():
    return dict(_calls)


def cpu_impl(s, dx, dy, vel, e0, e1, om, an, zeta):
    _calls['cpu'] += 1
    return reference(s, dx, dy, vel, e0, e1, om, an, zeta)


def cuda_impl(s, dx, dy, vel, e0, e1, om, an, zeta):
    args = [s, dx, dy, vel, e0, e1, om, an]
    if (fused is not None and s.dtype == dx.dtype == dy.dtype == torch.complex64
            and all(v.dtype == torch.float32 for v in [vel, e0, e1, om, an])
            and all(v.is_contiguous() for v in args)):
        _calls['fused_cuda'] += 1
        return fused(*args, zeta)
    _calls['fallback_cuda'] += 1
    return reference(*args, zeta)


_definition = torch.library.Library('pde_surrogate_e149', 'DEF')
_definition.define('pointwise(Tensor s, Tensor dx, Tensor dy, Tensor vel, Tensor e0, Tensor e1, Tensor om, Tensor an, float zeta) -> Tensor')
_cpu = torch.library.Library('pde_surrogate_e149', 'IMPL', 'CPU')
_cpu.impl('pointwise', cpu_impl)
_cuda = torch.library.Library('pde_surrogate_e149', 'IMPL', 'CUDA')
_cuda.impl('pointwise', cuda_impl)
