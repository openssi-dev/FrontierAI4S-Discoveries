"""Manufactured-input screen for a fused active-moment pointwise RHS."""
import torch
import triton
import triton.language as tl


@triton.jit
def _complex_multiply(ar, ai, br, bi):
    # c10::complex multiplication expressions; explicit contraction is confined
    # to each complex product, not across eager operation boundaries.
    return tl.fma(ar, br, -(ai * bi)), tl.fma(ar, bi, ai * br)


@triton.jit
def _pointwise(S, DX, DY, VEL, E0, E1, OM, AN, OUT, Zeta,
               P: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < M * P
    mode = index // P
    pos = index % P
    sr = tl.load(S + 2 * index, valid, 0.)
    si = tl.load(S + 2 * index + 1, valid, 0.)
    dxr = tl.load(DX + 2 * index, valid, 0.)
    dxi = tl.load(DX + 2 * index + 1, valid, 0.)
    dyr = tl.load(DY + 2 * index, valid, 0.)
    dyi = tl.load(DY + 2 * index + 1, valid, 0.)
    ux = tl.load(VEL + pos, valid, 0.)
    uy = tl.load(VEL + P + pos, valid, 0.)
    e0 = tl.load(E0 + pos, valid, 0.)
    e1 = tl.load(E1 + pos, valid, 0.)
    omega = tl.load(OM + pos, valid, 0.)
    an = tl.load(AN + mode, valid, 0.)
    f2r = tl.load(S + 2 * (P + pos), valid, 0.)
    f2i = tl.load(S + 2 * (P + pos) + 1, valid, 0.)
    a = e1 + Zeta * f2i
    b = -e0 - Zeta * f2r
    real = (-ux) * dxr - uy * dyr
    imag = (-ux) * dxi - uy * dyi
    rotation = (an * .5) * omega
    rr, ri = _complex_multiply(tl.full((BLOCK,), 0., tl.float32), rotation, sr, si)
    real = real + rr
    imag = imag + ri
    half_an = .5 * an
    plusr = tl.load(S + 2 * (index + P), valid & (mode < M-1), 0.)
    plusi = tl.load(S + 2 * (index + P) + 1, valid & (mode < M-1), 0.)
    cr = half_an * b
    ci = half_an * a
    rr, ri = _complex_multiply(cr, ci, plusr, plusi)
    real = tl.where(mode < M-1, real + rr, real)
    imag = tl.where(mode < M-1, imag + ri, imag)
    minusr = tl.load(S + 2 * (index - P), valid & (mode > 0), 0.)
    minusi = tl.load(S + 2 * (index - P) + 1, valid & (mode > 0), 0.)
    cr = -(half_an * b)
    rr, ri = _complex_multiply(cr, ci, minusr, minusi)
    real = tl.where(mode > 0, real + rr, real)
    imag = tl.where(mode > 0, imag + ri, imag)
    imag = tl.where(mode == 0, 0., imag)
    tl.store(OUT + 2 * index, real, valid)
    tl.store(OUT + 2 * index + 1, imag, valid)


def reference(s: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor,
              vel: torch.Tensor, e0: torch.Tensor, e1: torch.Tensor,
              om: torch.Tensor, an: torch.Tensor, zeta: float) -> torch.Tensor:
    out = -vel[0] * dx - vel[1] * dy
    a = e1 + zeta * s[1].imag
    b = -e0 - zeta * s[1].real
    out = out + 1j * an * .5 * om * s
    out[:-1] = out[:-1] + .5j * an[:-1] * (a - 1j * b) * s[1:]
    out[1:] = out[1:] + .5j * an[1:] * (a + 1j * b) * s[:-1]
    out[0] = out[0].real.to(out.dtype)
    return out


def fused(s, dx, dy, vel, e0, e1, om, an, zeta):
    assert s.is_cuda and s.dtype == dx.dtype == dy.dtype == torch.complex64
    assert all(x.is_contiguous() for x in [s, dx, dy, vel, e0, e1, om, an])
    assert all(x.dtype == torch.float32 for x in [vel, e0, e1, om, an])
    out = torch.empty_like(s)
    modes, nx, ny = s.shape
    _pointwise[(triton.cdiv(modes * nx * ny, 256),)](
        torch.view_as_real(s), torch.view_as_real(dx), torch.view_as_real(dy),
        vel, e0, e1, om, an, torch.view_as_real(out), float(zeta),
        P=nx * ny, M=modes, BLOCK=256, num_warps=4, enable_fp_fusion=False)
    return out
