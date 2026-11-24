import torch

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
