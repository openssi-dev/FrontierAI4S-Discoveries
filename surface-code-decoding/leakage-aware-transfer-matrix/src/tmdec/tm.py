"""Differentiable exact maximum-likelihood decoding by transfer matrices (JAX)."""
from __future__ import annotations
import jax, jax.numpy as jnp


def _fwht_raw(x, nbits):
    shape = x.shape
    x = x.reshape(shape[:-1] + (2,) * nbits)
    base = len(shape) - 1
    for i in range(nbits):
        a, b = jnp.split(x, 2, axis=base + i)
        x = jnp.concatenate([a + b, a - b], axis=base + i)
    return x.reshape(shape)


_FW = {}
def fwht(x, nbits):
    if nbits not in _FW:
        @jax.custom_vjp
        def f(x):
            return _fwht_raw(x, nbits)
        f.defvjp(lambda x: (_fwht_raw(x, nbits), None), lambda _, g: (_fwht_raw(g, nbits),))
        _FW[nbits] = f
    return _FW[nbits](x)


def build_T(logq, slab_idx, mask, nslab, n):
    """logq [K]=log(1-2p); mask bits (a: n | s': n | l: 1). T [nslab, 2N, 2N], row=a+N*Lin, col=s'+N*Lout."""
    nb = 2 * n + 1
    N = 2 ** n
    c = jnp.zeros((nslab, 2 ** nb), logq.dtype).at[slab_idx, mask].add(logq)
    logm = 0.5 * (c.sum(-1, keepdims=True) - fwht(c, nb))
    M = fwht(jnp.exp(logm), nb) * (0.5 ** nb)
    M = jnp.maximum(M, 0.0).reshape(nslab, 2, N, N)
    M0 = jnp.swapaxes(M[:, 0], 1, 2)
    M1 = jnp.swapaxes(M[:, 1], 1, 2)
    return jnp.concatenate([jnp.concatenate([M0, M1], axis=2), jnp.concatenate([M1, M0], axis=2)], axis=1)


def step(v, T, s, n):
    """One layer: v [B, 2N] (state over layer syndrome x logical), T [2N, 2N], s int32 [B]."""
    N = 2 ** n
    B = v.shape[0]
    perm = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
    v2 = jnp.take_along_axis(v.reshape(B, 2, N), jnp.broadcast_to(perm[:, None, :], (B, 2, N)), axis=2)
    v = v2.reshape(B, 2 * N) @ T
    z = v.sum(axis=1, keepdims=True) + 1e-37
    return v / z, jnp.log(z[:, 0])


def init_state(B, n, dtype=jnp.float32):
    return jnp.zeros((B, 2 * 2 ** n), dtype).at[:, 0].set(1.0)


def final_logit(v, n):
    N = 2 ** n
    p0, p1 = v[:, 0], v[:, N]
    return jnp.log(p1 + 1e-37) - jnp.log(p0 + 1e-37), jnp.log(p0 + p1 + 1e-37)


def forward(Ts, sig, n):
    """Ts [R+1, 2N, 2N]; sig int32 [B, R+1]. Returns (logit(L=1), loglik of syndrome)."""
    B = sig.shape[0]

    def body(carry, inp):
        v, ll = carry
        v, dz = step(v, inp[0], inp[1], n)
        return (v, ll + dz), None

    (v, ll), _ = jax.lax.scan(body, (init_state(B, n, Ts.dtype), jnp.zeros(B, Ts.dtype)), (Ts, sig.T))
    lg, dl = final_logit(v, n)
    return lg, ll + dl
