"""Exact single-basis transfer decoder with per-shot priors: in-place sequential mechanism application.

State v[B, L, bit n-1..bit 0] over (layer residual syndrome, logical). Within a slab each merged pattern
(a, b, L) is one mixture-shift op v <- (1-p) v + p flip(v); time-like patterns (a_i, b_i) are diagonal
"conversions" of bit i from residual a_i to pending s'_i. Requires an elimination order of the bits
(b-bits converted before a-bits for every spanning pattern) -- true for single-basis sub-DEMs here.
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp


def popcount(x):
    return bin(int(x)).count('1')


def build_schedule(n, patterns):
    """patterns: list of (a, b, L). Returns list of ops ('mix', pid, bits, L) / ('conv', pid|-1, bit)."""
    TL = {}
    for pid, (a, b, L) in enumerate(patterns):
        if a & b:
            if a == b and popcount(a) == 1 and not L:
                TL[a.bit_length() - 1] = pid
            else:
                raise ValueError(f'self-conflicting pattern {a:b} {b:b} {L}')
    before = {i: set() for i in range(n)}       # before[i] = bits that must be converted before i
    for (a, b, L) in patterns:
        if a & b:
            continue
        for i in range(n):
            if (a >> i) & 1:
                for j in range(n):
                    if (b >> j) & 1:
                        before[i].add(j)
    order, rem = [], set(range(n))
    while rem:
        free = sorted(i for i in rem if not (before[i] & rem))
        if not free:
            raise ValueError('cyclic elimination constraints')
        order += free
        rem -= set(free)
    applied = set(TL.values())
    ops = []
    for i in order:
        for pid, (a, b, L) in enumerate(patterns):
            if pid not in applied and (a >> i) & 1:
                ops.append(('mix', pid, a | b, L)); applied.add(pid)
        ops.append(('conv', TL.get(i, -1), i))
    for pid, (a, b, L) in enumerate(patterns):
        if pid not in applied:
            ops.append(('mix', pid, a | b, L)); applied.add(pid)
    return ops


def make_forward(n, patterns, has_L=True, remat=True):
    """Returns f(sig[B,S] int32, p[S,Bp,P]) -> (logit[B], loglik[B]); Bp in {1, B}."""
    ops = build_schedule(n, patterns)
    N = 2 ** n
    nl = 2 if has_L else 1
    shape = (nl,) + (2,) * n
    ax_bit = lambda i: 2 + (n - 1 - i)

    def slab(v, p, s):
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        v = v.reshape((B,) + shape)
        ones = (1,) * (n + 1)
        for op in ops:
            if op[0] == 'mix':
                _, pid, bits, L = op
                axes = [ax_bit(i) for i in range(n) if (bits >> i) & 1]
                if L and has_L:
                    axes.append(1)
                pk = p[:, pid].reshape((-1,) + ones)
                if axes:
                    v = v + pk * (jnp.flip(v, axes) - v)
            else:
                _, pid, i = op
                sh = [1] * (n + 2); sh[ax_bit(i)] = 2
                if pid >= 0:
                    pk = p[:, pid]
                    w = jnp.stack([1.0 - pk, pk], axis=-1).reshape([-1] + sh[1:])
                else:
                    w = jnp.array([1.0, 0.0], v.dtype).reshape(sh)
                v = v * w
        v = v.reshape(B, nl * N)
        z = v.sum(axis=1, keepdims=True) + 1e-37
        return v / z, jnp.log(z[:, 0])

    body = jax.checkpoint(slab) if remat else slab

    def forward(sig, p):
        B = sig.shape[0]
        v0 = jnp.zeros((B, nl * N), p.dtype).at[:, 0].set(1.0)

        def step(carry, inp):
            v, ll = carry
            v, dz = body(v, inp[0], inp[1])
            return (v, ll + dz), None

        (v, ll), _ = jax.lax.scan(step, (v0, jnp.zeros(B, p.dtype)), (p, sig.T))
        p0 = v[:, 0]
        if has_L:
            p1 = v[:, N]
            return jnp.log(p1 + 1e-37) - jnp.log(p0 + 1e-37), ll + jnp.log(p0 + p1 + 1e-37)
        return jnp.zeros(B, p.dtype), ll + jnp.log(p0 + 1e-37)

    return forward
