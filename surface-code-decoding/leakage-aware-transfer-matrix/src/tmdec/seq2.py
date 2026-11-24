"""General exact transfer decoder with per-shot priors (frontier schedule).

Handles arbitrary two-layer patterns (a, b, L), including patterns touching the same stabilizer in both
layers. State axes: residual a_i (layer t) and pending b_i (layer t+1); b-axes are opened lazily and
a-axes closed (residual must be 0) as soon as every pattern touching them has been applied.
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp


def _bits(x):
    return [i for i in range(int(x).bit_length()) if (int(x) >> i) & 1]


def build_schedule(n, patterns):
    P = len(patterns)
    applied = [False] * P
    is_tl = lambda pid: patterns[pid][0] == patterns[pid][1] and len(_bits(patterns[pid][0])) == 1 and not patterns[pid][2]
    A, Bo, ops, peak = set(range(n)), set(), [], n
    while A:
        best = None
        for i in sorted(A):
            pats = [pid for pid in range(P) if not applied[pid] and (patterns[pid][0] >> i) & 1]
            conv = (i not in Bo) and all(is_tl(pid) for pid in pats if (patterns[pid][1] >> i) & 1)
            need = set()
            for pid in pats:
                if conv and is_tl(pid):
                    continue
                need |= set(_bits(patterns[pid][1])) - Bo
            if best is None or len(need) < best[0]:
                best = (len(need), i, pats, need, conv)
        _, i, pats, need, conv = best
        for j in sorted(need):
            ops.append(('open', j)); Bo.add(j)
        peak = max(peak, len(A) + len(Bo))
        tl = -1
        for pid in pats:
            applied[pid] = True
            if conv and is_tl(pid):
                tl = pid
            else:
                ops.append(('mix', pid))
        if conv:
            ops.append(('conv', tl, i)); Bo.add(i)
        else:
            ops.append(('close', i))
        A.remove(i)
    for pid in range(P):
        if not applied[pid]:
            for j in sorted(set(_bits(patterns[pid][1])) - Bo):
                ops.append(('open', j)); Bo.add(j)
            ops.append(('mix', pid)); applied[pid] = True
    for j in sorted(set(range(n)) - Bo):
        ops.append(('open', j)); Bo.add(j)
    return ops, peak


def make_forward(n, patterns, has_L=True, remat=True):
    """Returns f(sig[B,S] int32, p[S,Bp,P]) -> (logit[B], loglik[B]); Bp in {1, B}."""
    patterns = [tuple(int(x) for x in q) for q in patterns]
    ops, _ = build_schedule(n, patterns)
    N = 2 ** n
    nl = 2 if has_L else 1

    def slab(v, p, s):
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        v = v.reshape((B, nl) + (2,) * n)
        axes = [('a', i) for i in range(n - 1, -1, -1)]
        for op in ops:
            if op[0] == 'open':
                v = jnp.stack([v, jnp.zeros_like(v)], axis=-1); axes.append(('b', op[1]))
            elif op[0] == 'mix':
                a, b, L = patterns[op[1]]
                fl = [2 + axes.index(('a', j)) for j in _bits(a)] + [2 + axes.index(('b', j)) for j in _bits(b)]
                if L and has_L:
                    fl.append(1)
                if fl:
                    pk = p[:, op[1]].reshape((-1,) + (1,) * (v.ndim - 1))
                    v = v + pk * (jnp.flip(v, fl) - v)
            elif op[0] == 'close':
                pos = axes.index(('a', op[1]))
                v = jnp.take(v, 0, axis=2 + pos); axes.pop(pos)
            else:
                _, pid, i = op
                pos = axes.index(('a', i))
                sh = [1] * v.ndim; sh[2 + pos] = 2
                if pid >= 0:
                    pk = p[:, pid]
                    w = jnp.stack([1.0 - pk, pk], axis=-1).reshape([-1] + sh[1:])
                else:
                    w = jnp.array([1.0, 0.0], v.dtype).reshape(sh)
                v = v * w; axes[pos] = ('b', i)
        perm = [0, 1] + [2 + axes.index(('b', i)) for i in range(n - 1, -1, -1)]
        v = jnp.transpose(v, perm).reshape(B, nl * N)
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

    forward.slab = slab
    return forward


def make_forward_leak(n, patterns, Z, has_L=True, remat=True):
    """Exact decoder with an extra hidden Markov 'leak' variable z in 0..Z-1 (0 = none) shared by the slab.
    Returns f(sig[B,S], p[S,Z,P], A[Z,Z], pi0[Z]) -> (logit[B], loglik[B]); p = pattern prob per leak state,
    A = transition matrix applied between slabs (rows sum to 1), pi0 = initial distribution."""
    patterns = [tuple(int(x) for x in q) for q in patterns]
    ops, _ = build_schedule(n, patterns)
    N = 2 ** n
    nl = 2 if has_L else 1

    def slab(v, p, s):
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, Z * nl, N), jnp.broadcast_to(idx[:, None, :], (B, Z * nl, N)), axis=2)
        v = v.reshape((B, Z, nl) + (2,) * n)
        axes = [('a', i) for i in range(n - 1, -1, -1)]
        for op in ops:
            if op[0] == 'open':
                v = jnp.stack([v, jnp.zeros_like(v)], axis=-1); axes.append(('b', op[1]))
            elif op[0] == 'mix':
                a, b, L = patterns[op[1]]
                fl = [3 + axes.index(('a', j)) for j in _bits(a)] + [3 + axes.index(('b', j)) for j in _bits(b)]
                if L and has_L:
                    fl.append(2)
                if fl:
                    pk = p[:, op[1]].reshape((1, Z) + (1,) * (v.ndim - 2))
                    v = v + pk * (jnp.flip(v, fl) - v)
            elif op[0] == 'close':
                pos = axes.index(('a', op[1]))
                v = jnp.take(v, 0, axis=3 + pos); axes.pop(pos)
            else:
                _, pid, i = op
                pos = axes.index(('a', i))
                sh = [1] * v.ndim; sh[3 + pos] = 2
                if pid >= 0:
                    sh[1] = Z
                    pk = p[:, pid]
                    w = jnp.stack([1.0 - pk, pk], axis=-1).reshape(sh)       # [1,Z,1,..,2,..]
                else:
                    w = jnp.array([1.0, 0.0], v.dtype).reshape(sh)
                v = v * w; axes[pos] = ('b', i)
        perm = [0, 1, 2] + [3 + axes.index(('b', i)) for i in range(n - 1, -1, -1)]
        v = jnp.transpose(v, perm).reshape(B, Z, nl * N)
        z = v.sum(axis=(1, 2), keepdims=True) + 1e-37
        return v / z, jnp.log(z[:, 0, 0])

    body = jax.checkpoint(slab) if remat else slab

    def forward(sig, p, A, pi0):
        B = sig.shape[0]
        v0 = jnp.zeros((B, Z, nl * N), p.dtype).at[:, :, 0].set(jnp.broadcast_to(pi0[None, :], (B, Z)))

        def step(carry, inp):
            v, ll = carry
            v, dz = body(v, inp[0], inp[1])
            v = jnp.einsum('bzx,zy->byx', v, A)
            return (v, ll + dz), None

        (v, ll), _ = jax.lax.scan(step, (v0, jnp.zeros(B, p.dtype)), (p, sig.T))
        p0 = v[:, :, 0].sum(1)
        if has_L:
            p1 = v[:, :, N].sum(1)
            return jnp.log(p1 + 1e-37) - jnp.log(p0 + 1e-37), ll + jnp.log(p0 + p1 + 1e-37)
        return jnp.zeros(B, p.dtype), ll + jnp.log(p0 + 1e-37)

    return forward
