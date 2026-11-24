"""Leak-HMM features: a 2-state hidden Markov chain per data qubit over detector layers.

While a data qubit is "hot" (leaked), the stabilizers touching it fire almost at random. The smoothed
posterior rho[B,T,Q] is turned into per-mechanism features that modulate DEM priors per shot.
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp

NEI = ((1, 0), (-1, 0), (0, 1), (0, -1))


def data_coords(spatial):
    """Data-qubit coordinates of the patch, derived from ancilla coordinates (positions touching >=2 ancillas,
    plus corner positions touching exactly one weight-2... not needed: every data qubit touches >=2)."""
    cnt = {}
    for (x, y) in spatial:
        for dx, dy in NEI:
            cnt[(x + dx, y + dy)] = cnt.get((x + dx, y + dy), 0) + 1
    anc = set(tuple(c) for c in spatial)
    return sorted(q for q, c in cnt.items() if c >= 2 and q not in anc)


def adjacency(spatial, data):
    slot = {tuple(c): i for i, c in enumerate(spatial)}
    A = np.zeros((len(data), len(spatial)), np.float32)
    for qi, (x, y) in enumerate(data):
        for dx, dy in NEI:
            if (x + dx, y + dy) in slot:
                A[qi, slot[(x + dx, y + dy)]] = 1
    return A


def set_qmats(sets, Adj):
    """Row-normalised [U,Q] matrices: data qubits touching ALL stabilizers of a set / ANY of them."""
    U, Q = len(sets), Adj.shape[0]
    C = np.zeros((U, Q), np.float32); N = np.zeros((U, Q), np.float32)
    for u, st in enumerate(sets):
        st = list(st)
        if not st:
            continue
        m = Adj[:, st]
        C[u] = m.min(1); N[u] = m.max(1)
    C /= np.maximum(C.sum(1, keepdims=True), 1); N /= np.maximum(N.sum(1, keepdims=True), 1)
    return C, N


def init_params(Adj, mean_rate, g=0.004, d=0.15, pl=0.5):
    Q = Adj.shape[0]
    p = np.clip(np.asarray(mean_rate, np.float64), 0.02, 0.45)
    return dict(alpha=(np.log(pl / p)[None, :] * Adj).astype(np.float32),
                beta=(np.log((1 - pl) / (1 - p))[None, :] * Adj).astype(np.float32),
                lg=np.full(Q, np.log(g / (1 - g)), np.float32), ld=np.full(Q, np.log(d / (1 - d)), np.float32))


def posterior(hp, ev, valid, Adj, causal=False):
    """ev [B,T,S] float (0/1), valid [T,S] -> rho [B,T,Q] smoothed leak probability.
    causal=True: returns instead (pred1, pred2) [B,T,Q]: P(hot at layer t | events of layers < t) and the
    one-step-further prediction for layer t+1 (valid generative features for mechanisms of slab t)."""
    ls = jax.nn.log_sigmoid
    al, be = hp['alpha'] * Adj, hp['beta'] * Adj
    e1 = ev * valid[None]; e0 = (1 - ev) * valid[None]
    ell = jnp.einsum('bts,qs->tbq', e1, al) + jnp.einsum('bts,qs->tbq', e0, be)          # [T,B,Q]
    lg, ld = hp['lg'][None, :], hp['ld'][None, :]
    log_g, log_1g, log_d, log_1d = ls(lg), ls(-lg), ls(ld), ls(-ld)

    def fstep(lo, e):
        lp1 = jnp.logaddexp(ls(lo) + log_1d, ls(-lo) + log_g)
        lp0 = jnp.logaddexp(ls(lo) + log_d, ls(-lo) + log_1g)
        return lp1 - lp0 + e, (lp1 - lp0 + e, lp1 - lp0)

    _, (lf, lpred) = jax.lax.scan(fstep, jnp.full(ell.shape[1:], -30.0, ell.dtype), ell)
    if causal:
        p1 = jax.nn.sigmoid(lpred)
        p2 = p1 * jnp.exp(log_1d) + (1 - p1) * jnp.exp(log_g)
        return jnp.transpose(p1, (1, 0, 2)), jnp.transpose(p2, (1, 0, 2))

    def bstep(lb, e):
        x = e + lb
        out = jnp.logaddexp(log_1d + x, log_d) - jnp.logaddexp(log_g + x, log_1g)
        return out, lb

    _, lb = jax.lax.scan(bstep, jnp.zeros(ell.shape[1:], ell.dtype), ell, reverse=True)
    return jnp.transpose(jax.nn.sigmoid(lf + lb), (1, 0, 2))


def mech_feats(rho, C, N, slab_k, u_k, rho2=None, tmax=None):
    """rho [B,T,Q] -> F [B,K,5] = (common t0, common t0+1, product, any t0, any t0+1).
    With rho2 (causal mode) the 't0+1' entries are read from rho2 at t0 instead of rho at t0+1."""
    T = rho.shape[1]
    rc = jnp.einsum('btq,uq->btu', rho, C); rn = jnp.einsum('btq,uq->btu', rho, N)
    if rho2 is None:
        t1 = jnp.minimum(slab_k + 1, T - 1 if tmax is None else tmax)   # tmax: last real layer when rho is padded
        c0, c1, n1 = rc[:, slab_k, u_k], rc[:, t1, u_k], rn[:, t1, u_k]
    else:
        rc2 = jnp.einsum('btq,uq->btu', rho2, C); rn2 = jnp.einsum('btq,uq->btu', rho2, N)
        c0, c1, n1 = rc[:, slab_k, u_k], rc2[:, slab_k, u_k], rn2[:, slab_k, u_k]
    return jnp.stack([c0, c1, c0 * c1, rn[:, slab_k, u_k], n1], axis=-1)
