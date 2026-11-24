"""Turbo-1: exact off-basis posterior marginals -> per-shot priors for the exact on-basis decoder."""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp


def make_turbo(f_on, f_off, S, Pon, Poff, slab, pon, poff, use_off=True):
    """slab/pon/poff: int arrays [K] (pattern ids, -1 if the mechanism has no part in that basis).
    Returns fn(theta[K], sig_on[B,S], sig_off[B,S], theta_off=None, gamma=1.0) -> (logit[B], loglik_on[B], logLam)."""
    slab, pon, poff = np.asarray(slab), np.asarray(pon), np.asarray(poff)
    m_off = np.nonzero(poff >= 0)[0]; seg_off = slab[m_off] * Poff + poff[m_off]
    m_ono = np.nonzero((pon >= 0) & (poff < 0))[0]; seg_ono = slab[m_ono] * Pon + pon[m_ono]
    m_x = np.nonzero((pon >= 0) & (poff >= 0))[0]
    seg_x_on = slab[m_x] * Pon + pon[m_x]; seg_x_off = slab[m_x] * Poff + poff[m_x]
    m_onall = np.nonzero(pon >= 0)[0]; seg_onall = slab[m_onall] * Pon + pon[m_onall]

    def fn(theta, sig_on, sig_off, theta_off=None, gamma=1.0):
        """theta: [K] or [Bp, K] (Bp in {1, B}) prior logits; theta_off: same convention (defaults to theta)."""
        B = sig_on.shape[0]
        theta = jnp.minimum(jnp.atleast_2d(theta), -0.02)       # priors stay below 1/2
        p = jax.nn.sigmoid(theta)
        if not use_off:
            lxon = jax.ops.segment_sum(jnp.log1p(-2 * p[:, m_onall]).T, seg_onall, S * Pon)      # [S*Pon,Bp]
            lg, ll = f_on(sig_on, (0.5 * (1 - jnp.exp(lxon))).reshape(S, Pon, -1).transpose(0, 2, 1))
            return lg, ll, None
        tho = theta if theta_off is None else jnp.minimum(jnp.atleast_2d(theta_off), -0.02)
        lxo = jnp.log1p(-2 * jax.nn.sigmoid(tho))                                             # [Bq,K]
        lxoff = jax.ops.segment_sum(lxo[:, m_off].T, seg_off, S * Poff)                        # [S*Poff,Bq]
        p_off = jnp.clip(0.5 * (1 - jnp.exp(lxoff)), 1e-12, 0.5)
        th_off = (jnp.log(p_off) - jnp.log1p(-p_off)).reshape(S, Poff, -1).transpose(0, 2, 1)   # [S,Bq,Poff]
        th_b = jnp.broadcast_to(th_off, (S, B, Poff))
        g = jax.grad(lambda t: f_off(sig_off, jax.nn.sigmoid(t))[1].sum())(th_b)               # q - p
        q = jnp.clip(jax.nn.sigmoid(th_b) + g, 1e-7, 1 - 1e-7)
        logLam = (jnp.log(q) - jnp.log1p(-q)) - th_b
        logLam = jnp.transpose(logLam, (1, 0, 2)).reshape(B, S * Poff)
        Lam = jnp.exp(logLam[:, seg_x_off])                                                   # [B,Kx]
        p_rest = 0.5 * (1 - jnp.exp(lxoff[seg_x_off].T - lxo[:, m_x]))                         # [Bq,Kx]
        logLR = jnp.log(Lam * (1 - p_rest) + p_rest) - jnp.log(Lam * p_rest + 1 - p_rest)
        px = jax.nn.sigmoid(theta[:, m_x] + gamma * logLR)
        x = 1 - 2 * px
        la = jnp.log(jnp.abs(x) + 1e-30); ng = (x < 0).astype(x.dtype)
        la_s = jax.ops.segment_sum(la.T, seg_x_on, S * Pon)                                    # [S*Pon,B]
        ng_s = jax.ops.segment_sum(ng.T, seg_x_on, S * Pon)
        lxon0 = jax.ops.segment_sum(jnp.log1p(-2 * p[:, m_ono]).T, seg_ono, S * Pon)           # [S*Pon,Bp]
        xs = jnp.exp(la_s + lxon0) * (1 - 2 * jnp.mod(ng_s, 2.0))
        p_on = (0.5 * (1 - xs)).reshape(S, Pon, B).transpose(0, 2, 1)
        lg, ll = f_on(sig_on, p_on)
        return lg, ll, logLam

    return fn
