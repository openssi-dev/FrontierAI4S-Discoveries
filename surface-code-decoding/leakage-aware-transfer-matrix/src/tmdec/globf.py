"""Shot-level 'burst' features: whole-shot event-count excess (global and per stabilizer set).

During high-energy impact bursts the error rates of a whole shot are elevated (strongest near a hot spot).
Features per mechanism k: (zg, sigmoid(kappa*(zg - tau)), zu_k) where zg is the z-score of the shot's total
event count and zu_k the mean z-score of the event counts of the stabilizers in the mechanism's footprint.
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp


def stats(ev, valid):
    """ev [N,T,S] (0/1) -> dict of reference statistics (from training shots)."""
    ev = np.asarray(ev, np.float64)
    ni = ev.sum(1); n = ni.sum(1)
    return dict(gmu=np.float32(n.mean()), gsd=np.float32(n.std() + 1e-6),
                gmui=ni.mean(0).astype(np.float32), gsdi=(ni.std(0) + 1e-6).astype(np.float32))


def set_mat(sets, S):
    U = np.zeros((len(sets), S), np.float32)
    for u, st in enumerate(sets):
        for i in st:
            U[u, i] = 1.0 / len(st)
    return U


def mech_feats(ev, st, U, u_k, kappa, tau, zscale=0.25):
    ni = ev.sum(1)                                            # [B,S]
    zg = (ni.sum(1) - st['gmu']) / st['gsd']                  # [B]
    zi = (ni - st['gmui'][None]) / st['gsdi'][None]
    zu = (zi @ U.T)[:, u_k]                                   # [B,K]
    K = u_k.shape[0]
    g = jnp.broadcast_to(zg[:, None], (zg.shape[0], K))
    return jnp.stack([zscale * g, jax.nn.sigmoid(kappa * (g - tau)), zscale * zu], axis=-1)
