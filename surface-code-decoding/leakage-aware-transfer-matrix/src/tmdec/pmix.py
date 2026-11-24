"""Pivot-mixture turbo: exact off-basis chain -> per-slab mixture of conditional product forms -> exact on-basis chain.

Turbo-1 feeds the on-basis decoder independent posterior marginals of the cross mechanisms.  Here, per shot and
per slab, the `npiv` most uncertain off-pattern groups (tree-structured choice) are conditioned on: for each
outcome the exact conditional marginals of all other groups are recomputed from the two-sided off-chain messages,
and a group conditioned to "odd" contributes exactly one of its members (token states).  The slab transfer of
the on-basis chain becomes the posterior-weighted mixture over the 2^npiv outcomes.  npiv = 0 is turbo-1.
"""
from __future__ import annotations
import itertools
import numpy as np
import jax, jax.numpy as jnp
from . import seq


def _plain_slab(n, patterns, has_L):
    ops = seq.build_schedule(n, patterns)
    N = 2 ** n; nl = 2 if has_L else 1
    shape = (nl,) + (2,) * n
    ax_bit = lambda i: 2 + (n - 1 - i)

    def slab(v, p, s):
        """v [B, nl*N] (state before the syndrome shift), p [Bp, P], s [B] -> unnormalised [B, nl*N]."""
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        v = v.reshape((B,) + shape)
        ones = (1,) * (n + 1)
        for op in ops:
            if op[0] == 'mix':
                _, pid, bits, L = op
                axes = [ax_bit(i) for i in range(n) if (bits >> i) & 1]
                if L and has_L: axes.append(1)
                pk = p[:, pid].reshape((-1,) + ones)
                if axes: v = v + pk * (jnp.flip(v, axes) - v)
            else:
                _, pid, i = op
                sh = [1] * (n + 2); sh[ax_bit(i)] = 2
                if pid >= 0:
                    pk = p[:, pid]
                    w = jnp.stack([1.0 - pk, pk], axis=-1).reshape([-1] + sh[1:])
                else:
                    w = jnp.array([1.0, 0.0], v.dtype).reshape(sh)
                v = v * w
        return v.reshape(B, nl * N)

    return slab


def _token_slab(n, patterns, npiv):
    """On-basis slab acting on all leaf/token states at once."""
    ops = seq.build_schedule(n, patterns)
    N = 2 ** n; nl = 2
    states = []
    for f in range(2 ** npiv):
        ones = [l for l in range(npiv) if (f >> l) & 1]
        for k in range(len(ones) + 1):
            for U in itertools.combinations(ones, k):
                states.append((f, sum(1 << l for l in U)))
    index = {st: i for i, st in enumerate(states)}; Tt = len(states)
    leaf_of = np.array([f for f, U in states], np.int32)
    init = np.array([U == 0 for f, U in states], np.float32)
    final = np.array([index[(f, f)] for f in range(2 ** npiv)], np.int32)
    src = [np.array([index[(f, U & ~(1 << l))] for f, U in states], np.int32) for l in range(npiv)]
    has = [np.array([(U >> l) & 1 for f, U in states], np.float32) for l in range(npiv)]
    ax_bit = lambda i: 3 + (n - 1 - i)

    def slab(v, p, ctok, cnone, s):
        """v [B, nl*N]; p [B, NL, P]; ctok [B, NL, npiv, P]; cnone [B, NL, npiv]; s [B] -> [B, NL, nl*N] unnormalised."""
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        V = (v[:, None] * init[None, :, None, None]).reshape((B, Tt, nl) + (2,) * n)
        ex = lambda a: a.reshape((B, Tt) + (1,) * (n + 1))
        pS = p[:, leaf_of]
        CS = [ctok[:, leaf_of, l] * has[l][None, :, None] for l in range(npiv)]
        for l in range(npiv):
            V = V + ex(cnone[:, leaf_of, l] * has[l][None]) * V[:, src[l]]

        def split(V, pid):
            P_, O_ = V, None
            for l in range(npiv):
                c = ex(CS[l][:, :, pid])
                if O_ is None:
                    O_ = c * P_[:, src[l]]
                else:
                    P_, O_ = P_ + c * O_[:, src[l]], O_ + c * P_[:, src[l]]
            return P_, O_

        for op in ops:
            if op[0] == 'mix':
                _, pid, bits, L = op
                axes = [ax_bit(i) for i in range(n) if (bits >> i) & 1]
                if L: axes.append(2)
                if not axes: continue
                pk = ex(pS[:, :, pid])
                P_, O_ = split(V, pid)
                if O_ is None:
                    V = V + pk * (jnp.flip(V, axes) - V)
                else:
                    V = ((1 - pk) * P_ + pk * O_) + jnp.flip(pk * P_ + (1 - pk) * O_, axes)
            else:
                _, pid, i = op
                sh = [1] * (n + 3); sh[ax_bit(i)] = 2
                if pid >= 0:
                    pk = pS[:, :, pid]
                    w0 = jnp.stack([1.0 - pk, pk], axis=-1).reshape([B, Tt] + sh[2:])
                    P_, O_ = split(V, pid)
                    V = P_ * w0
                    if O_ is not None:
                        V = V + O_ * jnp.stack([pk, 1.0 - pk], axis=-1).reshape([B, Tt] + sh[2:])
                else:
                    V = V * jnp.array([1.0, 0.0], V.dtype).reshape(sh)
        return V.reshape(B, Tt, nl * N)[:, final]

    return slab


EMIT = 'cat4'       # how the token slabs write into a token slice: 'cat4'/'cat' (stack), 'pad' (lax.pad + add), 'at' (scatter-add)


def _token_slab2(n, patterns, npiv):
    """Same linear map as _token_slab with a cheaper layout: the token states form npiv axes of size 3 (pivot even /
    odd with its member not yet applied / odd with its member applied), so applying the member of pivot l on a
    pattern is a flip of one slice added into another slice; the plain mechanism ops act on all states at once."""
    ops = seq.build_schedule(n, patterns)
    N = 2 ** n; nl = 2
    grid = np.indices((3,) * npiv).reshape(npiv, -1).T if npiv else np.zeros((1, 0), np.int64)   # [Tt, npiv] digits
    Tt = len(grid)
    leaf = (grid >= 1).astype(np.int64) @ (1 << np.arange(npiv)) if npiv else np.zeros(1, np.int64)
    leaf_grid = leaf.reshape((3,) * npiv).astype(np.int32)
    init = (grid != 2).all(1).astype(np.float32).reshape((3,) * npiv)
    w3 = 3 ** (npiv - 1 - np.arange(npiv))
    final = np.array([int(sum(2 * ((f >> l) & 1) * w3[l] for l in range(npiv))) for f in range(2 ** npiv)], np.int32)
    lg = [np.take(leaf_grid, 1, axis=l) for l in range(npiv)]            # leaf of the source states of pivot l
    ax_bit = lambda i: 2 + npiv + (n - 1 - i)
    sl = lambda l, k: (slice(None),) * (1 + l) + (k,)
    tail = (1,) * (n + 1)

    def put2(V, l, upd):
        """V with upd added into the 'applied' slice of pivot axis l."""
        if EMIT == 'at':
            return V.at[sl(l, 2)].add(upd)
        if EMIT in ('cat', 'cat4'):
            return jnp.stack([V[sl(l, 0)], V[sl(l, 1)], V[sl(l, 2)] + upd], axis=1 + l)
        cfg = [(0, 0, 0)] * V.ndim; cfg[1 + l] = (2, 0, 0)
        return V + jax.lax.pad(jnp.expand_dims(upd, 1 + l), jnp.zeros((), upd.dtype), cfg)

    def slab(v, p, ctok, cnone, s):
        """v [B, nl*N]; p [B, NL, P]; ctok [B, NL, npiv, P]; cnone [B, NL, npiv]; s [B] -> [B, NL, nl*N] unnormalised."""
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        V = v.reshape((B,) + (1,) * npiv + (nl,) + (2,) * n) * init.reshape((1,) + init.shape + tail)
        pS = p[:, leaf_grid]                                               # [B, 3.., P]
        coef = lambda l, pid: ctok[:, lg[l], l, pid].reshape((B,) + (3,) * (npiv - 1) + tail)
        for l in range(npiv):
            V = put2(V, l, cnone[:, lg[l], l].reshape((B,) + (3,) * (npiv - 1) + tail) * V[sl(l, 1)])
        for op in ops:
            if op[0] == 'mix':
                _, pid, bits, L = op
                axes = [ax_bit(i) for i in range(n) if (bits >> i) & 1]
                if L: axes.append(1 + npiv)
                if not axes: continue
                for l in range(npiv):
                    V = put2(V, l, coef(l, pid) * jnp.flip(V[sl(l, 1)], [a - 1 for a in axes]))
                pk = pS[..., pid].reshape((B,) + (3,) * npiv + tail)
                V = V + pk * (jnp.flip(V, axes) - V)
            else:
                _, pid, i = op
                sh = [1] * (n + 2 + npiv); sh[ax_bit(i)] = 2
                if pid >= 0:
                    pk = pS[..., pid]
                    w0 = jnp.stack([1.0 - pk, pk], axis=-1).reshape([B] + [3] * npiv + sh[1 + npiv:])
                    w1 = jnp.stack([pk, 1.0 - pk], axis=-1).reshape([B] + [3] * npiv + sh[1 + npiv:])
                    P_, O_ = V, None
                    for l in range(npiv):
                        c = coef(l, pid)
                        if O_ is None:
                            O_ = put2(jnp.zeros_like(V), l, c * V[sl(l, 1)])
                        else:
                            P_, O_ = put2(P_, l, c * O_[sl(l, 1)]), put2(O_, l, c * P_[sl(l, 1)])
                    V = P_ * w0
                    if O_ is not None:
                        V = V + O_ * w1
                else:
                    V = V * jnp.array([1.0, 0.0], V.dtype).reshape(sh)
        return V.reshape(B, Tt, nl * N)[:, final]

    return slab


def tree_paths(depth, kmax):
    """Leaves of the pivot tree: every node is split on one more pivot group until its path has `depth` pivots or
    `kmax` odd outcomes.  Paths are tuples of outcomes, sorted by (number of odd outcomes, depth-first order)."""
    out = []

    def rec(path):
        if len(path) == depth or sum(path) == kmax:
            out.append(path)
        else:
            rec(path + (0,)); rec(path + (1,))

    rec(())
    return sorted(out, key=lambda q: sum(q))


def _token_slab3(n, patterns, ntoks):
    """Token slab for leaves with different numbers of tokens (ntoks[f], non-decreasing).  Leaves with c tokens are
    held in one array with c axes of size 2 (member of that pivot group pending / applied)."""
    ops = seq.build_schedule(n, patterns)
    N = 2 ** n; nl = 2
    ntoks = [int(c) for c in ntoks]
    assert ntoks == sorted(ntoks)
    classes = [(c, ntoks.index(c), ntoks.index(c) + ntoks.count(c)) for c in sorted(set(ntoks))]
    tail = (1,) * (n + 1)

    def put1(V, l, upd):
        """V with upd added into the 'applied' half of token axis l."""
        if EMIT == 'at':
            return V.at[(slice(None),) * (2 + l) + (1,)].add(upd)
        if EMIT in ('cat', 'cat4'):
            return jnp.stack([V[(slice(None),) * (2 + l) + (0,)], V[(slice(None),) * (2 + l) + (1,)] + upd], axis=2 + l)
        cfg = [(0, 0, 0)] * V.ndim; cfg[2 + l] = (1, 0, 0)
        return V + jax.lax.pad(jnp.expand_dims(upd, 2 + l), jnp.zeros((), upd.dtype), cfg)

    def slab(v, p, ctok, cnone, s):
        """v [B, nl*N]; p [B, NL, P]; ctok [B, NL, K, P]; cnone [B, NL, K]; s [B] -> [B, NL, nl*N] unnormalised."""
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        outs = []
        for c, lo, hi in classes:
            nc = hi - lo
            pend = lambda l: (slice(None),) * (2 + l) + (0,)
            ax_bit = lambda i: 3 + c + (n - 1 - i)
            init = np.zeros((2,) * c, np.float32); init[(0,) * c] = 1.0
            V = v.reshape((B, 1) + (1,) * c + (nl,) + (2,) * n) * init.reshape((1, 1) + init.shape + tail)
            V = jnp.broadcast_to(V, (B, nc) + V.shape[2:])
            pc = p[:, lo:hi]
            cf = lambda l, pid: ctok[:, lo:hi, l, pid].reshape((B, nc) + (1,) * (c - 1) + tail)
            for l in range(c):
                V = put1(V, l, cnone[:, lo:hi, l].reshape((B, nc) + (1,) * (c - 1) + tail) * V[pend(l)])
            for op in ops:
                if op[0] == 'mix':
                    _, pid, bits, L = op
                    axes = [ax_bit(i) for i in range(n) if (bits >> i) & 1]
                    if L: axes.append(2 + c)
                    if not axes: continue
                    pk = pc[:, :, pid].reshape((B, nc) + (1,) * c + tail)
                    if EMIT == 'po' and c:
                        # even / odd number of token members applied on this pattern -> a single flip per op
                        P_, O_ = V, None
                        for l in range(c):
                            cc = cf(l, pid); z = (slice(None),) * (2 + l)
                            if O_ is None:
                                O_ = jnp.stack([jnp.zeros_like(V[pend(l)]), cc * V[pend(l)]], axis=2 + l)
                            else:
                                P_, O_ = (jnp.stack([P_[z + (0,)], P_[z + (1,)] + cc * O_[z + (0,)]], axis=2 + l),
                                          jnp.stack([O_[z + (0,)], O_[z + (1,)] + cc * P_[z + (0,)]], axis=2 + l))
                        V = ((1.0 - pk) * P_ + pk * O_) + jnp.flip(pk * P_ + (1.0 - pk) * O_, axes)
                        continue
                    if EMIT == 'cat4' and c == 2:
                        fl = lambda x: jnp.flip(x, [a - 2 for a in axes])
                        c0 = ctok[:, lo:hi, 0, pid].reshape((B, nc) + tail); c1 = ctok[:, lo:hi, 1, pid].reshape((B, nc) + tail)
                        pp, pa, ap, aa = V[:, :, 0, 0], V[:, :, 0, 1], V[:, :, 1, 0], V[:, :, 1, 1]
                        fpp = fl(pp)
                        V = jnp.stack([jnp.stack([pp, pa + c1 * fpp], axis=2),
                                       jnp.stack([ap + c0 * fpp, aa + c0 * c1 * pp + fl(c0 * pa + c1 * ap)], axis=2)], axis=2)
                        V = V + pk * (jnp.flip(V, axes) - V)
                        continue
                    for l in range(c):
                        V = put1(V, l, cf(l, pid) * jnp.flip(V[pend(l)], [a - 1 for a in axes]))
                    V = V + pk * (jnp.flip(V, axes) - V)
                else:
                    _, pid, i = op
                    sh = [1] * (n + 3 + c); sh[ax_bit(i)] = 2
                    if pid >= 0:
                        pk = pc[:, :, pid]
                        w0 = jnp.stack([1.0 - pk, pk], axis=-1).reshape([B, nc] + sh[2:])
                        w1 = jnp.stack([pk, 1.0 - pk], axis=-1).reshape([B, nc] + sh[2:])
                        P_, O_ = V, None
                        for l in range(c):
                            cc = cf(l, pid)
                            if O_ is None:
                                O_ = put1(jnp.zeros_like(V), l, cc * V[pend(l)])
                            else:
                                P_, O_ = put1(P_, l, cc * O_[pend(l)]), put1(O_, l, cc * P_[pend(l)])
                        V = P_ * w0
                        if O_ is not None:
                            V = V + O_ * w1
                    else:
                        V = V * jnp.array([1.0, 0.0], V.dtype).reshape(sh)
            outs.append(V[(slice(None), slice(None)) + (1,) * c].reshape(B, nc, nl * N))
        return outs[0] if len(outs) == 1 else jnp.concatenate(outs, 1)

    return slab


def tab_dims(S, slab, pon, poff):
    """(max off-pattern mechanisms per slab, max pure-on mechanisms per slab)."""
    slab, pon, poff = np.asarray(slab), np.asarray(pon), np.asarray(poff)
    mf = max(max(int(((slab == t) & (poff >= 0)).sum()) for t in range(S)), 1)
    mo = max(max(int(((slab == t) & (poff < 0) & (pon >= 0)).sum()) for t in range(S)), 1)
    return mf, mo


def build_tabs(S, slab, pon, poff, Poff, K=None, MF=None, MO=None, S_pad=None):
    """Per-slab mechanism tables (numpy).  K is the pad index (= length of the theta vector the tables index into),
    MF/MO the padded table widths; S_pad >= S appends inactive slabs (act False) that leave all chain states as is."""
    slab, pon, poff = np.asarray(slab), np.asarray(pon), np.asarray(poff)
    K = len(slab) if K is None else int(K)
    Sp = S if S_pad is None else int(S_pad)
    offm = [np.nonzero((slab == t) & (poff >= 0))[0] for t in range(S)]
    onom = [np.nonzero((slab == t) & (poff < 0) & (pon >= 0))[0] for t in range(S)]
    mf = max(max(len(x) for x in offm), 1); mo = max(max(len(x) for x in onom), 1)
    MF = mf if MF is None else int(MF); MO = mo if MO is None else int(MO)
    assert MF >= mf and MO >= mo and Sp >= S and K >= len(slab)
    Fk = np.full((Sp, MF), K, np.int32); Fg = np.zeros((Sp, MF), np.int32); Fx = np.zeros((Sp, MF), np.float32)
    Fp = np.zeros((Sp, MF), np.int32); Fv = np.zeros((Sp, MF), np.float32)
    Ok = np.full((Sp, MO), K, np.int32); Op = np.zeros((Sp, MO), np.int32); hasx = np.zeros((Sp, Poff), np.float32)
    for t in range(S):
        m = offm[t]; Fk[t, :len(m)] = m; Fg[t, :len(m)] = poff[m]; Fx[t, :len(m)] = pon[m] >= 0
        Fp[t, :len(m)] = np.maximum(pon[m], 0); Fv[t, :len(m)] = 1
        hasx[t, poff[m[pon[m] >= 0]]] = 1
        m = onom[t]; Ok[t, :len(m)] = m; Op[t, :len(m)] = pon[m]
    return (Fk, Fg, Fx, Fp, Fv, Ok, Op, hasx, np.arange(Sp) < S)


def make_pmix(n_on, onp, n_off, offp, S, slab, pon, poff, npiv=1):
    """Returns fn(theta[K] or [B,K], sig_on[B,S], sig_off[B,S], theta_off=None) -> (logit[B], loglik_on[B], aux)."""
    tabs = tuple(jnp.asarray(x) for x in build_tabs(S, slab, pon, poff, len(offp)))
    f = make_pmix_fn(n_on, onp, n_off, offp, npiv)
    return lambda theta, sig_on, sig_off, theta_off=None: f(theta, sig_on, sig_off, tabs, theta_off)


def pivot_score(pivq=0):
    """Pivot selection score Q(1-Q).  With pivq > 0 the score is quantized to 1/pivq so that (near-)ties, which are
    structural (two groups with complementary marginals), are resolved by the group index instead of by rounding
    noise: the result is then reproducible run to run."""
    if not pivq:
        return lambda Q: Q * (1 - Q)
    return lambda Q: jnp.floor(Q * (1 - Q) * float(pivq))


def make_pmix_fn(n_on, onp, n_off, offp, npiv=1, fast=False, tree=None, pivq=0):
    """Returns fn(theta[K] or [B,K], sig_on[B,S], sig_off[B,S], tabs, theta_off=None) -> (logit[B], loglik_on[B], aux);
    tabs = build_tabs(...) with pad index K.  All per-condition structure is in the arguments, so one compilation
    serves every condition with the same array shapes."""
    Pon, Poff = len(onp), len(offp)
    Non, Noff = 2 ** n_on, 2 ** n_off
    f_off = _plain_slab(n_off, offp, False)
    pscore = pivot_score(pivq)
    if tree is None:
        f_on = (_token_slab2 if fast else _token_slab)(n_on, onp, npiv)
    else:                                # tree = (depth, max odd outcomes per path); see tree_paths
        paths = tree_paths(int(tree[0]), int(tree[1])); KT = max(max(sum(q) for q in paths), 1)
        f_on = _token_slab3(n_on, onp, [sum(q) for q in paths]); npiv = 0
    NL = 2 ** npiv

    def fn(theta, sig_on, sig_off, tabs, theta_off=None):
        B = sig_on.shape[0]; ar = jnp.arange(B)
        theta = jnp.minimum(jnp.atleast_2d(theta), -0.02)
        K = theta.shape[1]; act = tabs[8]
        tho = theta if theta_off is None else jnp.minimum(jnp.atleast_2d(theta_off), -0.02)
        pad = lambda x: jnp.concatenate([jnp.broadcast_to(x, (B, K)), jnp.full((B, 1), -40.0, x.dtype)], 1)
        th1, tho1 = pad(theta), pad(tho)

        def group_logits(t_Fk, t_Fg):
            lxo = jnp.log1p(-2 * jax.nn.sigmoid(tho1[:, t_Fk]))                                  # [B,MF]
            lxg = jax.ops.segment_sum(lxo.T, t_Fg, Poff).T                                        # [B,Poff]
            pg = jnp.clip(0.5 * (1 - jnp.exp(lxg)), 1e-12, 0.5)
            return lxo, lxg, jnp.log(pg) - jnp.log1p(-pg)

        # ---- off chain: forward states and backward messages
        def fstep(v, inp):
            s, t_Fk, t_Fg, a = inp
            if fast:                                                     # inactive (padding) slabs are skipped
                def go(v):
                    vn = f_off(v, jax.nn.sigmoid(group_logits(t_Fk, t_Fg)[2]), s)
                    return vn / (vn.sum(1, keepdims=True) + 1e-37)
                return jax.lax.cond(a, go, lambda v: v, v), v
            phi = group_logits(t_Fk, t_Fg)[2]
            vn = f_off(v, jax.nn.sigmoid(phi), s)
            return jnp.where(a, vn / (vn.sum(1, keepdims=True) + 1e-37), v), v

        v0 = jnp.zeros((B, Noff), jnp.float32).at[:, 0].set(1.0)
        _, voff = jax.lax.scan(fstep, v0, (sig_off.T, tabs[0], tabs[1], act))

        def bstep(lam, inp):
            s, t_Fk, t_Fg, v, a = inp
            if fast:
                def go(lam):
                    ph = group_logits(t_Fk, t_Fg)[2]
                    lt = jax.vjp(lambda u: f_off(u, jax.nn.sigmoid(ph), s), v)[1](lam)[0]
                    return lt / (lt.sum(1, keepdims=True) + 1e-37)
                return jax.lax.cond(a, go, lambda lam: lam, lam), lam
            phi = group_logits(t_Fk, t_Fg)[2]
            lt = jax.vjp(lambda u: f_off(u, jax.nn.sigmoid(phi), s), v)[1](lam)[0]
            return jnp.where(a, lt / (lt.sum(1, keepdims=True) + 1e-37), lam), lam

        _, lams = jax.lax.scan(bstep, v0, (sig_off.T, tabs[0], tabs[1], voff, act), reverse=True)
        voff, lams = jax.lax.stop_gradient(voff), jax.lax.stop_gradient(lams)

        def step(carry, inp):
            if fast:
                return jax.lax.cond(inp[-1], lambda c: step_w(c, inp[:-1] + (True,))[0], lambda c: c, carry), None
            return step_w(carry, inp)

        def step_w(carry, inp):
            v, ll = carry
            s_on, s_off, vo, lam, t_Fk, t_Fg, t_Fx, t_Fp, t_Fv, t_Ok, t_Op, t_hx, a = inp
            lxo, lxg, phi = group_logits(t_Fk, t_Fg)
            g = lambda ph: jnp.log((f_off(vo, jax.nn.sigmoid(ph), s_off) * lam).sum(1) + 1e-37).sum()
            marg = lambda ph: jnp.clip(jax.nn.sigmoid(ph) + jax.grad(g)(ph), 0.0, 1.0)
            nodes = [(jnp.ones(B, jnp.float32), phi, marg(phi), [])]
            for lev in range(npiv):
                new = []
                for w, ph, Q, piv in nodes:
                    j = jnp.argmax(pscore(Q) * t_hx[None], axis=1); qj = Q[ar, j]
                    d1 = qj < 0.5                                                       # directly computed child: y=1 if d1
                    Qd = marg(ph.at[ar, j].set(jnp.where(d1, 40.0, -40.0))).at[ar, j].set(jnp.where(d1, 1.0, 0.0))
                    wd = jnp.where(d1, qj, 1 - qj)[:, None]
                    Qo = jnp.clip((Q - wd * Qd) / (1 - wd), 0.0, 1.0).at[ar, j].set(jnp.where(d1, 0.0, 1.0))
                    Q1 = jnp.where(d1[:, None], Qd, Qo); Q0 = jnp.where(d1[:, None], Qo, Qd)
                    new.append((w * (1 - qj), ph.at[ar, j].set(-40.0), Q0, piv + [(j, 0)]))
                    new.append((w * qj, ph.at[ar, j].set(40.0), Q1, piv + [(j, 1)]))
                nodes = new
            leaves = {sum(y << l for l, (j, y) in enumerate(piv)): (w, Q, piv) for w, ph, Q, piv in nodes}
            if tree is not None:
                found = {}

                def rec(w, ph, Q, piv):
                    path = tuple(y for _, y in piv)
                    if len(path) == int(tree[0]) or sum(path) == int(tree[1]):
                        found[path] = (w, Q, piv); return
                    j = jnp.argmax(pscore(Q) * t_hx[None], axis=1); qj = Q[ar, j]
                    d1 = qj < 0.5
                    Qd = marg(ph.at[ar, j].set(jnp.where(d1, 40.0, -40.0))).at[ar, j].set(jnp.where(d1, 1.0, 0.0))
                    wd = jnp.where(d1, qj, 1 - qj)[:, None]
                    Qo = jnp.clip((Q - wd * Qd) / (1 - wd), 0.0, 1.0).at[ar, j].set(jnp.where(d1, 0.0, 1.0))
                    Q1 = jnp.where(d1[:, None], Qd, Qo); Q0 = jnp.where(d1[:, None], Qo, Qd)
                    rec(w * (1 - qj), ph.at[ar, j].set(-40.0), Q0, piv + [(j, 0)])
                    rec(w * qj, ph.at[ar, j].set(40.0), Q1, piv + [(j, 1)])

                rec(nodes[0][0], phi, nodes[0][2], [])
                leaves = [found[q] for q in paths]
            thF = th1[:, t_Fk]
            p_rest = 0.5 * (1 - jnp.exp(lxg[:, t_Fg] - lxo))
            e = jnp.exp(thF) * t_Fv[None]
            cm = e / (jax.ops.segment_sum(e.T, t_Fg, Poff).T[:, t_Fg] + 1e-30)            # member | group odd
            lxon0 = jax.ops.segment_sum(jnp.log1p(-2 * jax.nn.sigmoid(th1[:, t_Ok])).T, t_Op, Pon).T
            ps, cts, cns, ws = [], [], [], []
            for f in range(NL if tree is None else len(paths)):
                w, Q, piv = leaves[f]
                w, Q = jax.lax.stop_gradient(w), jax.lax.stop_gradient(Q)
                Qc = jnp.clip(Q, 1e-7, 1 - 1e-7)
                Lam = jnp.exp(jnp.log(Qc) - jnp.log1p(-Qc) - phi)[:, t_Fg]
                px = jax.nn.sigmoid(thF + jnp.log(Lam * (1 - p_rest) + p_rest) - jnp.log(Lam * p_rest + 1 - p_rest)) * t_Fx[None]
                ct, cn = [], []
                for j, y in piv:
                    if y:
                        mk = (t_Fg[None, :] == j[:, None]).astype(jnp.float32)
                        px = px * (1 - mk)
                        ct.append(jax.ops.segment_sum((cm * mk * t_Fx[None]).T, t_Fp, Pon).T)
                        cn.append((cm * mk * (1 - t_Fx[None])).sum(1))
                    elif tree is None:
                        ct.append(jnp.zeros((B, Pon), jnp.float32)); cn.append(jnp.zeros(B, jnp.float32))
                if tree is not None:
                    ct += [jnp.zeros((B, Pon), jnp.float32)] * (KT - len(ct)); cn += [jnp.zeros(B, jnp.float32)] * (KT - len(cn))
                x = 1 - 2 * px
                la = jax.ops.segment_sum(jnp.log(jnp.abs(x) + 1e-30).T, t_Fp, Pon).T
                ng = jax.ops.segment_sum((x < 0).astype(jnp.float32).T, t_Fp, Pon).T
                ps.append(0.5 * (1 - jnp.exp(la + lxon0) * (1 - 2 * jnp.mod(ng, 2.0))))
                cts.append(jnp.stack(ct, 1) if ct else jnp.zeros((B, 0, Pon), jnp.float32))
                cns.append(jnp.stack(cn, 1) if cn else jnp.zeros((B, 0), jnp.float32)); ws.append(w)
            out = f_on(v, jnp.stack(ps, 1), jnp.stack(cts, 1), jnp.stack(cns, 1), s_on)   # [B,NL,2*Non]
            vn = (out * jnp.stack(ws, 1)[:, :, None]).sum(1)
            z = vn.sum(1, keepdims=True) + 1e-37
            return (jnp.where(a, vn / z, v), ll + jnp.where(a, jnp.log(z[:, 0]), 0.0)), None

        u0 = jnp.zeros((B, 2 * Non), jnp.float32).at[:, 0].set(1.0)
        (v, ll), _ = jax.lax.scan(jax.checkpoint(step), (u0, jnp.zeros(B, jnp.float32)),
                                  (sig_on.T, sig_off.T, voff, lams) + tuple(tabs))
        p0, p1 = v[:, 0], v[:, Non]
        return jnp.log(p1 + 1e-37) - jnp.log(p0 + 1e-37), ll + jnp.log(p0 + p1 + 1e-37), None

    return fn
