"""Frontier-mixture refinement of the d=5 decoder (runtime tables: one compilation serves a whole group).

The on-basis chain is carried jointly with the identity of the off-basis frontier state.  Exact off-basis forward
states v_t and backward messages mu_t are computed first (off chain alone).  At every slab boundary the M most probable
off frontier states of the shot (two-sided off posterior) become explicit mixture components; all other states are
lumped into a "rest" component (product form, as in turbo-1).  A slab maps component m to component m' with weight
W[m,m'] = <f_off(x_m), y_m'> and applies the on-basis slab with the cross-mechanism marginals conditioned on (m, m').
Per shot and slab only the KP component pairs with the largest weight (mass of m times W[m,m']) are evaluated
individually.  How a pair is evaluated:
  tree=(D, k): a truncated pivot tree T(D, k) conditioned on the pair (as in pmix, the most uncertain cross groups are
               conditioned on one after another; an "odd" group contributes exactly one member) - the joint decoder;
  T > 0:       T soft token groups (the T groups with the largest within-group ambiguity contribute at most one member);
  otherwise:   the plain on-basis slab with the pair-conditioned marginals.
agg > 0: the pairs that were not selected are not dropped.  For every output component m' they are merged into one
aggregated pair: input state = mass-weighted mixture of the pruned x_m, on-basis input = sum of W[m,m'] psi_m over the
pruned m, output message y_m'.  agg=1 evaluates the aggregated pairs like the selected ones, agg=2 with the plain slab.
pivq: quantisation of the pivot score (see pmix.pivot_score) - makes the pivot choice, and with it the output,
reproducible from run to run.
The scatter of the pair outputs into components uses segment_sum (exact float32 sums), never a matmul/einsum: GPU
matrix products run at reduced precision and are not accurate enough on vectors with a large dynamic range.
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp
from . import seq
from .pmix import _plain_slab, _token_slab3, tree_paths, pivot_score


def _tok_slab(n, patterns, T):
    """On-basis slab with T token groups per batch element (at most one member of a token group fires).
    slab(v [B,2N], p [B,P], ctok [B,T,P], cnone [B,T], s [B]) -> [B,2N] unnormalised.  State axes: B, T token bits, L, n bits."""
    ops = seq.build_schedule(n, patterns)
    N = 2 ** n; nl = 2
    ax_bit = lambda i: 2 + T + (n - 1 - i)

    def shift(X, l):
        x0 = jnp.take(X, 0, axis=1 + l)
        return jnp.stack([jnp.zeros_like(x0), x0], axis=1 + l)

    def slab(v, p, ctok, cnone, s):
        B = v.shape[0]
        idx = jnp.arange(N, dtype=jnp.int32)[None, :] ^ s[:, None]
        v = jnp.take_along_axis(v.reshape(B, nl, N), jnp.broadcast_to(idx[:, None, :], (B, nl, N)), axis=2)
        V = v.reshape((B, nl) + (2,) * n)
        ex = lambda a: a.reshape((B,) + (1,) * (T + n + 1))
        for l in range(T - 1, -1, -1):
            V = jnp.stack([V, cnone[:, l].reshape((B,) + (1,) * (V.ndim - 1)) * V], axis=1)

        def split(V, pid):
            P_, O_ = V, None
            for l in range(T):
                c = ex(ctok[:, l, pid])
                if O_ is None:
                    O_ = c * shift(P_, l)
                else:
                    P_, O_ = P_ + c * shift(O_, l), O_ + c * shift(P_, l)
            return P_, O_

        for op in ops:
            if op[0] == 'mix':
                _, pid, bits, L = op
                axes = [ax_bit(i) for i in range(n) if (bits >> i) & 1]
                if L: axes.append(1 + T)
                if not axes: continue
                pk = ex(p[:, pid])
                P_, O_ = split(V, pid)
                if O_ is None:
                    V = V + pk * (jnp.flip(V, axes) - V)
                else:
                    V = ((1 - pk) * P_ + pk * O_) + jnp.flip(pk * P_ + (1 - pk) * O_, axes)
            else:
                _, pid, i = op
                sh = [1] * (n + 2 + T); sh[ax_bit(i)] = 2
                if pid >= 0:
                    pk = p[:, pid]
                    w0 = jnp.stack([1.0 - pk, pk], axis=-1).reshape([B] + sh[1:])
                    P_, O_ = split(V, pid)
                    V = P_ * w0
                    if O_ is not None:
                        V = V + O_ * jnp.stack([pk, 1.0 - pk], axis=-1).reshape([B] + sh[1:])
                else:
                    V = V * jnp.array([1.0, 0.0], V.dtype).reshape(sh)
        for l in range(T):
            V = jnp.take(V, 1, axis=1)
        return V.reshape(B, nl * N)

    return slab


def make_ffmix_fn(n_on, onp, n_off, offp, M=8, T=2, KP=None, tree=None, agg=0, pivq=0):
    """Returns fn(theta [B,K], sig_on [B,S], sig_off [B,S], tabs) -> (logit [B], loglik [B], kept [B]);
    tabs = pmix.build_tabs(...) (inactive padding slabs are skipped); kept = smallest kept pair-weight fraction.
    tree = (depth, max odd outcomes): every evaluated pair uses the pivot tree of pmix.py (conditioned on the pair)
    instead of the T soft tokens."""
    Pon, Poff = len(onp), len(offp)
    Non, Noff = 2 ** n_on, 2 ** n_off
    C = M + 1
    KP = C * C if KP is None else min(int(KP), C * C)
    AGG = int(agg) if KP < C * C else 0      # 1: aggregated pairs treated like the others, 2: plain
    f_off = _plain_slab(n_off, offp, False)
    f_plain = _plain_slab(n_on, onp, True)
    f_on = f_plain if T == 0 else _tok_slab(n_on, onp, T)
    MODE = 'tree' if tree is not None else ('soft' if T else 'plain')
    pscore = pivot_score(pivq)
    if tree is not None:
        paths = tree_paths(int(tree[0]), int(tree[1])); KT = max(max(sum(q) for q in paths), 1)
        f_on = _token_slab3(n_on, onp, [sum(q) for q in paths])

    def fn(theta, sig_on, sig_off, tabs):
        B = sig_on.shape[0]
        theta = jnp.minimum(jnp.atleast_2d(theta), -0.02); K = theta.shape[1]
        th1 = jnp.concatenate([jnp.broadcast_to(theta, (B, K)), jnp.full((B, 1), -40.0, theta.dtype)], 1)
        act = tabs[8]

        def group_logits(t_Fk, t_Fg):
            lxo = jnp.log1p(-2 * jax.nn.sigmoid(th1[:, t_Fk]))
            lxg = jax.ops.segment_sum(lxo.T, t_Fg, Poff).T
            pg = jnp.clip(0.5 * (1 - jnp.exp(lxg)), 1e-12, 0.5)
            return lxo, lxg, jnp.log(pg) - jnp.log1p(-pg)

        def fstep(v, inp):
            s, t_Fk, t_Fg, a = inp

            def go(v):
                vn = f_off(v, jax.nn.sigmoid(group_logits(t_Fk, t_Fg)[2]), s)
                return vn / (vn.sum(1, keepdims=True) + 1e-37)
            return jax.lax.cond(a, go, lambda v: v, v), v

        d0 = jnp.zeros((B, Noff), jnp.float32).at[:, 0].set(1.0)
        vS, voff = jax.lax.scan(fstep, d0, (sig_off.T, tabs[0], tabs[1], act))

        def bstep(lam, inp):
            s, t_Fk, t_Fg, v, a = inp

            def go(lam):
                phi = group_logits(t_Fk, t_Fg)[2]
                lt = jax.vjp(lambda u: f_off(u, jax.nn.sigmoid(phi), s), v)[1](lam)[0]
                return lt / (lt.sum(1, keepdims=True) + 1e-37)
            ln = jax.lax.cond(a, go, lambda lam: lam, lam)
            return ln, ln

        _, mus = jax.lax.scan(bstep, d0, (sig_off.T, tabs[0], tabs[1], voff, act), reverse=True)
        V = jnp.concatenate([voff, vS[None]], 0); MU = jnp.concatenate([mus, d0[None]], 0)   # [S+1,B,Noff]

        def comps(v, mu):
            """Component input vectors X [B,C,Noff] (<X_m, mu> = 1) and output messages Y [B,C,Noff] (sum_m Y_m = mu)."""
            q = v * mu
            if M > 0:
                _, idx = jax.lax.top_k(q, M)                                               # [B,M]
                oh = jax.nn.one_hot(idx, Noff, dtype=jnp.float32)                          # [B,M,Noff]
                rest = 1.0 - oh.sum(1)
                mb = jnp.take_along_axis(mu, idx, 1)[:, :, None]
                X = jnp.concatenate([oh / (mb + 1e-30), (v * rest / ((q * rest).sum(1, keepdims=True) + 1e-30))[:, None]], 1)
                Y = jnp.concatenate([oh * mb, (mu * rest)[:, None]], 1)
            else:
                X = (v / (q.sum(1, keepdims=True) + 1e-30))[:, None]; Y = mu[:, None]
            return X, Y

        def pair_out(Xp, Yp, pin, KQ, NW, mode, s_on, s_off, phi, lxo, lxg, t_Fk, t_Fg, t_Fx, t_Fp, t_Fv, t_Ok, t_Op, t_hx):
            """on-slab output [B*KQ, 2*Non] of KQ component pairs per shot (X in, Y out, on-state pin)."""
            Xp = Xp.reshape(B * KQ, Noff); Yp = Yp.reshape(B * KQ, Noff); pin = pin.reshape(B * KQ, 2 * Non)
            sp = jnp.repeat(s_off, KQ)
            php = jnp.repeat(phi, KQ, axis=0)

            def g(ph):
                w = (f_off(Xp, jax.nn.sigmoid(ph), sp) * Yp).sum(1)
                return jnp.log(w + 1e-37).sum(), w

            gr, W = jax.grad(g, has_aux=True)(php)                                         # [B*KQ,Poff], [B*KQ]
            if NW < KQ:       # trailing (aggregated) pairs carry their weight in pin
                W = jnp.concatenate([W.reshape(B, KQ)[:, :NW], jnp.ones((B, KQ - NW), W.dtype)], 1).reshape(-1)
            Q = jnp.clip(jax.nn.sigmoid(php) + gr, 0.0, 1.0)
            rep = lambda a: jnp.repeat(a, KQ, axis=0)
            thF = rep(th1[:, t_Fk])
            p_rest = rep(0.5 * (1 - jnp.exp(lxg[:, t_Fg] - lxo)))
            if mode == 'tree':
                arf = jnp.arange(B * KQ)
                marg = lambda ph: jnp.clip(jax.nn.sigmoid(ph) + jax.grad(lambda u: g(u)[0])(ph), 0.0, 1.0)
                found = {}

                def rec(w, ph, Q, piv):
                    path = tuple(y for _, y in piv)
                    if len(path) == int(tree[0]) or sum(path) == int(tree[1]):
                        found[path] = (w, Q, piv); return
                    j = jnp.argmax(pscore(Q) * t_hx[None], axis=1); qj = Q[arf, j]
                    d1 = qj < 0.5
                    Qd = marg(ph.at[arf, j].set(jnp.where(d1, 40.0, -40.0))).at[arf, j].set(jnp.where(d1, 1.0, 0.0))
                    wd = jnp.where(d1, qj, 1 - qj)[:, None]
                    Qo = jnp.clip((Q - wd * Qd) / (1 - wd), 0.0, 1.0).at[arf, j].set(jnp.where(d1, 0.0, 1.0))
                    Q1 = jnp.where(d1[:, None], Qd, Qo); Q0 = jnp.where(d1[:, None], Qo, Qd)
                    rec(w * (1 - qj), ph.at[arf, j].set(-40.0), Q0, piv + [(j, 0)])
                    rec(w * qj, ph.at[arf, j].set(40.0), Q1, piv + [(j, 1)])

                rec(jnp.ones(B * KQ, jnp.float32), php, Q, [])
                e = jnp.exp(thF) * t_Fv[None]
                cm = e / (jax.ops.segment_sum(e.T, t_Fg, Poff).T[:, t_Fg] + 1e-30)            # member | group odd
                lxon0 = rep(jax.ops.segment_sum(jnp.log1p(-2 * jax.nn.sigmoid(th1[:, t_Ok])).T, t_Op, Pon).T)
                ps, cts, cns, ws = [], [], [], []
                for q in paths:
                    w, Ql, piv = found[q]
                    Qc = jnp.clip(Ql, 1e-7, 1 - 1e-7)
                    Lam = jnp.exp(jnp.log(Qc) - jnp.log1p(-Qc) - php)[:, t_Fg]
                    px = jax.nn.sigmoid(thF + jnp.log(Lam * (1 - p_rest) + p_rest) - jnp.log(Lam * p_rest + 1 - p_rest)) * t_Fx[None]
                    ct, cn = [], []
                    for j, y in piv:
                        if y:
                            mk = (t_Fg[None, :] == j[:, None]).astype(jnp.float32)
                            px = px * (1 - mk)
                            ct.append(jax.ops.segment_sum((cm * mk * t_Fx[None]).T, t_Fp, Pon).T)
                            cn.append((cm * mk * (1 - t_Fx[None])).sum(1))
                    ct += [jnp.zeros((B * KQ, Pon), jnp.float32)] * (KT - len(ct))
                    cn += [jnp.zeros(B * KQ, jnp.float32)] * (KT - len(cn))
                    x = 1 - 2 * px
                    la = jax.ops.segment_sum(jnp.log(jnp.abs(x) + 1e-30).T, t_Fp, Pon).T
                    ng = jax.ops.segment_sum((x < 0).astype(jnp.float32).T, t_Fp, Pon).T
                    ps.append(0.5 * (1 - jnp.exp(la + lxon0) * (1 - 2 * jnp.mod(ng, 2.0))))
                    cts.append(jnp.stack(ct, 1)); cns.append(jnp.stack(cn, 1)); ws.append(w)
                out = f_on(pin, jnp.stack(ps, 1), jnp.stack(cts, 1), jnp.stack(cns, 1), jnp.repeat(s_on, KQ))
                out = (out * jnp.stack(ws, 1)[:, :, None]).sum(1) * W[:, None]
                return out
            Qc = jnp.clip(Q, 1e-7, 1 - 1e-7)
            Lam = jnp.exp(jnp.log(Qc) - jnp.log1p(-Qc) - php)[:, t_Fg]
            px = jax.nn.sigmoid(thF + jnp.log(Lam * (1 - p_rest) + p_rest) - jnp.log(Lam * p_rest + 1 - p_rest)) * t_Fx[None]
            ct, cn = [], []
            if mode == 'soft':
                e = jnp.exp(thF) * t_Fv[None]
                cm = e / (jax.ops.segment_sum(e.T, t_Fg, Poff).T[:, t_Fg] + 1e-30)            # member | group odd
                cx = jax.ops.segment_sum((cm * t_Fx[None]).T, t_Fg, Poff).T
                c2 = jax.ops.segment_sum((cm * cm * t_Fx[None]).T, t_Fg, Poff).T
                score = Q * Q * jnp.maximum(cx * cx - c2, 0.0) * t_hx[None]
                js = jax.lax.top_k(score, T)[1]; arf = jnp.arange(B * KQ)
                for i in range(T):
                    j = js[:, i]; Qj = Q[arf, j]
                    mk = (t_Fg[None, :] == j[:, None]).astype(jnp.float32) * t_Fv[None]
                    ct.append(Qj[:, None] * jax.ops.segment_sum((cm * mk * t_Fx[None]).T, t_Fp, Pon).T)
                    cn.append((1 - Qj) + Qj * (cm * mk * (1 - t_Fx[None])).sum(1))
                    px = px * (1 - mk)
            x = 1 - 2 * px
            la = jax.ops.segment_sum(jnp.log(jnp.abs(x) + 1e-30).T, t_Fp, Pon).T
            ng = jax.ops.segment_sum((x < 0).astype(jnp.float32).T, t_Fp, Pon).T
            lxon0 = rep(jax.ops.segment_sum(jnp.log1p(-2 * jax.nn.sigmoid(th1[:, t_Ok])).T, t_Op, Pon).T)
            ps = 0.5 * (1 - jnp.exp(la + lxon0) * (1 - 2 * jnp.mod(ng, 2.0)))              # [B*KQ,Pon]
            if mode == 'soft':
                out = f_on(pin, ps, jnp.stack(ct, 1), jnp.stack(cn, 1), jnp.repeat(s_on, KQ)) * W[:, None]
            else:
                out = f_plain(pin, ps, jnp.repeat(s_on, KQ)) * W[:, None]
            return out

        def step_w(carry, inp):
            psi, ll, kept = carry                                                           # psi [B,C,2*Non]
            s_on, s_off, v, mu, vn, mun, t_Fk, t_Fg, t_Fx, t_Fp, t_Fv, t_Ok, t_Op, t_hx = inp
            lxo, lxg, phi = group_logits(t_Fk, t_Fg)
            X, _ = comps(v, mu); _, Y = comps(vn, mun)
            tb = (s_on, s_off, phi, lxo, lxg, t_Fk, t_Fg, t_Fx, t_Fp, t_Fv, t_Ok, t_Op, t_hx)
            KQ = KP
            if KP < C * C:
                FX = f_off(X.reshape(B * C, Noff), jax.nn.sigmoid(jnp.repeat(phi, C, axis=0)), jnp.repeat(s_off, C))
                Wall = (FX.reshape(B, C, 1, Noff) * Y[:, None]).sum(-1)                    # [B,C,C] (explicit sums)
                mass = psi.sum(2)
                sc = (mass[:, :, None] * Wall).reshape(B, C * C)
                top, pidx = jax.lax.top_k(sc, KP)
                kept = jnp.minimum(kept, top.sum(1) / (sc.sum(1) + 1e-37))
            else:
                pidx = jnp.broadcast_to(jnp.arange(C * C, dtype=jnp.int32), (B, C * C))
            mi, mo = pidx // C, pidx % C
            Xp = jnp.take_along_axis(X, mi[:, :, None], 1)
            Yp = jnp.take_along_axis(Y, mo[:, :, None], 1)
            pin = jnp.take_along_axis(psi, mi[:, :, None], 1)
            if AGG:
                # the pairs that were not selected are not dropped: for every output component m' they are merged
                # into one aggregated pair (mixture of their input components, on-state and off-state decoupled)
                pm = 1.0 - jnp.zeros((B, C * C), jnp.float32).at[jnp.arange(B)[:, None], pidx].set(1.0)
                pm = pm.reshape(B, C, C)
                Xa = ((pm * mass[:, :, None])[:, :, :, None] * X[:, :, None, :]).sum(1)    # [B,C(m'),Noff]
                Xa = Xa / (Xa.sum(-1, keepdims=True) + 1e-37)
                pa = ((pm * Wall)[:, :, :, None] * psi[:, :, None, :]).sum(1)              # [B,C(m'),2Non]
                if AGG == 1:
                    Xp = jnp.concatenate([Xp, Xa], 1); Yp = jnp.concatenate([Yp, Y], 1)
                    pin = jnp.concatenate([pin, pa], 1)
                mo = jnp.concatenate([mo, jnp.broadcast_to(jnp.arange(C, dtype=mo.dtype), (B, C))], 1)
                KQ = KP + C
            seg = (jnp.arange(B, dtype=jnp.int32)[:, None] * C + mo).reshape(-1)
            if AGG == 2:      # aggregated pairs: plain on-slab (no pivots)
                out = jnp.concatenate([pair_out(Xp, Yp, pin, KP, KP, MODE, *tb).reshape(B, KP, 2 * Non),
                                       pair_out(Xa, Y, pa, C, 0, 'plain', *tb).reshape(B, C, 2 * Non)], 1)
                out = out.reshape(B * (KP + C), 2 * Non)
            else:
                out = pair_out(Xp, Yp, pin, KQ, KP, MODE, *tb)
            new = jax.ops.segment_sum(out, seg, B * C).reshape(B, C, 2 * Non)        # exact scatter (GPU matmul is TF32)
            z = new.sum((1, 2), keepdims=True) + 1e-37
            return new / z, ll + jnp.log(z[:, 0, 0]), kept

        def step(carry, inp):
            return jax.lax.cond(inp[-1], lambda c: step_w(c, inp[:-1]), lambda c: c, carry), None

        psi0 = jnp.zeros((B, C, 2 * Non), jnp.float32).at[:, 0, 0].set(1.0)
        (psi, ll, kept), _ = jax.lax.scan(step, (psi0, jnp.zeros(B, jnp.float32), jnp.ones(B, jnp.float32)),
                                          (sig_on.T, sig_off.T, V[:-1], MU[:-1], V[1:], MU[1:]) + tuple(tabs))
        v = psi.sum(1)
        p0, p1 = v[:, 0], v[:, Non]
        return jnp.log(p1 + 1e-37) - jnp.log(p0 + 1e-37), ll + jnp.log(p0 + p1 + 1e-37), kept

    return fn
