"""Decoders operating on serialized per-group decoder state."""
from __future__ import annotations
import time
import numpy as np
import jax, jax.numpy as jnp
from . import tm, seq, seq2, turbo, leak, pmix, ffmix
from . import globf as glob          # (not named glob.py: it must never shadow the standard library module)

_CACHE = {}


def _build_fn(n):
    key = ('build', n)
    if key not in _CACHE:
        @jax.jit
        def f(theta, mask):          # one slab at a time, float64
            p = jax.nn.sigmoid(theta)
            return tm.build_T(jnp.log1p(-2.0 * p), jnp.zeros(mask.shape, jnp.int32), mask, 1, n)[0].astype(jnp.float32)
        _CACHE[key] = f
    return _CACHE[key]


def _fwd_fn(n):
    key = ('fwd', n)
    if key not in _CACHE:
        _CACHE[key] = jax.jit(lambda Ts, sig: tm.forward(Ts, sig, n)[0])
    return _CACHE[key]


def build_Ts(theta, slab, mask, nslab, n):
    """Per-slab build (padded to a fixed mechanism count so one compilation serves all slabs)."""
    f = _build_fn(n)
    kmax = max(int((slab == t).sum()) for t in range(nslab))
    kmax = max(64, 1 << int(np.ceil(np.log2(max(kmax, 1)))))
    Ts = []
    for t in range(nslab):
        sel = np.nonzero(slab == t)[0]
        th = np.full(kmax, -60.0, np.float64); mk = np.zeros(kmax, np.int32)
        th[:len(sel)] = theta[sel]; mk[:len(sel)] = mask[sel]
        Ts.append(f(jnp.asarray(th), jnp.asarray(mk)))
    return jnp.stack(Ts)


def decode_tm(gcfg, st, lay, R, packed):
    n = int(st['n'])
    slots = [int(s) for s in st['slots']]
    key = f'r{R:02d}_'
    theta, slab, mask = st[key + 'theta'].astype(np.float64), st[key + 'slab'], st[key + 'mask']
    Ts = build_Ts(theta, slab, mask, R + 1, n)
    sig = lay.sig(packed, slots)
    B = int(gcfg.get('batch', 4096))
    f = _fwd_fn(n)
    out = np.zeros(len(sig), np.float64)
    for i in range(0, len(sig), B):
        chunk = sig[i:i + B]
        m = len(chunk)
        if m < B:
            chunk = np.concatenate([chunk, np.zeros((B - m, chunk.shape[1]), np.int32)])
        out[i:i + m] = np.asarray(f(Ts, jnp.asarray(chunk)))[:m]
    return 1.0 / (1.0 + np.exp(-out))


def _sigs(lay, packed, slots):
    return lay.sig(packed, [int(x) for x in slots])


def decode_turbo(gcfg, st, lay, R, packed):
    sid = id(st)
    if ('seq', sid) not in _CACHE:
        onp = [tuple(int(x) for x in row) for row in st['onp']]
        offp = [tuple(int(x) for x in row) for row in st['offp']]
        _CACHE[('seq', sid)] = (seq.make_forward(len(st['on_slots']), onp, has_L=True),
                                seq.make_forward(len(st['off_slots']), offp, has_L=False), len(onp), len(offp))
    f_on, f_off, Pon, Poff = _CACHE[('seq', sid)]
    key = f'r{R:02d}_'
    fn = turbo.make_turbo(f_on, f_off, R + 1, Pon, Poff, st[key + 'slab'], st[key + 'pon'], st[key + 'poff'])
    theta = jnp.asarray(st[key + 'theta'], jnp.float32)
    theta_off = jnp.asarray(st[key + 'theta_off'], jnp.float32) if (key + 'theta_off') in st else None
    gamma = float(st['gamma']) if 'gamma' in st else 1.0
    f = jax.jit(lambda a, b: fn(theta, a, b, theta_off, gamma)[0])
    son, sof = _sigs(lay, packed, st['on_slots']), _sigs(lay, packed, st['off_slots'])
    B = int(gcfg.get('batch', 1024))
    out = np.zeros(len(son), np.float64)
    for i in range(0, len(son), B):
        a, b = son[i:i + B], sof[i:i + B]
        m = len(a)
        if m < B:
            a = np.concatenate([a, np.zeros((B - m, a.shape[1]), np.int32)])
            b = np.concatenate([b, np.zeros((B - m, b.shape[1]), np.int32)])
        out[i:i + m] = np.asarray(f(jnp.asarray(a), jnp.asarray(b)))[:m]
    return 1.0 / (1.0 + np.exp(-out))


def _valid(lay):
    v = np.zeros((lay.R + 1, lay.S), np.float32)
    v[lay.det_t, lay.det_s] = 1
    return v


def _anc(st):
    """Optional second HMM bank (hot-ancilla units): (hp, Adj2, Cq2, Nq2) or None."""
    if 'anc_alpha' not in st:
        return None
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    return ({k: f32(st['anc_' + k]) for k in ('alpha', 'beta', 'lg', 'ld')}, f32(st['Adj2']), f32(st['Cq2']), f32(st['Nq2']))


def _theta_fn(st, key, lay):
    """Per-shot prior logits: theta[B,K] = base + wscale * sum_f W[wc,f] * leak-HMM features."""
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    base = f32(st[key + 'theta']); W = f32(st['W']); wscale = float(st['wscale'])
    wc = jnp.asarray(st[key + 'wc'], jnp.int32); uk = jnp.asarray(st[key + 'uk'], jnp.int32)
    slab = jnp.asarray(st[key + 'slab'], jnp.int32)
    hp = {k: f32(st['hmm_' + k]) for k in ('alpha', 'beta', 'lg', 'ld')}
    Adj, Cq, Nq, valid = f32(st['Adj']), f32(st['Cq']), f32(st['Nq']), f32(_valid(lay))

    anc = _anc(st)
    use_glob = 'glob_kappa' in st
    if use_glob:
        gst = {k: f32(st[key + k]) for k in ('gmu', 'gsd', 'gmui', 'gsdi')}
        Ug, kappa, tau = f32(st['Ug']), f32(st['glob_kappa']), f32(st['glob_tau'])

    def f(ev):
        ev = ev.astype(jnp.float32)
        F = leak.mech_feats(leak.posterior(hp, ev, valid, Adj), Cq, Nq, slab, uk)
        if anc is not None:
            F = jnp.concatenate([F, leak.mech_feats(leak.posterior(anc[0], ev, valid, anc[1]), anc[2], anc[3], slab, uk)], -1)
        if use_glob:
            F = jnp.concatenate([F, glob.mech_feats(ev, gst, Ug, uk, kappa, tau)], -1)
        return base[None, :] + wscale * (F * W[wc][None]).sum(-1)

    return f


LAST = {}          # timing of the most recent _run call (used only by the wall-clock guard in infer.py)


def _run(f, arrs, B):
    n = len(arrs[0])
    out = np.zeros(n, np.float64)
    t0 = time.time(); t1 = None
    for i in range(0, n, B):
        ch = [a[i:i + B] for a in arrs]
        m = len(ch[0])
        if m < B:
            ch = [np.concatenate([a, np.zeros((B - m,) + a.shape[1:], a.dtype)]) for a in ch]
        out[i:i + m] = np.asarray(f(*[jnp.asarray(a) for a in ch]))[:m]
        if t1 is None:
            t1 = time.time()
    t2 = time.time(); t1 = t2 if t1 is None else t1
    LAST.update(nb=-(-n // B), first=t1 - t0, rest=t2 - t1)
    return 1.0 / (1.0 + np.exp(-out))


def decode_full_leak(gcfg, st, lay, R, packed):
    """Exact joint (both bases) decoder with per-shot leak-modulated priors."""
    sid = id(st)
    if ('seq2', sid) not in _CACHE:
        _CACHE[('seq2', sid)] = seq2.make_forward(lay.S, [tuple(int(x) for x in row) for row in st['pats']], has_L=True)
    fwd = _CACHE[('seq2', sid)]
    key = f'r{R:02d}_'
    P, S = len(st['pats']), R + 1
    seg = np.asarray(st[key + 'slab'], np.int64) * P + np.asarray(st[key + 'pid'], np.int64)
    th = _theta_fn(st, key, lay)

    @jax.jit
    def f(sig, ev):
        theta = jnp.minimum(th(ev), -0.02)
        lx = jax.ops.segment_sum(jnp.log1p(-2 * jax.nn.sigmoid(theta)).T, seg, S * P)
        p = (0.5 * (1 - jnp.exp(lx))).reshape(S, P, -1).transpose(0, 2, 1)
        return fwd(sig, p)[0]

    return _run(f, [lay.sig(packed, list(range(lay.S))), lay.events(packed)], int(gcfg.get('batch', 1024)))


def decode_turbo_leak(gcfg, st, lay, R, packed):
    """Turbo-1 decoder with per-shot leak-modulated priors."""
    sid = id(st)
    if ('seq', sid) not in _CACHE:
        onp = [tuple(int(x) for x in row) for row in st['onp']]
        offp = [tuple(int(x) for x in row) for row in st['offp']]
        _CACHE[('seq', sid)] = (seq.make_forward(len(st['on_slots']), onp, has_L=True),
                                seq.make_forward(len(st['off_slots']), offp, has_L=False), len(onp), len(offp))
    f_on, f_off, Pon, Poff = _CACHE[('seq', sid)]
    key = f'r{R:02d}_'
    fn = turbo.make_turbo(f_on, f_off, R + 1, Pon, Poff, st[key + 'slab'], st[key + 'pon'], st[key + 'poff'])
    th = _theta_fn(st, key, lay)
    f = jax.jit(lambda a, b, ev: fn(th(ev), a, b, None, 1.0)[0])
    son, sof = _sigs(lay, packed, st['on_slots']), _sigs(lay, packed, st['off_slots'])
    return _run(f, [son, sof, lay.events(packed)], int(gcfg.get('batch', 512)))


def decode_pmix_leak(gcfg, st, lay, R, packed):
    """Pivot-mixture turbo decoder (npiv pivots per slab) with per-shot leak-modulated priors."""
    onp = [tuple(int(x) for x in row) for row in st['onp']]
    offp = [tuple(int(x) for x in row) for row in st['offp']]
    key = f'r{R:02d}_'
    fn = pmix.make_pmix(len(st['on_slots']), onp, len(st['off_slots']), offp, R + 1,
                        st[key + 'slab'], st[key + 'pon'], st[key + 'poff'], npiv=int(gcfg.get('npiv', 1)))
    th = _theta_fn(st, key, lay)
    f = jax.jit(lambda a, b, ev: fn(th(ev).astype(jnp.float32), a, b, None)[0])
    son, sof = _sigs(lay, packed, st['on_slots']), _sigs(lay, packed, st['off_slots'])
    return _run(f, [son, sof, lay.events(packed)], int(gcfg.get('batch', 512)))


# ---------------------------------------------------------------------------------------------------------------
# Shared-compilation variants: identical maths, but every per-condition array is a runtime argument padded to the
# shape of a round-count bucket (inactive trailing slabs are skipped with a select), so one XLA compilation per
# (group, bucket) serves several round counts.  The bucket of a condition depends only on its own round count.

_BUCKETS = {'full_leak_s': (13, 25), 'pmix_leak_s': (9, 17, 25)}


def _bucket(st, R, edges):
    """(Rb, member round counts): Rb = smallest bucket edge >= R; members = round counts of the state in the bucket."""
    avail = sorted(int(k[1:3]) for k in st if len(k) == 9 and k[0] == 'r' and k[1:3].isdigit() and k.endswith('_theta'))
    edges = sorted(int(e) for e in edges)
    Rb = min([e for e in edges if e >= R], default=R)
    lo = max([e for e in edges if e < R], default=0)
    return Rb, [r for r in avail if lo < r <= Rb]


def _theta_dyn(st):
    """_theta_fn with the per-condition arrays as arguments: f(base[K], wc[K], uk[K], slab[K], valid[T,S], tm1, ev)."""
    if 'glob_kappa' in st:
        raise ValueError('glob features are not supported by the shared-compilation decoders')
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    W = f32(st['W']); wscale = float(st['wscale'])
    hp = {k: f32(st['hmm_' + k]) for k in ('alpha', 'beta', 'lg', 'ld')}
    Adj, Cq, Nq = f32(st['Adj']), f32(st['Cq']), f32(st['Nq'])
    anc = _anc(st)

    def f(base, wc, uk, slab, valid, tm1, ev):
        ev = ev.astype(jnp.float32)
        F = leak.mech_feats(leak.posterior(hp, ev, valid, Adj), Cq, Nq, slab, uk, tmax=tm1)
        if anc is not None:
            F = jnp.concatenate([F, leak.mech_feats(leak.posterior(anc[0], ev, valid, anc[1]), anc[2], anc[3], slab, uk, tmax=tm1)], -1)
        return base[None, :] + wscale * (F * W[wc][None]).sum(-1)

    return f


def _cond_args(st, key, lay, Kb, Sb):
    K = len(st[key + 'theta'])
    padk = lambda x, fill, dt: np.concatenate([np.asarray(x, dt), np.full(Kb - K, fill, dt)])
    valid = np.zeros((Sb, lay.S), np.float32); valid[:lay.R + 1] = _valid(lay)
    return (padk(st[key + 'theta'], -40.0, np.float32), padk(st[key + 'wc'], 0, np.int32),
            padk(st[key + 'uk'], 0, np.int32), padk(st[key + 'slab'], 0, np.int32), valid, np.int32(lay.R))


def _pad_t(a, Sb):
    if a.shape[1] == Sb:
        return a
    pw = [(0, 0)] * a.ndim; pw[1] = (0, Sb - a.shape[1])
    return np.pad(a, pw)


def _run_c(F, consts, arrs, B):
    cj = jax.tree_util.tree_map(jnp.asarray, consts)
    return _run(lambda *xs: F(cj, *xs), arrs, B)


def decode_full_leak_s(gcfg, st, lay, R, packed):
    """decode_full_leak with one compilation per (group, round-count bucket)."""
    key = f'r{R:02d}_'
    Rb, mem = _bucket(st, R, gcfg.get('buckets', _BUCKETS['full_leak_s'])); Sb = Rb + 1
    ck = ('full_s', id(st), Rb)
    if ck not in _CACHE:
        pats = [tuple(int(x) for x in row) for row in st['pats']]
        P = len(pats); NL = 2 ** lay.S
        slab_fn = seq2.make_forward(lay.S, pats, has_L=True).slab
        th = _theta_dyn(st)

        def F(c, sig, ev):
            base, wc, uk, slabk, valid, tm1, seg, act = c
            theta = jnp.minimum(th(base, wc, uk, slabk, valid, tm1, ev), -0.02)
            lx = jax.ops.segment_sum(jnp.log1p(-2 * jax.nn.sigmoid(theta)).T, seg, Sb * P + 1)[:Sb * P]
            p = (0.5 * (1 - jnp.exp(lx))).reshape(Sb, P, -1).transpose(0, 2, 1)
            v0 = jnp.zeros((sig.shape[0], 2 * NL), p.dtype).at[:, 0].set(1.0)

            def step(v, inp):
                pt, s, a = inp
                return jnp.where(a, slab_fn(v, pt, s)[0], v), None

            v, _ = jax.lax.scan(step, v0, (p, sig.T, act))
            return jnp.log(v[:, NL] + 1e-37) - jnp.log(v[:, 0] + 1e-37)

        _CACHE[ck] = (jax.jit(F), max(len(st[f'r{r:02d}_theta']) for r in mem), P)
    F, Kb, P = _CACHE[ck]
    K = len(st[key + 'theta'])
    seg = np.full(Kb, Sb * P, np.int32)
    seg[:K] = np.asarray(st[key + 'slab'], np.int64) * P + np.asarray(st[key + 'pid'], np.int64)
    consts = _cond_args(st, key, lay, Kb, Sb) + (seg, np.arange(Sb) < R + 1)
    arrs = [_pad_t(lay.sig(packed, list(range(lay.S))), Sb), _pad_t(lay.events(packed), Sb)]
    return _run_c(F, consts, arrs, int(gcfg.get('batch', 1024)))


def _stages(gcfg):
    """Stage list [(npiv, tree, gate, batch, fmix, mix, par)].  Stage 0 decodes every shot; stage k > 0 re-decodes the
    shots whose current |logit| is below its gate (a fixed function of the shot's own previous-stage output).
    A stage is {"npiv": n} (full binary pivot tree of depth n), {"tree": [depth, max odd outcomes]} or, for k > 0,
    {"fmix": [M, T, KP, depth, max odd, agg]} (joint frontier-mixture decoder, ffmix.py).  The new logit replaces
    the current one, or with "mix": w the result is (1 - w) * current logit + w * new logit.  "par": P makes the
    stage use the parameter arrays stored in the state file under the key prefix P (see _stage_state)."""
    B = int(gcfg.get('batch', 512))
    if not gcfg.get('stages'):
        return [(int(gcfg.get('npiv', 1)), None, None, B, None, 1.0, None)]
    out = []
    for k, x in enumerate(gcfg['stages']):
        tree = tuple(int(v) for v in x['tree']) if x.get('tree') else None
        fm = tuple(int(v) for v in x['fmix']) if x.get('fmix') else None
        assert not (k == 0 and fm)
        out.append((0 if tree or fm else int(x.get('npiv', 1)), tree, None if k == 0 else float(x['gate']),
                    int(x.get('batch', B)), fm, float(x.get('mix', 1.0)), x.get('par') or None))
    return out


_SUB = {}


def _stage_state(st, par):
    """State seen by a stage.  With a prefix `par`, every array stored as `<par><name>` replaces `<name>` (the
    parameters that were fine-tuned for that stage: leak-feature weights `W` and the per-condition base logits
    `rRR_theta`); everything else (layout tables, HMM parameters) is shared."""
    if not par:
        return st
    k = (id(st), par)
    if k not in _SUB or _SUB[k][0] is not st:
        sub = {n[len(par):]: v for n, v in st.items() if n.startswith(par)}
        assert sub, f'no arrays with prefix {par!r} in the decoder state'
        _SUB[k] = (st, dict(st, **sub))                     # keeps `st` alive: its id cannot be reused
    return _SUB[k][1]


def decode_pmix_leak_s(gcfg, st, lay, R, packed):
    """decode_pmix_leak with one compilation per (group, round-count bucket, npiv)."""
    key = f'r{R:02d}_'
    Rb, mem = _bucket(st, R, gcfg.get('buckets', _BUCKETS['pmix_leak_s'])); Sb = Rb + 1
    fast = bool(gcfg.get('fast', 0))
    arrs = [_pad_t(_sigs(lay, packed, st['on_slots']), Sb), _pad_t(_sigs(lay, packed, st['off_slots']), Sb),
            _pad_t(lay.events(packed), Sb)]
    prob, acc = None, {}
    st0 = st
    for npiv, tree, gate, batch, fm, mix, par in _stages(gcfg):
        st = _stage_state(st0, par)
        pivq = int(gcfg.get('pivq', 0))
        ck = ('pmix_s', id(st), Rb, npiv, fast, tree, fm, pivq)
        if ck not in _CACHE:
            onp = [tuple(int(x) for x in row) for row in st['onp']]
            offp = [tuple(int(x) for x in row) for row in st['offp']]
            dims = [pmix.tab_dims(r + 1, st[f'r{r:02d}_slab'], st[f'r{r:02d}_pon'], st[f'r{r:02d}_poff']) for r in mem]
            if fm:
                fn = ffmix.make_ffmix_fn(len(st['on_slots']), onp, len(st['off_slots']), offp, M=fm[0], T=fm[1],
                                         KP=fm[2] or None, tree=fm[3:5] if len(fm) > 3 and fm[3] else None,
                                         agg=int(fm[5]) if len(fm) > 5 else 0, pivq=pivq)
            else:
                fn = pmix.make_pmix_fn(len(st['on_slots']), onp, len(st['off_slots']), offp, npiv, fast=fast, tree=tree,
                                       pivq=pivq)
            th = _theta_dyn(st)
            F = jax.jit(lambda c, a, b, ev, fn=fn, th=th: fn(th(*c[:6], ev).astype(jnp.float32), a, b, c[6])[0])
            _CACHE[ck] = (F, max(len(st[f'r{r:02d}_theta']) for r in mem), max(d[0] for d in dims),
                          max(d[1] for d in dims), len(offp))
        F, Kb, MF, MO, Poff = _CACHE[ck]
        tabs = pmix.build_tabs(R + 1, st[key + 'slab'], st[key + 'pon'], st[key + 'poff'], Poff, K=Kb, MF=MF, MO=MO,
                               S_pad=Sb)
        consts = _cond_args(st, key, lay, Kb, Sb) + (tabs,)
        if prob is None:
            prob = _run_c(F, consts, arrs, batch)
        else:
            sel = np.nonzero(np.abs(prob - 0.5) < 1.0 / (1.0 + np.exp(-gate)) - 0.5)[0]
            LAST.clear()
            if len(sel):
                new = _run_c(F, consts, [a[sel] for a in arrs], batch)
                if mix != 1.0:
                    lg = lambda q: np.log(np.clip(q, 1e-30, 1.0)) - np.log(np.clip(1.0 - q, 1e-30, 1.0))
                    new = 1.0 / (1.0 + np.exp(-((1.0 - mix) * lg(prob[sel]) + mix * lg(new))))
                prob[sel] = new
        for k in ('first', 'rest'):
            acc[k] = acc.get(k, 0.0) + LAST.get(k, 0.0)
        acc.setdefault('nb', LAST.get('nb', 0))
    LAST.clear(); LAST.update(acc)
    return prob


DECODERS = {'tm': decode_tm, 'turbo': decode_turbo, 'full_leak': decode_full_leak, 'turbo_leak': decode_turbo_leak,
            'pmix_leak': decode_pmix_leak, 'full_leak_s': decode_full_leak_s, 'pmix_leak_s': decode_pmix_leak_s}


def decode(gcfg, st, lay, R, packed):
    return DECODERS[gcfg['decoder']](gcfg, st, lay, R, packed)


_BATCH = {'tm': 4096, 'turbo': 1024, 'full_leak': 1024, 'turbo_leak': 512, 'pmix_leak': 512, 'full_leak_s': 1024,
          'pmix_leak_s': 512}


# Wall-clock guard only: relative gate of the last refinement stage at guard levels 1..6 and the fraction of that stage's
# work that is expected to remain with the narrower gate (measured on the validation and training splits: 0.84, 0.71,
# 0.59, 0.49, 0.32, 0.19; slightly conservative values are used for the time projection).
_GATE_STEPS = (0.7, 0.5, 0.35, 0.25, 0.12, 0.05)
_GATE_WORK = (0.86, 0.73, 0.61, 0.51, 0.35, 0.21)


def degrade(gcfg, level):
    """Cheaper variant of a pivot-mixture group config, used only by the wall-clock guard.  With refinement stages:
    levels 1..6 narrow the gate of the last stage (fewer shots are re-decoded, the closest calls are kept), every
    further level drops the last stage; when a single stage is left, a level halves its tree depth (or removes one
    pivot)."""
    if not level or not gcfg['decoder'].startswith('pmix'):
        return gcfg
    if not gcfg.get('stages'):
        return dict(gcfg, npiv=max(int(gcfg.get('npiv', 1)) - level, 0))
    stg = [dict(x) for x in gcfg['stages']]
    if len(stg) > 1 and stg[-1].get('gate') is not None:
        if level <= len(_GATE_STEPS):
            x = stg[-1]
            x['gate'] = float(x['gate']) * _GATE_STEPS[level - 1]
            if x.get('frac'):
                x['frac'] = [float(v) * _GATE_WORK[level - 1] for v in x['frac']]
            return dict(gcfg, stages=stg)
        level -= len(_GATE_STEPS)
    while level and len(stg) > 1:
        stg.pop(); level -= 1
    for _ in range(level):
        x = stg[0]
        if x.get('tree'):
            x['tree'] = [int(x['tree'][0]) // 2, int(x['tree'][1])]
        else:
            x['npiv'] = max(int(x.get('npiv', 1)) - 1, 0)
    return dict(gcfg, stages=stg)


def reducible(gcfg):
    if not gcfg['decoder'].startswith('pmix'):
        return False
    if not gcfg.get('stages'):
        return int(gcfg.get('npiv', 1)) > 0
    x = gcfg['stages'][0]
    return len(gcfg['stages']) > 1 or (int(x['tree'][0]) > 0 if x.get('tree') else int(x.get('npiv', 1)) > 0)


def rescue_levels(gcfg, level):
    """Safety net of infer.py (decoder error): reduction levels to try in turn - the current one again, the first
    one that leaves a single stage, and the last one (plain turbo decoder).  Not reducible decoders: one retry."""
    res, lv = [level], level
    while reducible(degrade(gcfg, lv)):
        lv += 1
        if len(res) == 1 and len(degrade(gcfg, lv).get('stages') or [0]) == 1:
            res.append(lv)
    if lv not in res:
        res.append(lv)
    return res


def _stage_units(gcfg, R):
    """Expected work of all stages per stage-0 batch and slab (for the time projection only): stage k has relative
    per-shot cost `cost` and is expected to see the fraction `frac` = [f0, f1] -> f0 + f1 * (R - 1) of the shots."""
    u = 0.0
    for k, x in enumerate(gcfg['stages']):
        f = 1.0
        if k and x.get('frac'):
            f = min(max(float(x['frac'][0]) + float(x['frac'][1]) * (R - 1), 0.0), 1.0)
        u += f * float(x.get('cost', 1.0))
    return u / float(gcfg['stages'][0].get('cost', 1.0))


def plan(gcfg, st, R, N):
    """Cost descriptors of one condition for the wall-clock guard: (kind, compile key or None, slabs, batches)."""
    dec = gcfg['decoder']
    kind = (dec, int(gcfg.get('npiv', 1)) if dec.startswith('pmix') else 0)
    if dec.startswith('pmix') and (gcfg.get('stages') or gcfg.get('fast')):
        kind = kind + (bool(gcfg.get('fast', 0)), tuple(x[:2] + x[4:] for x in _stages(gcfg)))     # gate and batch excluded
    nb = -(-int(N) // int(gcfg.get('batch', _BATCH[dec])))
    if dec in _BUCKETS:
        Rb = _bucket(st, R, gcfg.get('buckets', _BUCKETS[dec]))[0]
        slabs = Rb + 1
        if dec.startswith('pmix') and gcfg.get('fast'):
            slabs = R + 1                                   # padded slabs are skipped
        if dec.startswith('pmix') and gcfg.get('stages'):
            slabs = slabs * _stage_units(gcfg, R)
        return kind, (id(st),) + kind + (Rb,), slabs, nb
    return kind, None, R + 1, nb
