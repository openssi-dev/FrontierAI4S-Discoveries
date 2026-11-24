"""Inference entry point: python -m tmdec.infer --submission ROOT --input IN --output OUT"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


class Pacer:
    """Wall-clock guard.  Measures compile time and steady-state time per (batch x slab) of every decoder kind while
    the run proceeds and projects the time still needed for the remaining conditions.  It never changes anything
    unless the projection exceeds the budget (hardware several times slower than the reference machine)."""

    def __init__(self, budget):
        self.budget, self.t0, self.stats, self.seen = float(budget), time.time(), {}, set()

    def record(self, plan, last, total):
        kind, ckey, slabs, nb = plan
        s = self.stats.setdefault(kind, {'t': 0.0, 'u': 0.0, 'jit': None})
        first, rest = last.get('first', total), last.get('rest', 0.0)
        over = max(total - first - rest, 0.0)
        if ckey is not None and ckey in self.seen:
            s['t'] += first + rest + over; s['u'] += nb * slabs
        else:
            s['t'] += rest + over; s['u'] += (nb - 1) * slabs
            rate = s['t'] / s['u'] if s['u'] > 0 else 0.0
            jit = max(first - rate * slabs, 0.0)
            s['jit'] = jit if s['jit'] is None else max(s['jit'], jit)
            if ckey is not None:
                self.seen.add(ckey)

    def projected(self, plans):
        """Elapsed + predicted seconds for the given remaining conditions (kinds not measured yet count as zero)."""
        tot, pending = time.time() - self.t0, set()
        for kind, ckey, slabs, nb in plans:
            s = self.stats.get(kind)
            if s is None:
                continue
            rate = s['t'] / s['u'] if s['u'] > 0 else 0.0
            tot += nb * slabs * rate
            if ckey is None or (ckey not in self.seen and ckey not in pending):
                tot += s['jit'] or 0.0
                pending.add(ckey)
        return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    root, inp, out = Path(args.submission), Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((root / 'model_manifest.json').read_text())
    for ck in manifest['checkpoints']:
        if _sha(root / ck['path']) != ck['sha256']:
            raise ValueError(f"checkpoint checksum mismatch: {ck['path']}")
    config = json.loads((root / manifest['model_config']).read_text())

    import jax
    jax.config.update('jax_enable_x64', True)
    import stim
    from .layout import Layout
    from . import decoders

    inm = json.loads((inp / 'manifest.json').read_text())
    if inm.get('schema') != 'surface-code-decoding-input/v1':
        raise ValueError('unsupported input schema')
    recs = inm['conditions']
    states = {}

    def state_of(group):
        gcfg = config['groups'].get(group)
        if gcfg is None:
            raise ValueError(f'unsupported group {group}')
        if group not in states:
            with np.load(root / gcfg['state'], allow_pickle=False) as z:
                states[group] = {k: z[k] for k in z.files}
        return gcfg, states[group]

    budget = float(os.environ.get('TMDEC_TIME_BUDGET_S', config.get('time_budget_s', 0)) or 0)
    pacer = Pacer(budget)
    level = 0                 # reductions applied to the pivot-mixture decoders (decoders.degrade); raised while
                              # the projected run time exceeds the budget (never on the reference hardware)

    def eff_cfg(gcfg):
        return decoders.degrade(gcfg, level)

    def can_reduce(rs):
        return any(decoders.reducible(eff_cfg(state_of(r['group'])[0])) for r in rs)

    def nshots(rec):
        if 'shots' in rec:
            return int(rec['shots'])
        with np.load(inp / rec['arrays'], allow_pickle=False) as z:
            return int(z['sample_ids'].shape[0])

    def plans(rs):
        res = []
        for r in rs:
            gcfg, st = state_of(r['group'])
            res.append(decoders.plan(eff_cfg(gcfg), st, int(r['rounds']), nshots(r)))
        return res

    def rescue(name, gcfg, st, lay, R, packed, n, err):
        """Safety net: an unexpected decoder error (e.g. a transient GPU fault) must not leave the run without output
        files.  The condition is decoded again, then with cheaper settings of the same decoder (decoders.rescue_levels);
        the last resort is a constant "no flip" output, which keeps the file valid."""
        for k, lv in enumerate(decoders.rescue_levels(gcfg, level)):
            print(f'{name}: decoder error ({type(err).__name__}: {str(err)[:300]}) -> retry at reduction level {lv}',
                  file=sys.stderr, flush=True)
            try:
                if k:
                    jax.clear_caches()          # second and later attempts start from freshly compiled programs
                decoders.LAST.clear()
                return decoders.decode(decoders.degrade(gcfg, lv), st, lay, R, packed)
            except Exception as e:
                err = e
        print(f'{name}: decoder error ({type(err).__name__}: {str(err)[:300]}) -> constant output',
              file=sys.stderr, flush=True)
        return np.full(n, 0.25, np.float32)

    t0 = time.time()
    for i, rec in enumerate(recs):
        name, group, d, R = rec['name'], rec['group'], int(rec['distance']), int(rec['rounds'])
        gcfg, st = state_of(group)
        with np.load(inp / rec['arrays'], allow_pickle=False) as z:
            ids = np.asarray(z['sample_ids'], dtype=np.uint64)
            packed = np.asarray(z['detectors'], dtype=np.uint8)
        circuit = stim.Circuit.from_file(str(inp / rec['circuit']))
        lay = Layout(circuit, d, R)
        if not np.allclose(np.asarray(lay.spatial, np.float64), st['spatial']):
            raise ValueError(f'{name}: ancilla layout differs from the trained decoder state')
        while budget > 0 and can_reduce(recs[i:]):
            proj = pacer.projected(plans(recs[i:]))
            if proj <= budget:
                break
            level += 1
            print(f'time guard: projected {proj:.0f}s > budget {budget:.0f}s -> remaining pivot-mixture conditions '
                  f'use reduction level {level}', file=sys.stderr, flush=True)
        cfg = eff_cfg(gcfg)
        if len(ids):
            tc = time.time()
            pl = decoders.plan(cfg, st, R, len(ids))
            try:
                decoders.LAST.clear()
                prob = decoders.decode(cfg, st, lay, R, packed)
                pacer.record(pl, dict(decoders.LAST), time.time() - tc)
            except Exception as err:            # safety net; never happens on the reference setup
                prob = rescue(name, gcfg, st, lay, R, packed, len(ids), err)
        else:
            prob = np.zeros(0, np.float32)
        prob = np.nan_to_num(np.asarray(prob, np.float64), nan=0.5, posinf=1.0, neginf=0.0)
        prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
        assert prob.shape == ids.shape
        np.savez(out / f'{name}.npz', sample_ids=ids, probabilities=prob)
        print(f'{name} N={len(ids)} mean_p={prob.mean() if len(prob) else 0:.4f} t={time.time() - t0:.1f}s',
              file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)             # every output file is complete: leave without the teardown of the GPU runtime
