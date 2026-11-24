"""Train-fold statistics of the MEASURED intact-ion peak (E63; train labels only - fitting data).

For every train spectrum: signed distance between the labelled molecule's ion mass (formula mass
+ adduct shift) and the nearest observed MS/MS peak. The reported ``precursor_mz`` is not read.
Printed per acquisition class: share of spectra with a peak within 20 mDa, quantiles of the error
in mDa and ppm, robust sigma (1.4826 MAD), share of "exact" values (below 0.05 mDa).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pkg'))
import inverse

WINDOW = 0.02
MASS = dict(zip(inverse.ELEMENTS, inverse.MONO))


def formula_mass(text):
    return sum(MASS[el] * (int(n) if n else 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', text))


def decimals(values):
    return max((len(repr(float(v)).split('.')[-1]) if '.' in repr(float(v)) else 0) for v in values)


def main():
    rows = []
    for line in open('/workspace/data/train.jsonl'):
        q = json.loads(line)
        if q['adduct'] not in inverse.ION_SHIFT:
            continue
        try:
            ion = formula_mass(q['target_formula']) + inverse.ION_SHIFT[q['adduct']]
        except KeyError:
            continue
        mz = np.asarray(q['mzs'], dtype=np.float64)
        e = mz[np.argmin(np.abs(mz - ion))] - ion
        inst = q.get('instrument_type')
        rows.append((q['adduct'] == '[M+H]+', q.get('collision_energy') is not None, {'Orbitrap': 0, 'QTOF': 1}.get(inst, 2),
                     decimals(q['mzs']), e, ion, float(q['precursor_mz']) - ion))
    r = np.array(rows, dtype=float)
    print(f'{len(r)} train spectra')

    def show(label, m):
        x = r[m]
        if len(x) < 50:
            return
        e, ion = x[:, 4], x[:, 5]
        present = np.abs(e) <= WINDOW
        if present.sum() < 30:
            return
        ep, ppm = 1e3 * e[present], 1e6 * e[present] / ion[present]
        mad = 1.4826 * np.median(np.abs(ppm - np.median(ppm)))
        q = np.quantile(ep, [0.05, 0.25, 0.5, 0.75, 0.95])
        field = 1e3 * x[:, 6]
        print(f'{label:44s} n={len(x):6d} | peak within 20 mDa {present.mean():.3f} | error mDa 5/25/50/75/95 % '
              f'{q[0]:+.2f} {q[1]:+.2f} {q[2]:+.2f} {q[3]:+.2f} {q[4]:+.2f} | ppm median {np.median(ppm):+.2f}, robust sigma {mad:.2f} ppm / '
              f'{1.4826 * np.median(np.abs(ep - np.median(ep))):.2f} mDa | within 0.05 mDa {np.mean(np.abs(ep) < 0.05):.3f} | '
              f'beyond 3 sigma {np.mean(np.abs(ppm - np.median(ppm)) > 3 * mad):.3f} | reported precursor field within 0.05 mDa {np.mean(np.abs(field) < 0.05):.3f}, IQR {np.subtract(*np.quantile(field, [0.75, 0.25])):.2f} mDa')

    h, ce, inst, dec = r[:, 0] == 1, r[:, 1] == 1, r[:, 2], r[:, 3]
    names = ['Orbitrap', 'QTOF', 'other']
    # error table of the packaged term: per (ion class, instrument class) the median and robust sigma of the
    # relative error (ppm) of the peaks found within 20 mDa, the share found, and the share beyond 3 sigma
    table = {}
    for cname, cm in (('domain', h & ce), ('H-no-energy', h & ~ce), ('Na', ~h)):
        for k in range(3):
            x = r[cm & (inst == k)]
            present = np.abs(x[:, 4]) <= WINDOW
            ppm = 1e6 * x[present, 4] / x[present, 5]
            med = float(np.median(ppm))
            mad = float(1.4826 * np.median(np.abs(ppm - med)))
            table[f'{cname}|{names[k]}'] = {'spectra': int(len(x)), 'present': round(float(present.mean()), 4), 'median_ppm': round(med, 3),
                                            'sigma_ppm': round(mad, 3), 'beyond_3_sigma': round(float(np.mean(np.abs(ppm - med) > 3 * mad)), 4)}
            # maximum-likelihood mixture (EM): Gaussian core with relative width + uniform background over the window
            rel, mu, sg, bg = x[present, 4] / x[present, 5], med * 1e-6, mad * 1e-6, 0.1
            for _ in range(200):
                core = (1 - bg) * np.exp(-0.5 * ((rel - mu) / sg) ** 2) / (np.sqrt(2 * np.pi) * sg * x[present, 5])
                resp = core / (core + bg / (2 * WINDOW))
                mu = float(np.sum(resp * rel) / resp.sum())
                sg = float(np.sqrt(np.sum(resp * (rel - mu) ** 2) / resp.sum()))
                bg = float(1 - resp.mean())
            core = (1 - bg) * np.exp(-0.5 * ((rel - mu) / sg) ** 2) / (np.sqrt(2 * np.pi) * sg * x[present, 5])
            table[f'{cname}|{names[k]}'].update(ml_median_ppm=round(mu * 1e6, 3), ml_sigma_ppm=round(sg * 1e6, 3), ml_background=round(bg, 4),
                                                ml_mean_log_density=round(float(np.mean(np.log(core + bg / (2 * WINDOW)))), 4))
            parts = []
            for lo, hi in ((0, 250), (250, 400), (400, 600), (600, 2000)):
                b = present & (x[:, 5] >= lo) & (x[:, 5] < hi)
                if b.sum() >= 50:
                    v = 1e6 * x[b, 4] / x[b, 5]
                    parts.append(f'[{lo},{hi}) n {int(b.sum())} sigma {1.4826 * np.median(np.abs(v - np.median(v))):.2f} ppm / '
                                 f'{1.4826e3 * np.median(np.abs(x[b, 4] - np.median(x[b, 4]))):.2f} mDa')
            print(f'table {cname}|{names[k]}: {table[f"{cname}|{names[k]}"]} | by ion mass: ' + '; '.join(parts))
    out = Path('/workspace/research/inv/ion_error_table.json')
    out.write_text(json.dumps({'source': 'MassSpecGym v1.5 train fold (194,119 spectra with [M+H]+ / [M+Na]+), analysis/ion_fit.py',
                               'window_da': WINDOW, 'classes': table}, indent=1) + '\n')
    show('all', np.ones(len(r), bool))
    for k in range(3):
        show(f'domain {names[k]}', h & ce & (inst == k))
        for d in (1, 2, 3, 4, 5):
            show(f'domain {names[k]}, {d} decimals', h & ce & (inst == k) & (dec == d))
    for k in range(3):
        show(f'[M+H]+ no energy {names[k]}', h & ~ce & (inst == k))
        for d in (1, 2, 3, 4, 5):
            show(f'[M+H]+ no energy {names[k]}, {d} decimals', h & ~ce & (inst == k) & (dec == d))
    for k in range(3):
        show(f'[M+Na]+ {names[k]}', ~h & (inst == k))
        for d in (1, 2, 3, 4, 5):
            show(f'[M+Na]+ {names[k]}, {d} decimals', ~h & (inst == k) & (dec == d))


if __name__ == '__main__':
    main()
