"""Measured intact-ion term: is there a peak of the spectrum at the candidate's own ion mass?

For every query and every candidate formula the signed distance ``e`` between the candidate's
ion mass (monoisotopic formula mass + adduct shift) and the nearest observed MS/MS peak is
scored with the error model fitted on the MassSpecGym train fold (``analysis/ion_fit.py``): per
acquisition class (ion class x instrument class) a Gaussian core with a relative width and
offset, plus a uniform background over the fitting window,

    term = -log( (1 - b) exp(-z^2 / 2) + b sqrt(2 pi) sigma / (2 W) ),
    z = (e - median_ppm * m) / sigma,  sigma = sigma_ppm * m,

i.e. the negative log density of the mixture up to a constant of the spectrum. A candidate whose
formula the candidate store cannot represent gets the value of "no peak at this mass".

Only MEASURED peaks of the spectrum are read. The reported ``precursor_mz`` field is not an
input of this module, and the term is the same function of (spectrum, candidate formula) for
every query: no parameter depends on a query, a pool or a label of the scored fold.
"""
import numpy as np

import inverse

INSTRUMENT_CLASSES = ('Orbitrap', 'QTOF')


def asset_from_table(fit, minimum=200):
    """Packaged error model from the train-fold fit of ``analysis/ion_fit.py`` (build time).

    Keeps the maximum-likelihood mixture of every class; a class fitted on fewer than ``minimum``
    train spectra takes the row of the same ion class on QTOF instruments.
    """
    classes, fallback = {}, {}
    for key, row in fit['classes'].items():
        if row['spectra'] < minimum:
            fallback[key] = key.split('|')[0] + '|QTOF'
            row = fit['classes'][fallback[key]]
        classes[key] = {'median_ppm': float(row['ml_median_ppm']), 'sigma_ppm': float(row['ml_sigma_ppm']),
                        'background': float(row['ml_background'])}
    return {'window_da': float(fit['window_da']), 'classes': classes, 'fallback': fallback}


def query_class(query):
    """Class key of the error table: ion class | instrument class (None: adduct not covered)."""
    adduct = query.get('adduct')
    if adduct == '[M+H]+':
        ion = 'domain' if query.get('collision_energy') is not None else 'H-no-energy'
    elif adduct == '[M+Na]+':
        ion = 'Na'
    else:
        return None
    instrument = query.get('instrument_type')
    return f'{ion}|{instrument if instrument in INSTRUMENT_CLASSES else "other"}'


def nearest_error(mz, masses):
    """Signed error (observed - mass) of the peak nearest to each mass; ``mz`` sorted ascending, not empty."""
    if len(mz) == 1:
        return mz[0] - masses
    pos = np.searchsorted(mz, masses).clip(1, len(mz) - 1)
    left, right = mz[pos - 1], mz[pos]
    return np.where(np.abs(masses - left) <= np.abs(right - masses), left, right) - masses


def mixture_term(error, mass, row, window):
    sigma = row['sigma_ppm'] * 1e-6 * mass
    z = (error - row['median_ppm'] * 1e-6 * mass) / sigma
    background = row['background']
    return -np.log((1.0 - background) * np.exp(-0.5 * z * z) + background * np.sqrt(2.0 * np.pi) * sigma / (2.0 * window))


def run(queries, data, asset):
    """Per query the term of every candidate (pool file order), or None when the query is not covered.

    ``data``: candidate store of ``invrun.build_store`` (distinct formulae per pool, formula slot per
    candidate). ``asset``: ``{"window_da": W, "classes": {key: {"median_ppm", "sigma_ppm", "background"}}}``.
    """
    window = float(asset['window_da'])
    classes = asset['classes']
    mass = data['formula'].astype(np.float64) @ inverse.MONO
    out = [None] * len(queries)
    for index, query in enumerate(queries):
        slot = int(data['query_pool'][index])
        key = query_class(query)
        if slot < 0 or key is None or key not in classes:
            continue
        mz = np.asarray(query.get('mzs') or [], dtype=np.float64)
        mz = np.sort(mz[np.isfinite(mz)])
        which = data['cand_formula'][data['pool_cand_start'][slot]:data['pool_cand_start'][slot + 1]].astype(np.int64)
        supported = which >= 0
        if len(mz) == 0 or not supported.any():
            continue
        ion = mass[data['pool_formula_start'][slot]:data['pool_formula_start'][slot + 1]] + inverse.ION_SHIFT[query['adduct']]
        row = classes[key]
        per_formula = mixture_term(nearest_error(mz, ion), ion, row, window)
        reference = float(ion[which[supported]].mean())
        absent = float(mixture_term(np.inf, reference, row, window))
        out[index] = np.where(supported, per_formula[np.maximum(which, 0)], absent)
    return out
