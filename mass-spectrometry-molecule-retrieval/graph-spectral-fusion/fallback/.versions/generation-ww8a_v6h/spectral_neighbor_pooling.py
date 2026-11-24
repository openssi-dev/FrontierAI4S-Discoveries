"""Fixed spectral-neighbor pooling, using acquisition inputs only.

This module has no molecular labels, candidate pools, identifiers, or fitted
query-specific state. Every call uses the same fixed kernel and mixing rule.
"""
import numpy as np
from scipy import sparse

CONFIG = dict(mass_window_da=.02, bin_width_da=.02, bin_offsets_da=[0., .01],
              precursor_exclusion_da=.5, min_fragments=2, minimum_cosine=.9,
              maximum_neighbor_weight=.25, domain='outside', neighbors='all_maximum_cosine_ties')


def make_kernel(peaks, meta, released, config):
    if config != CONFIG:
        raise ValueError('Unexpected fixed spectral-neighbor configuration')
    peaks = np.asarray(peaks, np.float32)
    meta = np.asarray(meta, np.float32)
    released = np.asarray(released, bool)
    n = len(meta)
    assert peaks.shape == (n, 65, 2) and meta.shape == (n, 5) and released.shape == (n,)
    p = peaks[:, 1:]
    keep = (p[:, :, 1] > 0) & (p[:, :, 0] > 0) & (p[:, :, 0] < meta[:, 0, None] - .5)
    valid = keep.sum(1) >= 2
    rows, columns = np.nonzero(keep)
    mz = p[rows, columns, 0].astype(np.float64)
    intensity = np.sqrt(p[rows, columns, 1]).astype(np.float32)
    matrices = []
    for offset in [0., .01]:
        # Compress occupied mass bins; sparse storage never scales with maximum m/z.
        _, bins = np.unique(np.floor((mz + offset) / .02), return_inverse=True)
        matrix = sparse.csr_matrix((intensity, (rows, bins)), shape=(n, int(bins.max()) + 1 if len(bins) else 0), dtype=np.float32)
        norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel())
        matrices.append(sparse.diags(1 / np.maximum(norm, 1e-12)).dot(matrix).tocsr())
    orders = {a: np.flatnonzero(valid & (meta[:, 1] == a)) for a in [0, 1]}
    orders = {a: ix[np.argsort(meta[ix, 0], kind='stable')] for a, ix in orders.items()}
    masses = {a: meta[ix, 0].astype(np.float64) for a, ix in orders.items()}
    left, right, weights = [], [], []
    alpha = np.zeros(n, np.float32)
    best = np.zeros(n, np.float32)
    for i in np.flatnonzero(valid & ~released):
        a = int(meta[i, 1])
        mass = float(meta[i, 0])
        lo = np.searchsorted(masses[a], mass - .02, side='left')
        hi = np.searchsorted(masses[a], mass + .02, side='right')
        neighbors = orders[a][lo:hi]
        neighbors = neighbors[neighbors != i]
        if not len(neighbors):
            continue
        cosine = np.maximum(*[np.asarray((matrix[neighbors] @ matrix.getrow(i).T).toarray()).ravel() for matrix in matrices])
        assert np.isfinite(cosine).all()
        cosine = np.clip(cosine, 0, 1)
        maximum = float(cosine.max())
        best[i] = maximum
        if maximum <= .9:
            continue
        chosen = neighbors[cosine == maximum]
        alpha[i] = np.float32(.25 * (maximum - .9) / .1)
        left.extend([int(i)] * len(chosen))
        right.extend(chosen.tolist())
        weights.extend([1. / len(chosen)] * len(chosen))
    kernel = sparse.csr_matrix((np.asarray(weights, np.float32), (left, right)), shape=(n, n), dtype=np.float32)
    assert not alpha[released].any() and (alpha >= 0).all() and (alpha <= .25).all()
    assert not kernel.diagonal().any()
    report = dict(queries=n, eligible_fragment_queries=int(valid.sum()), outside_queries=int((~released).sum()),
                  pooled_queries=int((alpha > 0).sum()), donor_edges=int(kernel.nnz),
                  maximum_donors=int(np.diff(kernel.indptr).max()) if n else 0,
                  alpha_quantiles=np.quantile(alpha[alpha > 0], [0, .1, .5, .9, 1]).tolist() if (alpha > 0).any() else [])
    return kernel, alpha, best, report


def pool_probabilities(prediction, kernel, alpha):
    """Keep raw probabilities unchanged for inactive rows, then use normal scoring."""
    prediction = np.asarray(prediction, np.float32)
    assert prediction.ndim == 2 and len(prediction) == len(alpha)
    result = prediction.copy()
    active = np.flatnonzero(alpha > 0)
    for start in range(0, len(active), 128):
        ix = active[start:start + 128]
        neighbor = kernel[ix].dot(prediction)
        result[ix] = (1 - alpha[ix, None]) * prediction[ix] + alpha[ix, None] * neighbor
    assert np.isfinite(result).all()
    return result
