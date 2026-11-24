"""Library-neighbour branch: structure evidence transferred from the most similar train-fold spectra.

A memory-based component fitted on the MassSpecGym v1.5 train fold only. The library holds, for
every train-fold spectrum, its binned fragment and neutral-loss vectors and, for every train-fold
molecule, its 4096-bit Morgan fingerprint. At inference a query spectrum is compared with all
library spectra; the ``k`` most similar library molecules (plus any molecule tied with the k-th
one, among the ``top`` retrieved) vote for the candidates that resemble them:

    similarity(q, m) = max over spectra t of molecule m of
                       0.5 * (fragment cosine(q, t) + neutral-loss cosine(q, t))
    score_q(c)       = sum_j s_j^p * Tanimoto(c, m_j) / sum_j s_j^p  -  prior(c)
    distance         = -score_q(c)

``prior(c)`` is the mean Tanimoto similarity of the candidate to a fixed sample of library
molecules: it removes the spectrum-free part of the score (how much a candidate resembles train
molecules in general), so the branch only carries evidence that depends on the query spectrum.

Vectors: peaks at or above precursor - 0.5 Da are dropped, intensities are square-rooted, peaks
are binned at ``bin`` Da (fragment m/z, or precursor m/z - fragment m/z for the neutral-loss
view), rows are L2-normalised and query peaks are spread to the two adjacent bins.

Nothing is fitted at inference. The library contains train-fold spectra and train-fold structures
only; it does not know any candidate pool, validation or test spectrum.
"""
import time

import numpy as np
import scipy.sparse as sp

MAX_MASS = 2000.0
WINDOW = 0.5


def spectrum_vectors(records, width, spread):
    """CSR fragment and neutral-loss matrices [spectra, bins]; ``records`` = (mz, intensity, precursor)."""
    bins = int(MAX_MASS / width) + 3
    out = []
    for kind in ('frag', 'loss'):
        rows, cols, vals = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, np.float64)]
        for i, (mz, inten, precursor) in enumerate(records):
            mz = np.asarray(mz, dtype=np.float64)
            inten = np.asarray(inten, dtype=np.float64)
            keep = (mz < precursor - WINDOW) & (inten > 0)
            if not keep.any():
                continue
            value = np.sqrt(inten[keep])
            mass = mz[keep] if kind == 'frag' else precursor - mz[keep]
            index = np.rint(mass / width).astype(np.int64)
            ok = (index > 0) & (index < bins - 1)
            index, value = index[ok], value[ok]
            if not len(index):
                continue
            uniq, inverse = np.unique(index, return_inverse=True)
            merged = np.bincount(inverse, weights=value)
            merged = merged / np.sqrt(np.sum(merged ** 2))
            for shift in ((-1, 0, 1) if spread else (0,)):
                rows.append(np.full(len(uniq), i, dtype=np.int64))
                cols.append(uniq + shift)
                vals.append(merged)
        matrix = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                                (np.concatenate(rows), np.concatenate(cols))), shape=(len(records), bins))
        matrix.sum_duplicates()
        out.append(matrix)
    return out


def build(records, molecule, fingerprints, width, sample):
    """Library asset (tensors only). ``records`` are train-fold spectra, ``molecule[i]`` the index of
    spectrum i's structure in ``fingerprints`` (packed bits), ``sample`` the prior's molecule rows."""
    import torch
    molecule = np.asarray(molecule)
    if not np.all(np.diff(molecule) >= 0):
        raise ValueError('library spectra must be ordered by molecule')
    starts = np.flatnonzero(np.diff(molecule, prepend=-1) != 0)
    if not np.array_equal(molecule[starts], np.arange(len(fingerprints))):
        raise ValueError('every library molecule needs at least one spectrum')
    frag, loss = spectrum_vectors(records, width, spread=False)

    def pack(matrix):
        return {'indptr': torch.from_numpy(matrix.indptr.astype(np.int64)),
                'indices': torch.from_numpy(matrix.indices.astype(np.int32)),
                'data': torch.from_numpy(matrix.data.astype(np.float32)),
                'shape': [int(matrix.shape[0]), int(matrix.shape[1])]}

    return {'format': 'train-library/v1', 'bin': float(width), 'frag': pack(frag), 'loss': pack(loss),
            'starts': torch.from_numpy(starts.astype(np.int64)),
            'fingerprints': torch.from_numpy(np.ascontiguousarray(fingerprints, dtype=np.uint8)),
            'prior_sample': torch.from_numpy(np.asarray(sample, dtype=np.int64))}


def _csr(packed):
    return sp.csr_matrix((packed['data'].numpy(), packed['indices'].numpy(), packed['indptr'].numpy()),
                         shape=tuple(packed['shape']))


def neighbours(library, queries, top, kind='sum', chunk=400):
    """Most similar library molecules of every query: (molecule rows [Q, top], similarities [Q, top]).

    Ties are broken by the lower molecule row (stable sort), independent of the chunking.
    """
    width = float(library['bin'])
    starts = library['starts'].numpy()
    frag, loss = _csr(library['frag']).T.tocsr(), _csr(library['loss']).T.tocsr()
    records = [(q['mzs'], q['intensities'], float(q['precursor_mz'])) for q in queries]
    top = min(top, len(starts))
    molecules = np.zeros((len(queries), top), np.int64)
    values = np.zeros((len(queries), top), np.float32)
    for low in range(0, len(queries), chunk):
        high = min(len(queries), low + chunk)
        qf, ql = spectrum_vectors(records[low:high], width, spread=True)
        if kind == 'frag':
            sim = np.asarray((qf @ frag).todense(), dtype=np.float32)
        elif kind == 'loss':
            sim = np.asarray((ql @ loss).todense(), dtype=np.float32)
        else:
            sim = 0.5 * (np.asarray((qf @ frag).todense(), dtype=np.float32)
                         + np.asarray((ql @ loss).todense(), dtype=np.float32))
        per_molecule = np.maximum.reduceat(sim, starts, axis=1)
        order = np.argsort(-per_molecule, axis=1, kind='stable')[:, :top]
        molecules[low:high] = order
        values[low:high] = np.take_along_axis(per_molecule, order, axis=1)
    return molecules, values


def run(queries, data, library, options, device, log=None):
    """Library-neighbour distances per query (candidate order); None when a query has no evidence.

    ``data`` is the candidate store of ``invrun.build_store`` (pool layout, candidate fingerprints).
    """
    import torch
    started = time.monotonic()
    k, power = int(options.get('k', 20)), float(options.get('power', 6.0))
    top = max(k, int(options.get('top', 32)))
    molecules, values = neighbours(library, queries, top, options.get('kind', 'sum'), int(options.get('chunk', 400)))
    # the k most similar molecules vote, together with every molecule tied with the k-th one
    # (identical spectra of different structures), so the vote does not depend on the library order
    values = np.maximum(values.astype(np.float64), 0.0)
    values = np.where(values >= values[:, min(k, values.shape[1]) - 1][:, None], values, 0.0)
    searched = time.monotonic() - started
    fingerprints = library['fingerprints'].numpy()

    def bits(packed):
        return torch.from_numpy(np.unpackbits(packed, axis=1)).to(device=device, dtype=torch.float32)

    def tanimoto(a, b):
        inter = a @ b.T
        return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter).clamp_min(1.0)

    sample = bits(fingerprints[library['prior_sample'].numpy()])
    debias = bool(options.get('debias', True))
    query_pool = data['query_pool']
    members = {}
    for index, slot in enumerate(query_pool):
        if slot >= 0:
            members.setdefault(int(slot), []).append(index)
    out = [None] * len(queries)
    start = data['pool_cand_start']
    for slot, rows in members.items():
        cand = bits(data['cand_fps'][start[slot]:start[slot + 1]])
        used, position = np.unique(molecules[rows], return_inverse=True)
        position = torch.from_numpy(position.reshape(len(rows), -1)).to(device)
        local = tanimoto(cand, bits(fingerprints[used])).double()             # [candidates, used]
        weight = torch.from_numpy(values[rows] ** power).to(device)
        total = weight.sum(1)
        scale = weight / total.clamp_min(1e-300)[:, None]                      # [spectra, k]
        score = torch.einsum('cqk,qk->qc', local[:, position], scale)          # [spectra, candidates]
        if debias:
            score = score - tanimoto(cand, sample).double().mean(1)[None, :]
        score = score.cpu().numpy()
        usable = (total > 0).cpu().numpy()
        for n, index in enumerate(rows):
            if usable[n]:
                out[index] = -score[n]
    if log:
        log('library', scored=sum(d is not None for d in out), search_seconds=searched,
            seconds=time.monotonic() - started)
    return out
