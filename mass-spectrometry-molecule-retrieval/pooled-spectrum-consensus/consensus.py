"""Cross-pool consensus term: structure evidence transferred between the spectra of one input set.

The library-neighbour branch (``library.py``) with the input's own spectra as the library and the
package's own current first candidates in place of labels (the idea of "network annotation
propagation" in molecular networking): spectra of different candidate pools that resemble each
other belong to related molecules, so the candidates the fixed model currently ranks first for the
most similar OTHER pools are evidence for the candidates that resemble them.

    similarity(q, B) = max over spectra t of pool B (B != pool of q) of
                       0.5 * (fragment cosine(q, t) + neutral-loss cosine(q, t))
    answers(B)       = the first ``answers`` candidates b of pool B under the pool mean D_B of the
                       fused distance, weighted P_B(b) = softmax(-(D_B(b) - min D_B) / temperature)
    evidence_B(c)    = sum_b P_B(b) * Tanimoto(c, b)  -  prior(c)
    vote_q(c)        = sum_B s_B^p * evidence_B(c) / (sum_B s_B^p + absorb^p)
    term_q(c)        = -vote_q(c)

The sum runs over the ``k`` most similar pools of the query (plus pools tied with the k-th one among
the ``top`` retrieved). ``prior(c)`` is the mean of ``sum_b P_B(b) Tanimoto(c, b)`` over ALL pools
of the input: what a candidate gets from resembling the input's current answers in general. It is
subtracted so that the term only carries evidence that depends on the query spectrum. ``absorb`` is
the similarity of a virtual neighbour without evidence: a query that has no similar spectrum in the
input gets a vanishing term, so a small or unrelated input leaves the base ranking as it is.

Spectrum vectors are those of ``library.py`` (peaks at or above precursor - 0.5 Da dropped, square
root intensities, ``bin`` Da bins, L2-normalised rows, query peaks spread to the adjacent bins).

Nothing is fitted and nothing is stored: the term is a function of the input spectra, the
candidate pools and the fixed model's own distances. It reads no label, no candidate position
(ties between candidates are broken by candidate id, ties between pools are all kept) and no
table of molecules. By construction it depends on the whole input set, like the pool mean.
"""
import time

import numpy as np

import library


def neighbours(records, pool, top, width, chunk=400):
    """Most similar other pools of every spectrum: (pool rows [Q, top], similarities [Q, top]).

    ``pool[i]`` is the pool row (0..P-1, every row used) of spectrum i. The spectrum's own pool has
    similarity -1; ties are broken by the lower pool row (stable sort).
    """
    pool = np.asarray(pool)
    order = np.argsort(pool, kind='stable')
    starts = np.flatnonzero(np.diff(pool[order], prepend=-1) != 0)
    frag, loss = library.spectrum_vectors([records[i] for i in order], width, spread=False)
    frag, loss = frag.T.tocsr(), loss.T.tocsr()
    top = min(top, len(starts))
    rows = np.zeros((len(records), top), np.int64)
    values = np.zeros((len(records), top), np.float32)
    for low in range(0, len(records), chunk):
        high = min(len(records), low + chunk)
        qf, ql = library.spectrum_vectors(records[low:high], width, spread=True)
        sim = 0.5 * (np.asarray((qf @ frag).todense(), dtype=np.float32)
                     + np.asarray((ql @ loss).todense(), dtype=np.float32))
        per_pool = np.maximum.reduceat(sim, starts, axis=1)
        per_pool[np.arange(high - low), pool[low:high]] = -1.0
        best = np.argsort(-per_pool, axis=1, kind='stable')[:, :top]
        rows[low:high] = best
        values[low:high] = np.take_along_axis(per_pool, best, axis=1)
    return rows, values


def run(queries, pools, data, distances, options, device, log=None):
    """Consensus term per query (candidate order of the pool file); None when a query has no evidence.

    ``data``: candidate store of ``invrun.build_store`` (``pool_id``, ``pool_cand_start``,
    ``cand_fps``, ``query_pool``). ``distances``: the fused distance of every query before the pool
    mean (None: not scored).
    """
    import torch
    started = time.monotonic()
    k, power = int(options.get('k', 10)), float(options.get('power', 3.0))
    top = max(k, int(options.get('top', 32)))
    count, temperature = int(options.get('answers', 5)), float(options.get('temperature', 0.02))
    absorb = float(options.get('absorb', 0.5))
    out = [None] * len(queries)
    start = np.asarray(data['pool_cand_start'])
    packed = data['cand_fps']
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def bits(block):
        """Unpack fingerprint bytes [n, bytes] (numpy or tensor) to float32 bits on the device."""
        block = torch.as_tensor(block).to(device)
        return ((block[:, :, None] >> shifts) & 1).reshape(len(block), -1).to(torch.float32)

    def tanimoto(a, b):
        inter = a @ b.T
        return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter).clamp_min(1.0)

    # pools with a current ranking, and their spectra
    members = {}
    for index, slot in enumerate(data['query_pool']):
        if slot >= 0 and distances[index] is not None:
            members.setdefault(int(slot), []).append(index)
    slots = sorted(members)
    if len(slots) < 2:
        if log:
            log('consensus', scored=0, pools=len(slots), search_seconds=0.0, seconds=time.monotonic() - started)
        return out
    row_of = {slot: row for row, slot in enumerate(slots)}

    # current answers of every pool: its first candidates under the pool mean of the fused distance
    answer_rows, answer_weight, first = [], [], [0]
    for slot in slots:
        mean = np.mean([distances[i] for i in members[slot]], axis=0)
        mean = np.where(np.isfinite(mean), mean, 1.0)
        ids = np.asarray([c['candidate_id'] for c in pools[str(data['pool_id'][slot])]])
        order = np.lexsort((ids, mean))[:count]
        weight = np.exp(-(mean[order] - mean[order[0]]) / temperature)
        answer_rows.append(start[slot] + order)
        answer_weight.append(weight / weight.sum())
        first.append(first[-1] + len(order))
    first = np.asarray(first)
    answers = torch.from_numpy(np.ascontiguousarray(packed[np.concatenate(answer_rows)])).to(device)
    weights = torch.from_numpy(np.concatenate(answer_weight)).to(device)                # float64 [answers]

    # spectral neighbours among the other pools of the input
    spectra = [i for slot in slots for i in members[slot]]
    position = {i: n for n, i in enumerate(spectra)}
    records = [(queries[i]['mzs'], queries[i]['intensities'], float(queries[i]['precursor_mz'])) for i in spectra]
    spectrum_pool = np.asarray([row_of[slot] for slot in slots for _ in members[slot]])
    tick = time.monotonic()
    near, values = neighbours(records, spectrum_pool, top, float(options.get('bin', 0.01)), int(options.get('chunk', 400)))
    searched = time.monotonic() - tick
    # the k most similar pools vote, together with every pool tied with the k-th one
    values = np.maximum(values.astype(np.float64), 0.0)
    values = np.where(values >= values[:, min(k, values.shape[1]) - 1][:, None], values, 0.0) ** power
    values = np.where(values > 0, values, 0.0)

    step = 16384
    chunks = [(low, min(len(weights), low + step)) for low in range(0, len(weights), step)]
    unpacked = [bits(answers[low:high]) for low, high in chunks] if len(weights) <= 8 * step else None
    for slot in slots:
        rows = [position[i] for i in members[slot]]
        cand = bits(packed[start[slot]:start[slot + 1]])                                 # [candidates, bits]
        # what every candidate gets from the current answers of all pools of the input
        prior = torch.zeros(len(cand), dtype=torch.float64, device=device)
        for n, (low, high) in enumerate(chunks):
            block = unpacked[n] if unpacked is not None else bits(answers[low:high])
            prior += (tanimoto(cand, block).double() * weights[low:high][None, :]).sum(1)
        prior /= len(slots)
        weight = values[rows]                                                           # [spectra, top]
        used = np.unique(near[rows][weight > 0])
        if not len(used):
            continue
        cols = np.concatenate([np.arange(first[n], first[n + 1]) for n in used])
        cols_t = torch.from_numpy(cols).to(device)
        local = tanimoto(cand, bits(answers[cols_t])).double() * weights[cols_t][None, :]   # [candidates, answers]
        # Sums are element-wise products reduced along one axis (no index_add_ with repeated indices, no
        # BLAS call): on the GPU that is bit-reproducible from run to run, and candidates with identical
        # fingerprints get bit-identical votes, so exact ties stay ties and are broken by candidate id
        # (E70; an index_add_ here left 3e-16 of run-to-run noise that reordered exactly tied candidates).
        sizes = first[used + 1] - first[used]
        gather = np.full((len(used), int(sizes.max())), len(cols), dtype=np.int64)       # padding -> the zero row
        gather[np.arange(gather.shape[1])[None, :] < sizes[:, None]] = np.arange(len(cols))
        local = torch.cat([local.T, torch.zeros(1, len(cand), dtype=torch.float64, device=device)])
        evidence = local[torch.from_numpy(gather).to(device)].sum(1) - prior[None, :]   # [pools, candidates]
        where = np.minimum(np.searchsorted(used, near[rows]), len(used) - 1)             # [spectra, top]
        scale = torch.from_numpy(weight / (weight.sum(1, keepdims=True) + absorb ** power)).to(device)
        vote = (scale[:, :, None] * evidence[torch.from_numpy(where).to(device)]).sum(1).cpu().numpy()
        usable = weight.sum(1) > 0
        for n, index in enumerate(members[slot]):
            if usable[n]:
                out[index] = -vote[n]
    if log:
        log('consensus', scored=sum(t is not None for t in out), pools=len(slots), answers=int(len(weights)),
            search_seconds=searched, seconds=time.monotonic() - started)
    return out
