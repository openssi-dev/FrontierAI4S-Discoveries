"""Inverse branch at inference time.

Every query spectrum is annotated under every distinct candidate formula of its pool
(``build_store``), the formula transformer predicts one fingerprint per (query, formula) and each
candidate is compared with the prediction made under its own formula (``PoolStore``). With
``options['input']`` the spectra that share a pool, an adduct and a condition class are first
replaced by their union spectrum (``merged_queries``). Nothing here reads a label, a true formula
or the precursor m/z; candidate order only fixes the layout of the returned vectors.
"""
import multiprocessing
import time

import numpy as np
import torch
import torch.nn.functional as F

import inverse

PPM, FLOOR = 20.0, 0.004          # sub-formula tolerance: max(mz * 20 ppm, 4 mDa)
MAX_TABLE = 4_000_000             # heavy-atom sub-compositions above which a formula is not enumerated


def instrument_index(name):
    return inverse.INSTRUMENTS.index(name) if name in inverse.INSTRUMENTS else len(inverse.INSTRUMENTS)


def describe_pool(candidates):
    """Per candidate: formula slot (-1 unsupported) and fingerprint; distinct formulae of the pool."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    formulae, index, which = [], {}, []
    fps = np.zeros((len(candidates), inverse.FP_BITS // 8), dtype=np.uint8)
    for n, cand in enumerate(candidates):
        mol = Chem.MolFromSmiles(cand['smiles'])
        formula = inverse.mol_formula(mol) if mol is not None else None
        if formula is not None and float(np.prod(formula[inverse.HEAVY].astype(np.float64) + 1)) > MAX_TABLE:
            formula = None
        if formula is None:
            which.append(-1)
            continue
        key = formula.tobytes()
        slot = index.get(key)
        if slot is None:
            slot = index[key] = len(formulae)
            formulae.append(formula)
        which.append(slot)
        fps[n] = inverse.fingerprint(mol)
    return formulae, np.array(which, dtype=np.int32), fps


def clean_spectrum(query):
    """Positive finite peaks of a query; intensity relative to the base peak."""
    mz = np.asarray(query['mzs'], dtype=np.float64)
    inten = np.asarray(query['intensities'], dtype=np.float64)
    keep = (inten > 0) & np.isfinite(inten) & np.isfinite(mz) & (mz > 0)
    mz, inten = mz[keep], inten[keep]
    return mz, (inten / inten.max() if len(inten) else inten)


def union_spectrum(spectra, agg, tol):
    """Union spectrum of several spectra of one compound: (mz[K] ascending, value[K]).

    ``spectra``: (mz, relative intensity) of ``clean_spectrum``. Peaks closer than ``tol`` (Da) to
    their neighbour in the sorted union form one cluster (centre = intensity-weighted mean m/z).
    Cluster value over the n spectra (a spectrum without the peak counts as zero):
    ``mean`` of the intensity, ``sqrt`` = squared mean of its square root, ``freq`` = share of the
    spectra that have the peak. All sums run in an order fixed by the peak values, so the result
    does not depend on the order of the spectra.
    """
    n = len(spectra)
    mz = np.concatenate([s[0] for s in spectra])
    inten = np.concatenate([s[1] for s in spectra])
    owner = np.concatenate([np.full(len(s[0]), i, dtype=np.int64) for i, s in enumerate(spectra)])
    if len(mz) == 0:
        return mz, inten
    order = np.lexsort((inten, mz))
    mz, inten, owner = mz[order], inten[order], owner[order]
    cluster = np.concatenate([[0], np.cumsum(np.diff(mz) > tol)]).astype(np.int64)
    count = int(cluster[-1]) + 1
    centre = np.bincount(cluster, inten * mz, count) / np.bincount(cluster, inten, count)
    key, pair = np.unique(cluster * n + owner, return_inverse=True)       # (cluster, spectrum) pairs
    total = np.bincount(pair.ravel(), inten, len(key))                   # one spectrum's intensity in one cluster
    pair_cluster = key // n
    if agg == 'freq':
        value = np.bincount(pair_cluster, minlength=count) / n
    elif agg in ('mean', 'sqrt'):
        part = np.sqrt(total) if agg == 'sqrt' else total
        order = np.lexsort((part, pair_cluster))
        value = np.bincount(pair_cluster[order], part[order], count) / n
        if agg == 'sqrt':
            value = value ** 2
    else:
        raise ValueError(f'unknown aggregation {agg!r}')
    return centre, value


def merged_queries(queries, options):
    """Inverse-branch input: the spectra of one pool, adduct and condition class become their union.

    The spectra that share a candidate pool and an adduct are spectra of one compound (often an
    energy series). ``options``: ``min_group`` (smallest group that is merged) and per condition
    class - ``domain`` = [M+H]+ with a recorded collision energy, ``other`` = the rest - either
    nothing (spectra unchanged) or ``{"agg": mean|sqrt|freq, "tol_mda": t}`` for ``union_spectrum``.
    Returns (queries in input order, number of spectra replaced); members of a merged group are
    shallow copies that share one ``mzs`` / ``intensities`` pair. Reads spectra, pool ids, adducts
    and the presence of a collision energy - no label, precursor m/z or candidate.
    """
    out = list(queries)
    groups = {}
    for index, q in enumerate(queries):
        domain = q['adduct'] == '[M+H]+' and q.get('collision_energy') is not None
        groups.setdefault((q['candidate_pool_id'], q['adduct'], domain), []).append(index)
    smallest = max(2, int(options.get('min_group', 3)))
    merged = 0
    for (_, _, domain), rows in groups.items():
        part = options.get('domain' if domain else 'other')
        if not part or len(rows) < smallest:
            continue
        mz, value = union_spectrum([clean_spectrum(queries[i]) for i in rows], part['agg'], float(part['tol_mda']) / 1000.0)
        mzs, intensities = mz.tolist(), value.tolist()
        for i in rows:
            out[i] = dict(queries[i], mzs=mzs, intensities=intensities)
        merged += len(rows)
    return out, merged


def pool_job(job):
    pool_id, candidates, queries, top_peaks, max_peaks = job
    elements = len(inverse.ELEMENTS)
    formulae, which, fps = describe_pool(candidates)
    tables = [inverse.SubformulaTable(f) for f in formulae]
    peaks, intens, counts = [], [], []
    shared = {}                       # spectra of a merged group are one object: annotate it once
    for q in queries:
        key = (id(q['mzs']), id(q['intensities']), q['adduct'])
        rows = shared.get(key)
        if rows is None:
            mz, inten = inverse.select_peaks(q['mzs'], q['intensities'], top_peaks)
            rows = shared[key] = [inverse.annotate(table, mz, inten, q['adduct'], PPM, FLOOR, max_peaks) for table in tables]
        for p, kept in rows:
            peaks.append(p)
            intens.append(kept)
            counts.append(len(kept))
    return (pool_id, np.stack(formulae).astype(np.int16) if formulae else np.zeros((0, elements), np.int16),
            which, fps, np.array(counts, dtype=np.int32),
            np.concatenate(peaks) if peaks else np.zeros((0, elements), np.uint8),
            np.concatenate(intens) if intens else np.zeros(0, np.float32))


def build_store(queries, pools, workers, top_peaks=50, max_peaks=inverse.MAX_PEAKS):
    """Arrays describing all (query, candidate formula) pairs.

    ``top_peaks`` strongest peaks of a spectrum are offered to the annotation, the ``max_peaks``
    strongest annotated ones are kept.

    ``pools`` maps candidate_pool_id -> candidate list (file order). Pools are laid out by
    decreasing number of queries; pairs are ordered pool, query (input order), formula.
    Queries with an unsupported adduct or an unknown pool get ``query_pool = -1``.
    """
    by_pool = {}
    for i, q in enumerate(queries):
        if q['adduct'] in inverse.ADDUCTS and q['candidate_pool_id'] in pools:
            by_pool.setdefault(q['candidate_pool_id'], []).append(i)
    jobs = [(pid, candidates, [{k: queries[i][k] for k in ('mzs', 'intensities', 'adduct')} for i in by_pool[pid]],
             int(top_peaks), int(max_peaks))
            for pid, candidates in pools.items() if pid in by_pool]
    jobs.sort(key=lambda job: -len(job[2]))
    if workers > 1 and len(jobs) > 1:
        with multiprocessing.get_context('fork').Pool(workers) as pool:
            results = pool.map(pool_job, jobs, chunksize=1)
    else:
        results = [pool_job(job) for job in jobs]
    elements = len(inverse.ELEMENTS)
    pool_ids, pool_formula_start, pool_cand_start = [], [0], [0]
    formulae, which, fps, counts, peaks, inten = [], [], [], [], [], []
    pair_query, pair_formula = [], []
    for pid, pool_formulae, pool_which, pool_fps, pool_counts, pool_peaks, pool_inten in results:
        members = by_pool[pid]
        base = pool_formula_start[-1]
        pool_ids.append(pid)
        formulae.append(pool_formulae)
        which.append(pool_which)
        fps.append(pool_fps)
        counts.append(pool_counts)
        peaks.append(pool_peaks)
        inten.append(pool_inten)
        pair_query.append(np.repeat(np.array(members, dtype=np.int32), len(pool_formulae)))
        pair_formula.append(np.tile(np.arange(len(pool_formulae), dtype=np.int32), len(members)) + base)
        pool_formula_start.append(base + len(pool_formulae))
        pool_cand_start.append(pool_cand_start[-1] + len(pool_which))
    cat = lambda parts, empty: np.concatenate(parts) if parts else empty
    counts = cat(counts, np.zeros(0, np.int32))
    pool_slot = {pid: n for n, pid in enumerate(pool_ids)}
    return dict(
        pool_id=np.array(pool_ids), pool_formula_start=np.array(pool_formula_start, dtype=np.int64),
        pool_cand_start=np.array(pool_cand_start, dtype=np.int64),
        formula=cat(formulae, np.zeros((0, elements), np.int16)), cand_formula=cat(which, np.zeros(0, np.int32)),
        cand_fps=cat(fps, np.zeros((0, inverse.FP_BITS // 8), np.uint8)),
        pair_query=cat(pair_query, np.zeros(0, np.int32)), pair_formula=cat(pair_formula, np.zeros(0, np.int32)),
        offset=np.concatenate([[0], np.cumsum(counts, dtype=np.int64)]),
        peaks=cat(peaks, np.zeros((0, elements), np.uint8)), inten=cat(inten, np.zeros(0, np.float32)),
        adduct=np.array([inverse.ADDUCTS.index(q['adduct']) if q['adduct'] in inverse.ADDUCTS else 0 for q in queries],
                        dtype=np.uint8),
        instrument=np.array([instrument_index(q.get('instrument_type')) for q in queries], dtype=np.uint8),
        energy=np.array([float('nan') if q.get('collision_energy') is None else float(q['collision_energy'])
                         for q in queries], dtype=np.float32),
        query_id=np.array([q['query_id'] for q in queries]),
        query_pool=np.array([pool_slot.get(q['candidate_pool_id'], -1) if q['adduct'] in inverse.ADDUCTS else -1
                             for q in queries], dtype=np.int32))


def padded(data, max_peaks):
    """Annotated peaks of all pairs as padded CPU tensors (peaks uint8 [N, K, E], inten [N, K], count [N])."""
    offset = data['offset']
    counts = np.diff(offset)
    n = len(counts)
    row = np.repeat(np.arange(n), counts)
    pos = np.arange(offset[-1]) - np.repeat(offset[:-1], counts)
    keep = pos < max_peaks
    peaks = np.zeros((n, max_peaks, data['peaks'].shape[1]), dtype=np.uint8)
    inten = np.zeros((n, max_peaks), dtype=np.float32)
    peaks[row[keep], pos[keep]] = data['peaks'][keep]
    inten[row[keep], pos[keep]] = data['inten'][keep]
    return torch.from_numpy(peaks), torch.from_numpy(inten), torch.from_numpy(np.minimum(counts, max_peaks).astype(np.int64))


class PoolStore:
    """(query, candidate formula) pairs of an input; ``data`` is the mapping made by ``build_store``."""

    def __init__(self, data, device, max_peaks=inverse.MAX_PEAKS):
        if not isinstance(data, dict):
            data = dict(np.load(data))
        self.device = device
        self.query_pool = data['query_pool']
        self.formula_start = data['pool_formula_start']
        self.cand_start = data['pool_cand_start']
        self.formula = torch.from_numpy(data['formula'].astype(np.int16)).to(device)
        self.cand_formula = torch.from_numpy(data['cand_formula'].astype(np.int64)).to(device)
        self.cand_fps = torch.from_numpy(data['cand_fps']).to(device)
        self.peaks, self.inten, self.count = padded(data, max_peaks)                       # stay on the CPU
        self.pair_query = torch.from_numpy(data['pair_query'].astype(np.int64))
        self.pair_formula = torch.from_numpy(data['pair_formula'].astype(np.int64))
        self.adduct = torch.from_numpy(data['adduct'].astype(np.int64))
        self.instrument = torch.from_numpy(data['instrument'].astype(np.int64))
        self.energy = torch.from_numpy(data['energy'])
        pools = len(self.formula_start) - 1
        order = np.argsort(self.query_pool, kind='stable')
        bounds = np.searchsorted(self.query_pool[order], np.arange(pools + 1))
        self.members = [order[bounds[s]:bounds[s + 1]] for s in range(pools)]
        sizes = np.array([len(m) for m in self.members], dtype=np.int64) * np.diff(self.formula_start)
        self.pair_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.queries = len(self.query_pool)

    @torch.no_grad()
    def logits(self, model, low, high, batch=4096, max_peaks=None, blank=False):
        out = []
        dev = self.device
        for start in range(low, high, batch):
            sl = slice(start, min(start + batch, high))
            q = self.pair_query[sl]
            peaks = self.peaks[sl].to(dev).long()
            inten = self.inten[sl].to(dev)
            count = self.count[sl].to(dev)
            if max_peaks:
                count = count.clamp(max=max_peaks)
            if blank:
                count = torch.zeros_like(count)
            mask = torch.arange(peaks.shape[1], device=dev).unsqueeze(0) < count.unsqueeze(1)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                y = model(self.formula[self.pair_formula[sl].to(dev)].long(), peaks * mask.unsqueeze(-1), inten * mask, mask,
                          self.adduct[q].to(dev), self.instrument[q].to(dev), self.energy[q].to(dev))
            out.append(y.float())
        return torch.cat(out)

    def groups(self, pools, budget):
        """Runs of consecutive pools holding at most ``budget`` pairs (a larger pool is its own run)."""
        todo = list(range(len(self.members))) if pools is None else list(pools)
        group, size = [], 0
        for s in todo:
            pairs = int(self.pair_start[s + 1] - self.pair_start[s])
            if group and (size + pairs > budget or s != group[-1] + 1):
                yield group
                group, size = [], 0
            group.append(s)
            size += pairs
        if group:
            yield group

    @torch.no_grad()
    def distances(self, model, pools=None, max_peaks=None, blank=False, budget=6000, pooled=False, batch=4096):
        """Per query: (cosine distance, cross-entropy) over the pool's candidates, in candidate order.

        ``pooled``: the predicted bit probabilities of all spectra of a pool are averaged (per
        candidate formula) before the comparison, so all queries of a pool share one vector.
        """
        cos, nll = [None] * self.queries, [None] * self.queries
        for group in self.groups(pools, budget):
            low, high = int(self.pair_start[group[0]]), int(self.pair_start[group[-1] + 1])
            logits = self.logits(model, low, high, batch=batch, max_peaks=max_peaks, blank=blank)
            for s in group:
                nq, nf = len(self.members[s]), int(self.formula_start[s + 1] - self.formula_start[s])
                if nq == 0 or nf == 0:
                    continue
                part = logits[int(self.pair_start[s]) - low:int(self.pair_start[s + 1]) - low].view(nq, nf, -1)
                if pooled:
                    part = torch.logit(torch.sigmoid(part).mean(0, keepdim=True).clamp(1e-6, 1 - 1e-6))
                cs = slice(int(self.cand_start[s]), int(self.cand_start[s + 1]))
                c, l = inverse.pool_distances(part, self.cand_formula[cs], inverse.unpack_bits(self.cand_fps[cs]))
                c, l = c.cpu().numpy(), l.cpu().numpy()
                for n, qi in enumerate(self.members[s]):
                    cos[qi], nll[qi] = (c[0], l[0]) if pooled else (c[n], l[n])
        return cos, nll

    @torch.no_grad()
    def ensemble_distances(self, models, power=1.0, budget=6000, batch=4096):
        """Per query: one cosine distance of the ensemble's pooled prediction, in candidate order.

        The bit probabilities are averaged over all spectra of a pool (per candidate formula) and
        over the models; the mean probability, raised to ``power``, is compared with the candidate
        bits (``inverse.power_distances``). All queries of a pool share the vector.
        """
        cos = [None] * self.queries
        for group in self.groups(None, budget):
            low, high = int(self.pair_start[group[0]]), int(self.pair_start[group[-1] + 1])
            logits = [self.logits(model, low, high, batch=batch) for model in models]
            for s in group:
                nq, nf = len(self.members[s]), int(self.formula_start[s + 1] - self.formula_start[s])
                if nq == 0 or nf == 0:
                    continue
                span = slice(int(self.pair_start[s]) - low, int(self.pair_start[s + 1]) - low)
                prob = torch.stack([torch.sigmoid(x[span].view(nq, nf, -1)).mean(0) for x in logits]).mean(0)
                cs = slice(int(self.cand_start[s]), int(self.cand_start[s + 1]))
                c = inverse.power_distances(prob, self.cand_formula[cs], inverse.unpack_bits(self.cand_fps[cs]), power)
                c = c.cpu().numpy()
                for qi in self.members[s]:
                    cos[qi] = c
            del logits
        return cos


class SetPools:
    """Pool-level inputs of the set model: all queries of a pool merged under every candidate formula."""

    def __init__(self, data, device, max_peaks=inverse.MAX_PEAKS):
        if not isinstance(data, dict):
            data = dict(np.load(data))
        self.device = device
        self.query_pool = data['query_pool']
        self.formula_start = data['pool_formula_start']
        self.cand_start = data['pool_cand_start']
        self.formula = torch.from_numpy(data['formula'].astype(np.int64)).to(device)
        self.cand_formula = torch.from_numpy(data['cand_formula'].astype(np.int64)).to(device)
        self.cand_fps = torch.from_numpy(data['cand_fps']).to(device)
        self.peaks, self.inten, self.count = padded(data, max_peaks)
        self.adduct = torch.from_numpy(data['adduct'].astype(np.int64))
        self.instrument = torch.from_numpy(data['instrument'].astype(np.int64))
        self.energy = torch.from_numpy(data['energy'])
        pools = len(self.formula_start) - 1
        order = np.argsort(self.query_pool, kind='stable')
        bounds = np.searchsorted(self.query_pool[order], np.arange(pools + 1))
        self.members = [order[bounds[s]:bounds[s + 1]] for s in range(pools)]
        sizes = np.array([len(m) for m in self.members], dtype=np.int64) * np.diff(self.formula_start)
        self.pair_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.queries = len(self.query_pool)

    def merged(self, s, subset=None):
        """Model inputs of pool ``s`` (one row per candidate formula) for the member positions ``subset``."""
        dev = self.device
        members = self.members[s]
        nq, nf = len(members), int(self.formula_start[s + 1] - self.formula_start[s])
        sl = slice(int(self.pair_start[s]), int(self.pair_start[s + 1]))
        k, e = self.peaks.shape[1], self.peaks.shape[2]
        peaks = self.peaks[sl].view(nq, nf, k, e)
        inten = self.inten[sl].view(nq, nf, k)
        count = self.count[sl].view(nq, nf)
        if subset is not None:
            peaks, inten, count, members = peaks[subset], inten[subset], count[subset], members[subset]
            nq = len(members)
        peaks = peaks.to(dev).permute(1, 0, 2, 3).reshape(nf, nq * k, e).long()
        inten = inten.to(dev).permute(1, 0, 2).reshape(nf, nq * k)
        valid = (torch.arange(k, device=dev).view(1, 1, k) < count.to(dev).permute(1, 0).unsqueeze(-1)).reshape(nf, nq * k)
        adduct = self.adduct[members].to(dev)
        channel = adduct.view(1, nq, 1).expand(nf, nq, k).reshape(nf, nq * k)
        spectra = torch.stack([(adduct == 0).sum(), (adduct == 1).sum()]).float().unsqueeze(0).expand(nf, 2)
        merged, channels, mask = inverse.merge_sets(peaks, inten, channel, valid, spectra)
        if merged.shape[1] < inverse.SET_PEAKS:
            pad = inverse.SET_PEAKS - merged.shape[1]
            merged = F.pad(merged, (0, 0, 0, pad))
            channels = F.pad(channels, (0, 0, 0, pad))
            mask = F.pad(mask, (0, pad))
        instrument = self.instrument[members]
        instrument = int(instrument[0]) if bool((instrument == instrument[0]).all()) else len(inverse.INSTRUMENTS)
        energy = self.energy[members]
        energy = float(energy[~torch.isnan(energy)].mean()) if bool((~torch.isnan(energy)).any()) else float('nan')
        root = self.formula[int(self.formula_start[s]):int(self.formula_start[s + 1])]
        return (root, merged, channels, mask, spectra, torch.full((nf,), instrument, device=dev, dtype=torch.long),
                torch.full((nf,), energy, device=dev))

    @torch.no_grad()
    def run(self, model, jobs, budget=4096):
        """jobs: list of (pool, subset or None). Returns one cosine-distance vector [candidates] per job."""
        out = [None] * len(jobs)
        pending, rows = [], 0
        dev = self.device

        def flush():
            nonlocal pending, rows
            if not pending:
                return
            inputs = [torch.cat(x) for x in zip(*[p[2] for p in pending])]
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                logits = model(*inputs).float()
            low = 0
            for index, s, parts in pending:
                nf = parts[0].shape[0]
                cs = slice(int(self.cand_start[s]), int(self.cand_start[s + 1]))
                cos, _ = inverse.pool_distances(logits[low:low + nf].unsqueeze(0), self.cand_formula[cs],
                                                inverse.unpack_bits(self.cand_fps[cs]))
                out[index] = cos[0].cpu().numpy()
                low += nf
            pending, rows = [], 0

        for index, (s, subset) in enumerate(jobs):
            if int(self.formula_start[s + 1] - self.formula_start[s]) == 0:
                out[index] = np.ones(int(self.cand_start[s + 1] - self.cand_start[s]), dtype=np.float32)
                continue
            parts = self.merged(s, subset)
            pending.append((index, s, parts))
            rows += parts[0].shape[0]
            if rows >= budget:
                flush()
        flush()
        return out

    def evaluate(self, model, target, pools=None):
        """Hit@1 (query weighted): all spectra of a pool merged / every spectrum alone / mean of the single distances."""
        todo = list(range(len(self.members))) if pools is None else list(pools)
        merged = self.run(model, [(s, None) for s in todo])
        singles = self.run(model, [(s, np.array([n])) for s in todo for n in range(len(self.members[s]))])
        hit_set = hit_ind = hit_mean = total = 0
        low = 0
        for s, vector in zip(todo, merged):
            members = self.members[s]
            t = target[members[0]]
            own = np.stack(singles[low:low + len(members)])
            low += len(members)
            hit_set += len(members) * int(np.argmin(vector) == t)
            hit_ind += int((np.argmin(own, axis=1) == t).sum())
            hit_mean += len(members) * int(np.argmin(own.mean(0)) == t)
            total += len(members)
        return {'set': hit_set / total, 'ind': hit_ind / total, 'mean': hit_mean / total}


def build_model(member, device):
    model = getattr(inverse, member.get('class', 'FormulaFormer'))(**member['config'])
    model.load_state_dict(member['ema'])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device).eval()


def load_model(path, device):
    return build_model(torch.load(path, map_location='cpu', weights_only=True), device)


def run(queries, pools, members, options, device, workers, log=None, data=None):
    """Inverse-branch cosine distances per query (candidate order; None when the query is not covered).

    ``members`` are exported checkpoints ({'ema', 'config', 'class'}); their distances are averaged.
    ``options['pooled']``: average the predicted fingerprints of all spectra sharing a candidate pool.
    ``options['score']`` = ``{"members": "probability", "power": g}``: instead of averaging the
    members' distances, average their pooled bit probabilities and take one cosine distance of
    the mean probability raised to ``g`` (needs ``pooled`` and FormulaFormer members).
    ``options['input']`` (optional): ``top_peaks`` / ``max_peaks`` of ``build_store`` and the merging
    of ``merged_queries``.
    ``data``: candidate store of ``build_store`` when the caller already made it (with that input).
    """
    started = time.monotonic()
    shape = options.get('input') or {}
    max_peaks = int(shape.get('max_peaks', inverse.MAX_PEAKS))
    if data is None:
        data = build_store(merged_queries(queries, shape)[0] if shape else queries, pools, workers,
                           top_peaks=int(shape.get('top_peaks', 50)), max_peaks=max_peaks)
    if log:
        log('inverse_annotated', pools=int(len(data['pool_id'])), pairs=int(len(data['offset']) - 1),
            formulae=int(data['pool_formula_start'][-1]), unsupported_candidates=int((data['cand_formula'] < 0).sum()),
            seconds=time.monotonic() - started)
    total = [None] * len(queries)
    batch = int(options.get('batch', 2048))
    score = options.get('score')
    if score:
        if score.get('members') != 'probability' or not options.get('pooled', False):
            raise ValueError(f'unsupported inverse score {score!r}')
        models = [build_model(member, device) for member in members]
        if any(isinstance(model, inverse.SetFormer) for model in models):
            raise ValueError('the probability-mean score needs FormulaFormer members')
        store = PoolStore(data, device, max_peaks=max_peaks)
        cos = store.ensemble_distances(models, power=float(score.get('power', 1.0)), batch=batch)
        del models, store
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return [None if vector is None else vector.astype(np.float64) for vector in cos]
    for member in members:
        model = build_model(member, device)
        if isinstance(model, inverse.SetFormer):
            store = SetPools(data, device, max_peaks=max_peaks)
            merged = store.run(model, [(s, None) for s in range(len(store.members))], budget=batch)
            cos = [None] * len(queries)
            for s, vector in enumerate(merged):
                for qi in store.members[s]:
                    cos[qi] = vector
        else:
            store = PoolStore(data, device, max_peaks=max_peaks)
            cos, _ = store.distances(model, pooled=bool(options.get('pooled', False)), batch=batch)
        for index, vector in enumerate(cos):
            if vector is not None:
                vector = vector.astype(np.float64)
                total[index] = vector if total[index] is None else total[index] + vector
        del model, store
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return [None if t is None else t / len(members) for t in total]
