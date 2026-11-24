"""Stores of the inverse branch on the GPU (see ``prepare_inv.py``) and batch construction."""
import numpy as np
import torch

H_INDEX = 7                       # inverse.H
RDBE_SIGN = None                  # set by the trainer from inverse.RDBE_SIGN when the noise augmentation is on
NOISE_DELTAS = None               # (D, elements) long: small formula steps of the 'near' noise peaks (analysis/noise_deltas.py)
NOISE_DELTA_WEIGHTS = None        # (D,) float: their train-fold frequencies
RANK_KEEP = None                  # (groups, max_peaks) float: share of simulated peaks of rank r found in the measured row (analysis/rank_keep.py)
SODIUM_INDEX = 1                  # inverse.ADDUCTS.index('[M+Na]+')


def load_padded(path, device, max_peaks=24, pad_to=None):
    """``pad_to`` (E73): padded columns when larger than ``max_peaks`` (the strongest ``max_peaks`` peaks are kept)."""
    cols = max(int(pad_to or 0), max_peaks)
    data = np.load(path)
    offset = data['offset']
    counts = np.diff(offset)
    n, width = len(counts), data['peaks'].shape[1]
    row = np.repeat(np.arange(n), counts)
    pos = np.arange(offset[-1]) - np.repeat(offset[:-1], counts)
    keep = pos < max_peaks
    peaks = np.zeros((n, cols, width), dtype=np.uint8)
    inten = np.zeros((n, cols), dtype=np.float32)
    peaks[row[keep], pos[keep]] = data['peaks'][keep]
    inten[row[keep], pos[keep]] = data['inten'][keep]
    store = {'root': torch.from_numpy(data['root'].astype(np.int16)), 'peaks': torch.from_numpy(peaks),
             'inten': torch.from_numpy(inten), 'count': torch.from_numpy(np.minimum(counts, max_peaks).astype(np.int16)),
             'adduct': torch.from_numpy(data['adduct']), 'instrument': torch.from_numpy(data['instrument']),
             'energy': torch.from_numpy(data['energy']), 'mol': torch.from_numpy(data['mol'].astype(np.int64)),
             'fps': torch.from_numpy(data['fps'])}
    return {k: v.to(device) for k, v in store.items()}


def add_groups(store):
    """E72: rows of the same molecule, adduct and instrument form a group (``gorder`` / ``gstart`` / ``gsize``)."""
    key = store['mol'].long() * 16 + store['adduct'].long() * 4 + store['instrument'].long()
    order = torch.argsort(key, stable=True)
    ordered = key[order]
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    run = torch.cumsum(first.long(), 0) - 1
    starts = torch.nonzero(first).squeeze(1)
    sizes = torch.diff(torch.cat([starts, torch.tensor([len(key)], device=key.device)]))
    store['gorder'] = order
    store['gstart'] = torch.empty_like(key)
    store['gstart'][order] = starts[run]
    store['gsize'] = torch.empty_like(key)
    store['gsize'][order] = sizes[run]
    return {'groups': int(len(starts)), 'rows_in_groups_of_2_or_more': int((store['gsize'] > 1).sum())}


MERGE_HASH = torch.randint(1, 2 ** 40, (64,), generator=torch.Generator().manual_seed(72), dtype=torch.int64) * 2 + 1


def merge_rows(store, index, rate, most, mean_raw, rand):
    """E72: union spectrum of a row and up to ``most`` - 1 random rows of its group (same molecule, adduct, instrument).

    What ``analysis/recur_store.py --mode merged`` does to the spectra sharing a candidate pool at inference: equal
    sub-formulae are one peak, intensity = mean over the merged spectra (of the raw max-normalised intensity when
    ``mean_raw``, else of its stored square root), the k strongest peaks kept, strongest = 1. The energy is kept only
    when all merged spectra share it. A row is merged with probability ``rate`` (otherwise it is returned unchanged).
    """
    b = len(index)
    k, width = store['peaks'].shape[1], store['peaks'].shape[2]
    device = index.device
    apply = rand(b) < rate
    number = 2 + (rand(b) * (most - 1)).long().clamp(max=most - 2)
    size = store['gsize'][index]
    pick = store['gstart'][index].unsqueeze(1) + torch.minimum((rand(b, most) * size.unsqueeze(1)).long(), size.unsqueeze(1) - 1)
    partner = store['gorder'][pick]
    partner[:, 0] = index
    use = (torch.arange(most, device=device).unsqueeze(0) < number.unsqueeze(1)) & apply.unsqueeze(1)
    use[:, 0] = True
    live = (torch.arange(k, device=device).view(1, 1, k) < store['count'][partner].long().unsqueeze(-1)) & use.unsqueeze(-1)
    value = store['inten'][partner].float() * live
    if mean_raw:
        value = value ** 2
    value = value.reshape(b, most * k)
    formula = store['peaks'][partner].long().reshape(b, most * k, width)
    key = (formula * MERGE_HASH[:width].to(device)).sum(-1)
    key = torch.where(value > 0, key, torch.full_like(key, torch.iinfo(torch.int64).max))
    order = key.argsort(dim=1)
    key, value = torch.gather(key, 1, order), torch.gather(value, 1, order)
    formula = torch.gather(formula, 1, order.unsqueeze(-1).expand(-1, -1, width))
    first = torch.ones_like(key, dtype=torch.bool)
    first[:, 1:] = key[:, 1:] != key[:, :-1]
    run = first.long().cumsum(1) - 1
    total = torch.zeros_like(value).scatter_add_(1, run, value) / use.sum(1, keepdim=True)
    lead = torch.zeros_like(formula).scatter_(1, run.unsqueeze(-1).expand(-1, -1, width), formula)
    top = total.argsort(dim=1, descending=True, stable=True)[:, :k]
    inten = torch.gather(total, 1, top)
    peaks = torch.gather(lead, 1, top.unsqueeze(-1).expand(-1, -1, width))
    inten = inten / inten.amax(1, keepdim=True).clamp(min=1e-12)
    if mean_raw:
        inten = inten.sqrt()
    energy = store['energy'][partner].float()
    same = ((energy == energy[:, :1]) | ~use).all(1)
    energy = torch.where(same, energy[:, 0], torch.full_like(energy[:, 0], float('nan')))
    merged = apply & (use.sum(1) > 1)
    return merged, peaks, inten, (inten > 0).sum(1), energy


def batch_of(store, index, augment=None, generator=None):
    """Model inputs of the rows ``index``. ``augment``: dict(peak_drop, min_keep, jitter, energy_drop, instrument_drop)."""
    root = store['root'][index].long()
    peaks = store['peaks'][index].long()
    inten = store['inten'][index].float()
    count = store['count'][index].long()
    adduct = store['adduct'][index].long()
    instrument = store['instrument'][index].long()
    energy = store['energy'][index].float()
    b, k = inten.shape
    device = inten.device
    if augment and augment.get('merge_rate', 0) > 0:
        merged, m_peaks, m_inten, m_count, m_energy = merge_rows(
            store, index, augment['merge_rate'], int(augment['merge_max']), bool(augment.get('merge_mean_raw', True)),
            lambda *shape: torch.rand(*shape, device=device, generator=generator))
        peaks = torch.where(merged.view(b, 1, 1), m_peaks, peaks)
        inten = torch.where(merged.view(b, 1), m_inten, inten)
        count = torch.where(merged, m_count, count)
        energy = torch.where(merged, m_energy, energy)
    mask = torch.arange(k, device=device).unsqueeze(0) < count.unsqueeze(1)
    if augment:
        rand = lambda *shape: torch.rand(*shape, device=device, generator=generator)
        # truncate to a random number of strongest peaks, then drop peaks at a per-sample rate
        if augment.get('truncate', 0) > 0:
            cut = rand(b) < augment['truncate']
            limit = (augment['min_keep'] + rand(b) * (k + 1 - augment['min_keep'])).long()
            limit = torch.where(cut, limit, torch.full_like(limit, k))
            mask = mask & (torch.arange(k, device=device).unsqueeze(0) < limit.unsqueeze(1))
        if augment.get('peak_drop', 0) > 0:
            rate = rand(b, 1) * augment['peak_drop']
            kept = mask & (rand(b, k) >= rate)
            mask = torch.where(kept.any(1, keepdim=True), kept, mask)
        if augment.get('rank_drop', 0) > 0:
            # E70: thin a simulated row the way a measurement does - a peak of intensity rank r (the stores are
            # sorted) survives with the train-fold share of such peaks found in the measured row, at a per-sample
            # strength in [0, rank_drop] (1 = the measured share)
            group = torch.where(adduct == SODIUM_INDEX, 2, torch.where(torch.isnan(energy), 1, 0))
            keep = 1 - rand(b, 1) * augment['rank_drop'] * (1 - RANK_KEEP.to(device)[group][:, :k])
            kept = mask & (rand(b, k) < keep)
            mask = torch.where(kept.any(1, keepdim=True), kept, mask)
        if augment.get('jitter', 0) > 0:
            noise = torch.randn(b, k, device=device, generator=generator) * augment['jitter']
            inten = inten * torch.exp(noise)
            if augment.get('renorm'):          # E70 (strong jitter): the strongest kept peak is 1 again, as in a measured spectrum
                inten = inten / (inten * mask).amax(1, keepdim=True).clamp(min=1e-6)
            inten = inten.clamp(max=1.0)
        if augment.get('noise_rate', 0) > 0:
            # E68: spurious annotated peaks (chimeric / noise peaks of real spectra get a sub-formula of the
            # candidate formula whenever one fits the mass). A random sub-composition of the root: a shared size
            # fraction plus per-element scatter, hydrogens uniform up to the annotation's RDBE bound; the
            # strongest k peaks of the union are kept, as for a real spectrum.
            n_max = int(augment['noise_max'])
            width = root.shape[1]
            apply = rand(b) < augment['noise_rate']
            number = (1 + (rand(b) * n_max).long()).clamp(max=n_max) * apply
            frac = rand(b, n_max, 1)
            scatter = torch.randn(b, n_max, width, device=device, generator=generator) * augment.get('noise_scatter', 0.35)
            noise = torch.round((frac + scatter).clamp(0, 1) * root.unsqueeze(1).float())
            noise[..., H_INDEX] = 0
            sign = torch.as_tensor(RDBE_SIGN, dtype=torch.float32, device=device)
            hmax = torch.minimum((2 + noise @ sign).clamp(min=0), root[:, H_INDEX].float().unsqueeze(1))
            heavy = noise.sum(-1) > 0
            noise[..., H_INDEX] = torch.floor(rand(b, n_max) * (hmax + 1)).clamp(max=hmax)
            if augment.get('noise_near', 0) > 0:
                # E70: a share of the spurious peaks is a small step away from one of the row's kept peaks, as the
                # measured peaks that a simulation lacks usually are (steps and frequencies: train-fold table)
                deltas, weights = NOISE_DELTAS.to(device), NOISE_DELTA_WEIGHTS.to(device)
                valid = mask.float()
                src = torch.multinomial(valid + (valid.sum(1, keepdim=True) == 0).float(), n_max, replacement=True, generator=generator)
                step = torch.multinomial(weights.unsqueeze(0).expand(b, -1), n_max, replacement=True, generator=generator)
                cand = torch.gather(peaks, 1, src.unsqueeze(-1).expand(-1, -1, width)) + deltas[step]
                ok = (cand >= 0).all(-1) & (cand <= root.unsqueeze(1)).all(-1) & mask.any(1, keepdim=True)
                ok &= (cand.sum(-1) - cand[..., H_INDEX]) > 0
                ok &= ~((cand.unsqueeze(2) == peaks.unsqueeze(1)).all(-1) & mask.unsqueeze(1)).any(-1)
                use = rand(b, n_max) < augment['noise_near']
                noise = torch.where((use & ok).unsqueeze(-1), cand.float(), noise)
                heavy = torch.where(use, ok, heavy)
            n_inten = augment.get('noise_floor', 0.05) + (1 - augment.get('noise_floor', 0.05)) * rand(b, n_max) ** augment.get('noise_shape', 2.0)
            n_mask = (torch.arange(n_max, device=device).unsqueeze(0) < number.unsqueeze(1)) & heavy
            all_inten = torch.cat([inten * mask, n_inten * n_mask], dim=1)
            order = all_inten.argsort(dim=1, descending=True)[:, :k]
            peaks = torch.gather(torch.cat([peaks, noise.long()], dim=1), 1, order.unsqueeze(-1).expand(-1, -1, width))
            inten = torch.gather(all_inten, 1, order)
            mask = inten > 0
        if augment.get('energy_drop', 0) > 0:
            energy = torch.where(rand(b) < augment['energy_drop'], torch.full_like(energy, float('nan')), energy)
        if augment.get('instrument_drop', 0) > 0:
            instrument = torch.where(rand(b) < augment['instrument_drop'], torch.full_like(instrument, 2), instrument)
    inten = inten * mask
    peaks = peaks * mask.unsqueeze(-1)
    return root, peaks, inten, mask, adduct, instrument, energy
