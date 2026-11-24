#!/usr/bin/env python3
"""Rank candidate pools with train-fold GLACIER forward simulators.

Pipeline (no fitting, no network, no development data):

1. Parse queries and pools. Every query gets an acquisition condition
   (adduct, instrument class, integer-rounded collision energy or "missing").
2. Canonicalize every candidate once and check the simulator's structure
   support (parsable, supported elements, at most 100 heavy atoms).
3. Deduplicate simulations by (canonical SMILES, adduct, instrument, energy).
4. Featurize in CPU workers, simulate on the GPU with each ensemble member and
   keep the strongest ``sparse_k`` predicted peaks per simulation.
5. Score every query against its pool with the Jensen-Shannon spectral
   distance used by the GLACIER retrieval protocol (0.01 Da bins).
6. Optionally pool evidence across the spectra that reference the same
   candidate pool (``pool_aggregation`` in the model configuration) and, before
   that, across related pools of the input (``consensus``, see consensus.py).
7. Write one complete ranking per query; ties are broken by candidate id.
"""

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

PACKAGE = Path(__file__).resolve().parent
EPS = 1e-22


def log(event, **values):
    print(json.dumps(dict(event=event, **values)), file=sys.stderr, flush=True)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


# --------------------------------------------------------------------------
# structures
# --------------------------------------------------------------------------

def canonical_support(smiles):
    """Canonical heavy-atom SMILES and atom count, or None outside model support."""
    from rdkit import Chem
    from ms_pred.common import chem_utils
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() not in chem_utils.VALID_ATOM_NUM:
                return None
        mol = Chem.RemoveHs(mol)
        count = mol.GetNumAtoms()
        if count < 1 or count > 100:
            return None
        return Chem.MolToSmiles(mol), count
    except Exception:
        return None


def _canonical_chunk(chunk):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [canonical_support(s) for s in chunk]


def round_energy(value):
    """Training trees store the collision energy rounded to an integer."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(f'{float(value):.0f}')


# --------------------------------------------------------------------------
# observed spectra (GLACIER retrieval preprocessing)
# --------------------------------------------------------------------------

def observed_peaks(query, max_peaks=50, threshold=0.001, precursor_window=None, dtype=np.float32):
    mzs = np.asarray(query['mzs'], dtype=dtype)
    intensities = np.asarray(query['intensities'], dtype=dtype)
    keep = (mzs <= float(query['precursor_mz']) + 1) & (intensities > 0)
    if precursor_window is not None:
        # fragment-only view: the precursor region is excluded from the comparison
        keep &= mzs < float(query['precursor_mz']) - float(precursor_window)
    mzs, intensities = mzs[keep], intensities[keep]
    if intensities.size == 0:
        return None
    intensities = np.sqrt(intensities / float(intensities.max()))
    strongest = np.argsort(intensities)[::-1][:max_peaks]
    mzs, intensities = mzs[strongest], intensities[strongest]
    above = intensities > threshold
    if not above.any():
        return None
    return mzs[above], intensities[above]


def observed_bins(peaks, num_bins, upper_limit):
    """Max-pooled sparse bins, normalized to a distribution."""
    mzs, intensities = peaks
    scale = np.float32((num_bins - 1) / upper_limit)
    index = np.floor(mzs * scale).astype(np.int64) + 1
    valid = (index >= 0) & (index < num_bins)
    index, intensities = index[valid], intensities[valid]
    if index.size == 0:
        return None
    unique, inverse = np.unique(index, return_inverse=True)
    values = np.zeros(len(unique), dtype=np.float32)
    np.maximum.at(values, inverse, intensities)
    positive = values > 0
    unique, values = unique[positive], values[positive]
    total = float(values.sum())
    if total <= 0:
        return None
    return unique, values / total


# --------------------------------------------------------------------------
# simulation tasks
# --------------------------------------------------------------------------

class Plan:
    """Deduplicated simulation plan for one input."""

    def __init__(self, queries, pools, workers, instrument_index, supported_adducts):
        import multiprocessing as mp
        started = time.monotonic()
        self.queries = queries
        self.pools = pools
        smiles = sorted({c['smiles'] for cands in pools.values() for c in cands})
        chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
        if workers > 1 and len(chunks) > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                parts = pool.map(_canonical_chunk, chunks)
        else:
            parts = [_canonical_chunk(c) for c in chunks]
        canon = dict(zip(smiles, (r for part in parts for r in part)))
        log('canonicalized', unique_candidates=len(smiles),
            unsupported=sum(v is None for v in canon.values()), seconds=time.monotonic() - started)

        # groups: queries sharing pool and acquisition condition share simulations
        self.groups = OrderedDict()      # (pool, adduct, instrument, energy) -> group dict
        self.query_group = []            # per query: group key or None (unsupported adduct)
        for q in queries:
            adduct = q['adduct']
            if adduct not in supported_adducts or q['candidate_pool_id'] not in pools:
                self.query_group.append(None)
                continue
            key = (q['candidate_pool_id'], adduct, instrument_index(q.get('instrument_type')),
                   round_energy(q.get('collision_energy')))
            self.groups.setdefault(key, {'queries': []})['queries'].append(len(self.query_group))
            self.query_group.append(key)

        mol_index, task_index = {}, {}
        self.mol_smiles, self.mol_adduct, self.mol_atoms = [], [], []
        task_mol, task_inst, task_energy = [], [], []
        for (pool_id, adduct, inst, energy), group in self.groups.items():
            rows = np.full(len(pools[pool_id]), -1, dtype=np.int64)
            for position, cand in enumerate(pools[pool_id]):
                info = canon[cand['smiles']]
                if info is None:
                    continue
                mol_key = (info[0], adduct)
                mol = mol_index.get(mol_key)
                if mol is None:
                    mol = mol_index[mol_key] = len(self.mol_smiles)
                    self.mol_smiles.append(info[0])
                    self.mol_adduct.append(adduct)
                    self.mol_atoms.append(info[1])
                task_key = (mol, inst, energy)
                task = task_index.get(task_key)
                if task is None:
                    task = task_index[task_key] = len(task_mol)
                    task_mol.append(mol)
                    task_inst.append(inst)
                    task_energy.append(float('nan') if energy is None else energy)
                rows[position] = task
            group['tasks'] = rows
        self.task_mol = np.asarray(task_mol, dtype=np.int64)
        self.task_inst = np.asarray(task_inst, dtype=np.int64)
        self.task_energy = np.asarray(task_energy, dtype=np.float32)
        self.mol_atoms = np.asarray(self.mol_atoms, dtype=np.int64)
        energy_key = np.where(np.isnan(self.task_energy), -1.0, self.task_energy)
        atoms = self.mol_atoms[self.task_mol] if len(self.task_mol) else np.zeros(0, dtype=np.int64)
        self.order = np.lexsort((energy_key, self.task_inst, self.task_mol, atoms))
        log('planned', queries=len(queries), groups=len(self.groups), molecules=len(self.mol_smiles),
            simulations=len(self.task_mol), seconds=time.monotonic() - started)


class TaskBatches:
    """Map-style dataset whose items are whole collated batches of simulations."""

    def __init__(self, plan, batch_size, model_config, cache_size=2048):
        self.plan = plan
        self.batches = [plan.order[i:i + batch_size] for i in range(0, len(plan.order), batch_size)]
        self.model_config = model_config
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.processor = None

    def __len__(self):
        return len(self.batches)

    def _features(self, mol):
        if mol in self.cache:
            self.cache.move_to_end(mol)
            return self.cache[mol]
        if self.processor is None:
            from rdkit import RDLogger
            RDLogger.DisableLog('rdApp.*')
            from fastfeat import CompactProcessor
            self.processor = CompactProcessor(
                pe_embed_k=self.model_config['pe_embed_k'], root_encode='graphormer',
                embed_elem_group=self.model_config['embed_elem_group'],
                multi_hop_max_dist=self.model_config['multi_hop_max_dist'])
        try:
            tree = {'root_canonical_smiles': self.plan.mol_smiles[mol], 'adduct': self.plan.mol_adduct[mol],
                    'collision_energy': 0.0}
            feat = self.processor.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
        except Exception:
            feat = None
        self.cache[mol] = feat
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return feat

    def __getitem__(self, index):
        import torch
        from ms_pred import common
        from fastfeat import collate_compact
        plan = self.plan
        items, kept = [], []
        for task in self.batches[index]:
            mol = int(plan.task_mol[task])
            feat = self._features(mol)
            if feat is None:
                continue
            item = dict(feat)
            item['collision_energy'] = float(plan.task_energy[task])
            item.update(name=str(int(task)), adduct=common.ion2onehot_pos[plan.mol_adduct[mol]],
                        precursor=0.0, instrument=int(plan.task_inst[task]))
            items.append(item)
            kept.append(int(task))
        if not items:
            return None
        try:
            batch = collate_compact(items)
        except Exception:
            return None
        batch['task_index'] = torch.tensor(kept, dtype=torch.long)
        return batch


def load_members(paths):
    """Simulator members, inverse-branch members, train-fold library and intact-ion error model of the bundle(s)."""
    import torch
    members, inverse_members, library, ion = [], [], None, None
    for path in paths:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        members.extend(saved['members'] if 'members' in saved else [saved])
        inverse_members.extend(saved.get('inverse', []))
        library = saved.get('library', library)
        ion = saved.get('ion', ion)
    return members, inverse_members, library, ion


def build_model(member, device):
    from ms_pred.glacier.joint_model import JointModel
    model = JointModel(**member['hyper_parameters'])
    model.load_state_dict(member['state_dict'], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def predict_topk(model, batch, k):
    """Strongest k predicted (mass, sqrt-intensity) rows per simulation."""
    import torch
    pred = model.forward(
        batch['graphormer_input'], batch['num_atoms'], batch['adducts'], batch['collision_engs'],
        root_form_vecs=batch['root_form_vecs'], masses=batch['masses'],
        adduct_mass_shifts=batch['adduct_mass_shifts'], atom_form_vecs=batch['atom_form_vecs'],
        adj_matrices=batch['adj_matrices'], atom_hs=batch['atom_hs'], total_hs=batch['total_hs'],
        instruments=batch['instruments'] if model.embed_instrument else None)
    output = pred['inten_pred_end_to_end']['output']
    count = pred['frags_pred']['fragment_count']
    size, rows, _ = output.shape
    shifts = batch['adduct_mass_shifts'].shape[1] * model.output_size
    valid = torch.arange(rows, device=output.device).unsqueeze(0) < (count * shifts).unsqueeze(1)
    intens = output[:, :, 1].masked_fill(~valid, float('-inf'))
    top, index = torch.topk(intens, k=min(k, rows), dim=1)
    mass = torch.gather(output[:, :, 0], 1, index)
    good = torch.isfinite(top) & (top > 0)
    top = torch.where(good, top, torch.zeros_like(top))
    mass = torch.where(good, mass, torch.zeros_like(mass))
    if top.shape[1] < k:
        pad = torch.zeros(size, k - top.shape[1], device=top.device, dtype=top.dtype)
        top, mass = torch.cat([top, pad], 1), torch.cat([mass, pad], 1)
    return mass.float(), top.float()


def simulate(plan, members, config, workers, device):
    """Return (masses[M,T,K], intensities[M,T,K], done[T]) for M ensemble members."""
    import torch
    from torch.utils.data import DataLoader
    from fastfeat import expand_graphormer
    k = int(config['sparse_k'])
    total = len(plan.task_mol)
    member_states, members = members, len(members)
    masses = np.zeros((members, total, k), dtype=np.float32)
    intens = np.zeros((members, total, k), dtype=np.float16)
    done = np.zeros(total, dtype=bool)
    if total == 0:
        return masses, intens, done
    dataset = TaskBatches(plan, int(config['inference_batch_size']), config['model'])
    # Fork the featurization workers before any CUDA state exists.
    loader = DataLoader(dataset, batch_size=None, shuffle=False, num_workers=workers,
                        multiprocessing_context='fork' if workers else None,
                        prefetch_factor=4 if workers else None)
    iterator = iter(loader)
    models = [build_model(member, device) for member in member_states]
    started = time.monotonic()
    finished = 0
    autocast = bool(config.get('autocast', False))
    with torch.inference_mode():
        for number, batch in enumerate(iterator, 1):
            if batch is None:
                continue
            index = batch.pop('task_index').numpy()
            compact = {key: value.to(device, non_blocking=True)
                       for key, value in batch.pop('graphormer_compact').items()}
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            batch['graphormer_input'] = expand_graphormer(compact)
            for member, model in enumerate(models):
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast):
                    mass, top = predict_topk(model, batch, k)
                masses[member, index] = mass.cpu().numpy()
                intens[member, index] = top.cpu().numpy().astype(np.float16)
            done[index] = True
            finished += len(index)
            if number % 500 == 0:
                elapsed = time.monotonic() - started
                log('simulating', finished=finished, total=total, seconds=elapsed,
                    per_second=finished / max(elapsed, 1e-9))
    log('simulated', finished=finished, total=total, failed=int(total - done.sum()),
        seconds=time.monotonic() - started)
    del models
    torch.cuda.empty_cache()
    return masses, intens, done


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def merged_prediction(mass, inten, num_bins, upper_limit):
    """Add-pooled sparse bins per row: (bins[C,K], probabilities[C,K], entropy[C], usable[C])."""
    import torch
    scale = (num_bins - 1) / upper_limit
    bins = torch.floor(mass * scale).long() + 1
    valid = (inten > 0) & (bins >= 0) & (bins < num_bins)
    inten = torch.where(valid, inten, torch.zeros_like(inten))
    bins = torch.where(valid, bins, torch.full_like(bins, num_bins))  # invalid rows sort last
    bins, order = torch.sort(bins, dim=1)
    inten = torch.gather(inten, 1, order)
    fresh = torch.ones_like(bins, dtype=torch.bool)
    fresh[:, 1:] = bins[:, 1:] != bins[:, :-1]
    slot = torch.cumsum(fresh.long(), dim=1) - 1
    pooled = torch.zeros_like(inten).scatter_add_(1, slot, inten)
    pooled_bins = torch.full_like(bins, num_bins).scatter_(1, slot, bins)
    pooled = torch.where(pooled_bins < num_bins, pooled, torch.zeros_like(pooled))
    total = pooled.sum(1, keepdim=True)
    usable = total.squeeze(1) > 0
    prob = pooled / total.clamp_min(1e-30)
    entropy = -(prob * torch.log(prob + EPS)).sum(1)
    return pooled_bins, prob, entropy, usable


def js_distance(pred, q_dense, q_bins, q_values, num_bins):
    """Jensen-Shannon distance of every candidate row to one observed distribution."""
    import torch
    bins, prob, h_pred, usable = pred
    q_dense[q_bins] = q_values
    padded = torch.cat([q_dense, q_dense.new_zeros(1)])
    q_at = padded[bins]                                   # [C,K]; zero where unmatched
    present = prob > 0
    mix = (prob + q_at) / 2
    h_mix = -(torch.where(present, mix, torch.zeros_like(mix)) * torch.log(mix + EPS)).sum(1)
    half = q_values / 2
    h_mix = h_mix - (half * torch.log(half + EPS)).sum()
    matched = torch.where(present, q_at / 2, torch.zeros_like(q_at))
    h_mix = h_mix + (matched * torch.log(matched + EPS)).sum(1)
    h_true = -(q_values * torch.log(q_values + EPS)).sum()
    distance = (2 * h_mix - h_pred - h_true) / math.log(4)
    q_dense[q_bins] = 0
    return torch.where(usable, distance, torch.ones_like(distance))


def matched_cells(mass, prob, obs_mz, tolerance):
    """Predicted probability assigned to every observed peak: [C,P] (row sums at most one).

    Every predicted peak (mass, prob [C,K]; prob rows sum to one, or to zero for a row without
    a usable prediction) is assigned to the nearest observed peak (obs_mz, tolerance [P]) when
    it lies within that peak's tolerance.
    """
    import torch
    error, nearest = (mass.unsqueeze(2) - obs_mz.view(1, 1, -1)).abs().min(dim=2)       # [C,K]
    matched = (error <= tolerance[nearest]) & (prob > 0)
    at_observed = torch.zeros(mass.shape[0], obs_mz.shape[0], device=mass.device, dtype=prob.dtype)
    at_observed.scatter_add_(1, nearest, torch.where(matched, prob, torch.zeros_like(prob)))
    return at_observed


def cells_distance(at_observed, obs_q):
    """Jensen-Shannon distance of matched predictions [C,P] to the observed spectrum obs_q [P].

    The divergence is taken over the observed peaks; the predicted intensity that matches no
    observed peak forms its own outcome (it adds (u / 2) log 2). Range [0, 1].
    """
    import torch
    unmatched = (1.0 - at_observed.sum(1)).clamp_min(0)
    q = obs_q.view(1, -1)
    mix = (at_observed + q) / 2
    divergence = (-(mix * torch.log(mix + EPS)) + 0.5 * at_observed * torch.log(at_observed + EPS)
                  + 0.5 * q * torch.log(q + EPS)).sum(1)
    return (divergence + 0.5 * unmatched * math.log(2)) / math.log(2)


def matched_distance(mass, prob, usable, obs_mz, obs_q, tolerance):
    """Tolerance-matched Jensen-Shannon distance of every candidate row to one observed spectrum."""
    import torch
    distance = cells_distance(matched_cells(mass, prob, obs_mz, tolerance), obs_q)
    return torch.where(usable, distance, torch.ones_like(distance))


def score_queries(plan, masses, intens, done, config, device):
    """Per-query distance arrays (None when the query cannot be scored).

    ``config['views']`` is an optional list of scoring views
    ``{weight, num_bins, precursor_window, pred_power, match_ppm, match_floor_mda}``; the
    final distance is their weighted mean. The default single view is the GLACIER retrieval
    distance. A view with ``precursor_window`` compares fragment peaks only (observed and
    predicted peaks at or above ``precursor_mz - window`` are ignored); when a
    spectrum has no fragment peak, that view falls back to the full spectrum.
    ``pred_power`` raises predicted intensities to a power before normalization
    (observed intensities are square-rooted by the GLACIER preprocessing).
    A view with ``match_ppm`` / ``match_floor_mda`` replaces the fixed bins by peak matching
    within max(ppm x m/z, floor) (``matched_distance``); ``match_by_instrument`` maps an
    ``instrument_type`` of the query to its own ``[ppm, floor_mda]``; the fallback for a
    spectrum without a usable peak is the binned full-spectrum comparison.
    ``config['ensemble']``: ``distance`` (default) averages the members' distances;
    ``prediction`` averages, for a matched view, the members' matched predictions (probability
    at every observed peak, and with it the unmatched mass) and takes one distance of that
    mean prediction (binned views and the binned fallback keep the distance average);
    ``spectrum`` concatenates the max-normalized member spectra.
    """
    import torch
    upper = float(config['upper_limit'])
    views = config.get('views') or [{}]
    resolved = []
    for view in views:
        window = view.get('precursor_window', config.get('precursor_window'))
        match = None
        if 'match_ppm' in view or 'match_floor_mda' in view:
            match = {None: (float(view.get('match_ppm', 0.0)) * 1e-6, float(view.get('match_floor_mda', 0.0)) * 1e-3)}
            for name, (ppm, floor) in (view.get('match_by_instrument') or {}).items():
                match[name] = (float(ppm) * 1e-6, float(floor) * 1e-3)
        resolved.append((float(view.get('weight', 1.0)), int(view.get('num_bins', config['num_bins'])),
                         None if window is None else float(window),
                         float(view.get('pred_power', config.get('pred_power', 1.0))), match))
    dense = {bins: torch.zeros(bins, device=device) for _, bins, _, _, _ in resolved}
    max_peaks = int(config['max_observed_peaks'])
    threshold = float(config['observed_intensity_threshold'])
    distances = [None] * len(plan.queries)
    mode = config.get('ensemble', 'distance')
    t_masses = torch.from_numpy(masses)
    t_intens = torch.from_numpy(intens)

    def observe(query, bins, window):
        peaks = observed_peaks(query, max_peaks, threshold, window)
        return observed_bins(peaks, bins, upper) if peaks is not None else None

    for key, group in plan.groups.items():
        tasks = group['tasks']
        have = (tasks >= 0)
        have[have] = done[tasks[have]]
        if not have.any():
            continue
        rows = torch.from_numpy(np.where(have, tasks, 0))
        have_t = torch.from_numpy(have).to(device)
        mass = t_masses[:, rows].to(device)                  # [M,C,K]
        inten = t_intens[:, rows].to(device).float()
        if mode == 'spectrum' and mass.shape[0] > 1:
            # one averaged predicted spectrum: members are max-normalized, then concatenated
            peak = inten.amax(dim=2, keepdim=True).clamp_min(1e-12)
            mass = mass.permute(1, 0, 2).reshape(1, mass.shape[1], -1)
            inten = (inten / peak).permute(1, 0, 2).reshape(1, mass.shape[1], -1)
        cache = {}

        powered = {1.0: inten}

        def predictions(bins, limit, power):
            if (bins, limit, power) not in cache:
                if power not in powered:
                    powered[power] = inten.clamp_min(0) ** power
                used = powered[power]
                if limit is not None:
                    used = torch.where(mass < limit, used, torch.zeros_like(used))
                cache[(bins, limit, power)] = [merged_prediction(mass[m], used[m], bins, upper)
                                               for m in range(mass.shape[0])]
            return cache[(bins, limit, power)]

        def peak_lists(limit, power):
            """Per member: (mass[C,K], probabilities[C,K], usable[C]) in double precision."""
            if ('peaks', limit, power) not in cache:
                if power not in powered:
                    powered[power] = inten.clamp_min(0) ** power
                used = torch.where(mass > 0, powered[power].clamp_min(0), torch.zeros_like(inten)).double()
                if limit is not None:
                    used = torch.where(mass < limit, used, torch.zeros_like(used))
                total = used.sum(2, keepdim=True)
                cache[('peaks', limit, power)] = (mass.double(), used / total.clamp_min(1e-30), total.squeeze(2) > 0)
            return cache[('peaks', limit, power)]

        for q in group['queries']:
            query = plan.queries[q]
            total, total_weight = None, 0.0
            for weight, bins, window, power, match in resolved:
                sparse, limit = None, None
                if match is not None:
                    peaks = observed_peaks(query, max_peaks, threshold, window, dtype=np.float64)
                    if peaks is not None:
                        if window is not None:
                            limit = float(query['precursor_mz']) - window
                        obs_mz = torch.from_numpy(peaks[0]).to(device)
                        obs_q = torch.from_numpy(peaks[1]).to(device)
                        obs_q = obs_q / obs_q.sum()
                        ppm, floor = match.get(query.get('instrument_type'), match[None])
                        tolerance = torch.clamp(obs_mz * ppm, min=floor)
                        p_mass, p_prob, p_usable = peak_lists(limit, power)
                        d = None
                        if mode == 'prediction':
                            # one distance of the members' averaged matched prediction
                            for m in range(p_mass.shape[0]):
                                one = matched_cells(p_mass[m], p_prob[m], obs_mz, tolerance)
                                d = one if d is None else d + one
                            d = cells_distance(d / p_mass.shape[0], obs_q)
                            d = torch.where(p_usable.any(0), d, torch.ones_like(d)).float()
                        else:
                            for m in range(p_mass.shape[0]):
                                one = matched_distance(p_mass[m], p_prob[m], p_usable[m], obs_mz, obs_q, tolerance)
                                d = one if d is None else d + one
                            d = (d / p_mass.shape[0]).float()
                        total = weight * d if total is None else total + weight * d
                        total_weight += weight
                        continue
                elif window is not None:
                    sparse = observe(query, bins, window)
                    limit = float(np.float32(query['precursor_mz'])) - window
                if sparse is None:
                    sparse, limit = observe(query, bins, None), None
                if sparse is None:
                    continue
                q_bins = torch.from_numpy(sparse[0]).to(device)
                q_values = torch.from_numpy(sparse[1]).to(device)
                preds = predictions(bins, limit, power)
                d = None
                for pred in preds:
                    one = js_distance(pred, dense[bins], q_bins, q_values, bins)
                    d = one if d is None else d + one
                d = d / len(preds)
                total = weight * d if total is None else total + weight * d
                total_weight += weight
            if total is None:
                continue
            d = total / total_weight
            d = torch.where(have_t, d, torch.ones_like(d))
            distances[q] = d.double().cpu().numpy()
    return distances


def aggregate(plan, distances, config):
    """Blend each query's distances with the mean over spectra sharing its candidate pool."""
    weight = float(config.get('pool_aggregation', 0.0))
    if weight <= 0:
        return distances
    by_pool = {}
    for index, query in enumerate(plan.queries):
        if distances[index] is not None:
            by_pool.setdefault(query['candidate_pool_id'], []).append(index)
    out = list(distances)
    for pool_id, members in by_pool.items():
        mean = np.mean([distances[i] for i in members], axis=0)
        for i in members:
            out[i] = (1 - weight) * distances[i] + weight * mean
    # unscorable queries inherit the pool consensus when one exists
    for index, query in enumerate(plan.queries):
        if out[index] is None and query['candidate_pool_id'] in by_pool:
            members = by_pool[query['candidate_pool_id']]
            out[index] = np.mean([distances[i] for i in members], axis=0)
    return out


def fuse(plan, distances, inverse_distances, options):
    """Simulator distance + weight * inverse-branch distance, per query and candidate.

    The weight depends on the acquisition condition of the query only: ``weight_domain`` for
    [M+H]+ spectra with a recorded collision energy (the conditions the forward simulator and
    the inverse model both handle well), otherwise ``max(weight_other, weight_other_single / n)``
    with n = number of query spectra sharing the candidate pool.
    """
    domain_weight = float(options.get('weight_domain', 0.0))
    other_weight = float(options.get('weight_other', 0.0))
    single = float(options.get('weight_other_single', 0.0))
    sizes = {}
    for query in plan.queries:
        sizes[query['candidate_pool_id']] = sizes.get(query['candidate_pool_id'], 0) + 1
    out = list(distances)
    for index, query in enumerate(plan.queries):
        extra = inverse_distances[index]
        if extra is None:
            continue
        if query['adduct'] == '[M+H]+' and query.get('collision_energy') is not None:
            weight = domain_weight
        else:
            weight = max(other_weight, single / sizes[query['candidate_pool_id']])
        extra = np.where(np.isfinite(extra), extra, 1.0)
        base = out[index] if out[index] is not None else np.ones(len(extra))
        out[index] = base + weight * extra
    return out


def fuse_library(plan, distances, library_distances, options):
    """Add weight * library-neighbour distance (train-fold spectral library, library.py).

    Same condition rule as ``fuse``: ``weight_domain`` for [M+H]+ spectra with a recorded collision
    energy, otherwise ``max(weight_other, weight_other_single / n)``.
    """
    domain_weight = float(options.get('weight_domain', 0.0))
    other_weight = float(options.get('weight_other', 0.0))
    single = float(options.get('weight_other_single', 0.0))
    sizes = {}
    for query in plan.queries:
        sizes[query['candidate_pool_id']] = sizes.get(query['candidate_pool_id'], 0) + 1
    out = list(distances)
    for index, query in enumerate(plan.queries):
        extra = library_distances[index]
        if extra is None:
            continue
        if query['adduct'] == '[M+H]+' and query.get('collision_energy') is not None:
            weight = domain_weight
        else:
            weight = max(other_weight, single / sizes[query['candidate_pool_id']])
        if weight == 0:
            continue
        extra = np.where(np.isfinite(extra), extra, 0.0)
        base = out[index] if out[index] is not None else np.ones(len(extra))
        out[index] = base + weight * extra
    return out


def fuse_ion(plan, distances, ion_terms, options):
    """Add weight * measured intact-ion term (ionterm.py; error model fitted on the train fold).

    ``weight_domain`` for [M+H]+ spectra with a recorded collision energy, ``weight_other`` otherwise.
    """
    domain_weight = float(options.get('weight_domain', 0.0))
    other_weight = float(options.get('weight_other', 0.0))
    out = list(distances)
    for index, query in enumerate(plan.queries):
        extra = ion_terms[index]
        if extra is None:
            continue
        domain = query['adduct'] == '[M+H]+' and query.get('collision_energy') is not None
        weight = domain_weight if domain else other_weight
        if weight == 0:
            continue
        base = out[index] if out[index] is not None else np.ones(len(extra))
        out[index] = base + weight * extra
    return out


def fuse_consensus(plan, distances, terms, options):
    """Add weight * cross-pool consensus term (consensus.py; evidence from the other pools of the input).

    ``weight_domain`` for [M+H]+ spectra with a recorded collision energy, ``weight_other`` otherwise.
    """
    domain_weight = float(options.get('weight_domain', 0.0))
    other_weight = float(options.get('weight_other', 0.0))
    out = list(distances)
    for index, query in enumerate(plan.queries):
        extra = terms[index]
        if extra is None or out[index] is None:
            continue
        domain = query['adduct'] == '[M+H]+' and query.get('collision_energy') is not None
        weight = domain_weight if domain else other_weight
        if weight == 0:
            continue
        out[index] = out[index] + weight * extra
    return out


def write_rankings(plan, distances, output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = output_root / 'rankings.jsonl.partial'
    unscored = 0
    with temporary.open('w', encoding='utf-8') as stream:
        for index, query in enumerate(plan.queries):
            candidates = plan.pools[query['candidate_pool_id']]
            ids = np.asarray([c['candidate_id'] for c in candidates])
            d = distances[index]
            if d is None:
                unscored += 1
                d = np.ones(len(ids))
            d = np.where(np.isfinite(d), d, 1.0)
            order = np.lexsort((ids, d))
            stream.write(json.dumps({'query_id': query['query_id'], 'ranking': ids[order].tolist()},
                                    separators=(',', ':')) + '\n')
    os.replace(temporary, output_root / 'rankings.jsonl')
    return unscored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_root', type=Path)
    parser.add_argument('output_root', type=Path)
    parser.add_argument('--config', type=Path, default=PACKAGE / 'model_config.json')
    parser.add_argument('--checkpoint', type=Path, action='append',
                        help='development override of the configured ensemble members')
    parser.add_argument('--set', action='append', default=[], help='development override key=json')
    parser.add_argument('--save-predictions', type=Path, help='development: keep simulations for analysis')
    parser.add_argument('--load-predictions', type=Path, help='development: rescore saved simulations')
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    started = time.monotonic()
    config = json.loads(args.config.read_text())
    for item in args.set:
        key, value = item.split('=', 1)
        config[key] = json.loads(value)
    sys.path.insert(0, str(PACKAGE))
    source = PACKAGE / 'vendor'
    if source.exists():
        sys.path.insert(0, str(source))
    elif os.environ.get('GLACIER_SOURCE'):
        sys.path.insert(0, os.environ['GLACIER_SOURCE'])
    checkpoints = args.checkpoint or [PACKAGE / config['checkpoint']]
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 2)
    workers = args.workers if args.workers is not None else int(config.get('workers', 14))
    workers = max(1, min(workers, available - 1))

    import torch
    from ms_pred import common
    torch.set_num_threads(max(1, min(4, available)))

    def instrument_index(name):
        return common.instrument2onehot_pos.get(name or 'Unknown', common.instrument2onehot_pos['Unknown'])

    queries = list(read_jsonl(args.input_root / 'queries.jsonl'))
    pools = {row['candidate_pool_id']: row['candidates'] for row in read_jsonl(args.input_root / 'candidate_pools.jsonl')}
    members, inverse_members, library_asset, ion_asset = load_members(checkpoints)
    log('loaded', queries=len(queries), pools=len(pools), members=len(members),
        inverse_members=len(inverse_members), library=library_asset is not None, ion=ion_asset is not None,
        workers=workers)
    plan = Plan(queries, pools, workers, instrument_index, set(common.ion2onehot_pos))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    inverse_distances = library_distances = ion_terms = None
    use_inverse = bool(config.get('inverse') and inverse_members)
    use_library = bool(config.get('library') and library_asset is not None)
    use_ion = bool(config.get('ion') and ion_asset is not None)
    use_consensus = bool(config.get('consensus'))
    consensus_store = None
    if use_inverse or use_library or use_ion or use_consensus:
        import invrun
        tick = time.monotonic()
        # the peaks of the store are read by the inverse branch only (the other branches use its pool
        # layout and fingerprints), so the store is built from the inverse branch's input spectra
        shape = (config['inverse'].get('input') or {}) if use_inverse else {}
        store_queries, merged = invrun.merged_queries(queries, shape) if shape else (queries, 0)
        store = invrun.build_store(store_queries, pools, workers, top_peaks=int(shape.get('top_peaks', 50)),
                                   max_peaks=int(shape.get('max_peaks', invrun.inverse.MAX_PEAKS)))
        del store_queries
        log('candidate_store', pools=int(len(store['pool_id'])), pairs=int(len(store['offset']) - 1),
            merged_spectra=int(merged), seconds=time.monotonic() - tick)
        if use_ion:
            import ionterm
            tick = time.monotonic()
            ion_terms = ionterm.run(queries, store, ion_asset)
            log('intact_ion', scored=sum(t is not None for t in ion_terms), seconds=time.monotonic() - tick)
        if use_library:
            import library
            library_distances = library.run(queries, store, library_asset, config['library'], device, log)
        if use_inverse:
            tick = time.monotonic()
            inverse_distances = invrun.run(queries, pools, inverse_members, config['inverse'], device, workers, log,
                                           data=store)
            log('inverse', scored=sum(d is not None for d in inverse_distances), seconds=time.monotonic() - tick)
        if use_consensus:
            consensus_store = {name: store[name] for name in ('pool_id', 'pool_cand_start', 'cand_fps', 'query_pool')}
        del store
    del inverse_members, library_asset, ion_asset
    if args.load_predictions:
        masses, intens, done = (np.load(args.load_predictions / name) for name in ('masses.npy', 'intens.npy', 'done.npy'))
    else:
        masses, intens, done = simulate(plan, members, config, workers, device)
    del members
    if args.save_predictions and not args.load_predictions:
        args.save_predictions.mkdir(parents=True, exist_ok=True)
        np.save(args.save_predictions / 'masses.npy', masses)
        np.save(args.save_predictions / 'intens.npy', intens)
        np.save(args.save_predictions / 'done.npy', done)
    scoring = time.monotonic()
    distances = score_queries(plan, masses, intens, done, config, device)
    import pickle
    if args.save_predictions:
        args.save_predictions.mkdir(parents=True, exist_ok=True)
        with (args.save_predictions / 'distances.pkl').open('wb') as stream:
            pickle.dump({q['query_id']: d for q, d in zip(queries, distances)}, stream)
    if inverse_distances is not None:
        if args.save_predictions:
            with (args.save_predictions / 'inverse.pkl').open('wb') as stream:
                pickle.dump({q['query_id']: d for q, d in zip(queries, inverse_distances)}, stream)
        distances = fuse(plan, distances, inverse_distances, config['inverse'])
    if library_distances is not None:
        if args.save_predictions:
            with (args.save_predictions / 'library.pkl').open('wb') as stream:
                pickle.dump({q['query_id']: d for q, d in zip(queries, library_distances)}, stream)
        distances = fuse_library(plan, distances, library_distances, config['library'])
    if ion_terms is not None:
        if args.save_predictions:
            with (args.save_predictions / 'ion.pkl').open('wb') as stream:
                pickle.dump({q['query_id']: t for q, t in zip(queries, ion_terms)}, stream)
        distances = fuse_ion(plan, distances, ion_terms, config['ion'])
    if use_consensus:
        import consensus
        consensus_terms = consensus.run(queries, pools, consensus_store, distances, config['consensus'], device, log)
        if args.save_predictions:
            with (args.save_predictions / 'consensus.pkl').open('wb') as stream:
                pickle.dump({q['query_id']: t for q, t in zip(queries, consensus_terms)}, stream)
        distances = fuse_consensus(plan, distances, consensus_terms, config['consensus'])
    final = aggregate(plan, distances, config)
    unscored = write_rankings(plan, final, args.output_root)
    log('finished', queries=len(queries), unscored=unscored,
        directly_scored=sum(d is not None for d in distances),
        scoring_seconds=time.monotonic() - scoring, total_seconds=time.monotonic() - started)


if __name__ == '__main__':
    main()
