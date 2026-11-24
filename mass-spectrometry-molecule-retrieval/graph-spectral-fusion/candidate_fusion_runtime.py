"""Candidate gate features from supplied inputs, with no persistent cache."""
import numpy as np
import torch
from candidate_fusion_gate_model import aromatic_fraction
from fusion_gate_model import spectrum_covariates, applies

def compute_weights(queries, pools, gate):
    # One ephemeral value per distinct candidate; no labels or fitted state.
    active_pools = {q['candidate_pool_id'] for q in queries if applies(q)}
    structures = {c['smiles'] for key in active_pools for c in pools[key]}
    aromatic_by_smiles = {smiles: aromatic_fraction(smiles) for smiles in structures}
    aromatic = np.zeros((len(queries), 256), np.float32)
    for i, query in enumerate(queries):
        if applies(query):
            candidates = pools[query['candidate_pool_id']]
            aromatic[i, :len(candidates)] = [aromatic_by_smiles[c['smiles']] for c in candidates]
    features = torch.from_numpy(np.stack([spectrum_covariates(q) for q in queries]))
    with torch.inference_mode():
        weights = gate(features, torch.from_numpy(aromatic)).numpy()
    if not np.isfinite(weights).all() or not ((weights >= .25) & (weights <= .75)).all():
        raise ValueError('Invalid candidate fusion weights')
    return weights
