"""Tensor equality of the compact featurizer/collate with the stock ms-pred path."""
import json, random, sys, time
sys.path.insert(0, '/workspace/research/ms-pred/src'); sys.path.insert(0, '/workspace/research/allcond/pkg')
import numpy as np, torch
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from ms_pred import common
from ms_pred.glacier.dataset import TreeProcessor, IntenDataset
import fastfeat, infer
cfg = json.load(open('/workspace/research/allcond/pkg/model_config.json'))['model']
kw = dict(pe_embed_k=cfg['pe_embed_k'], root_encode='graphormer', embed_elem_group=cfg['embed_elem_group'], multi_hop_max_dist=cfg['multi_hop_max_dist'])
stock, fast = TreeProcessor(**kw), fastfeat.CompactProcessor(**kw)
smiles = set()
for i, line in enumerate(open('/workspace/research/val-sub/candidate_pools.jsonl')):
    for c in json.loads(line)['candidates']: smiles.add(c['smiles'])
smiles = sorted(smiles); random.Random(0).shuffle(smiles)
canon = [r for r in (infer.canonical_support(s) for s in smiles[:3000]) if r]
canon.sort(key=lambda r: r[1])
pick = canon[:40] + canon[len(canon)//2:len(canon)//2+60] + canon[-60:] + [(Chem.MolToSmiles(Chem.MolFromSmiles('CCO.CC(=O)[O-].[Na+]')), 8)]
print('atoms range', pick[0][1], pick[-2][1])
ts = tf = 0
bad = 0
for start in range(0, len(pick), 16):
    a_items, b_items = [], []
    for j, (smi, n) in enumerate(pick[start:start + 16]):
        adduct = '[M+H]+' if j % 3 else '[M+Na]+'
        tree = {'root_canonical_smiles': smi, 'adduct': adduct, 'collision_energy': 0.0}
        t = time.time(); a = stock.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False); ts += time.time() - t
        t = time.time(); b = fast.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False); tf += time.time() - t
        for it in (a, b):
            it = dict(it); it['collision_energy'] = float('nan') if j % 5 == 0 else 20.0 + j
            it.update(name=str(j), adduct=common.ion2onehot_pos[adduct], precursor=0.0, instrument=j % 4)
            (a_items if it is not None and len(a_items) == len(b_items) else b_items).append(it)
    A = IntenDataset.collate_fn(a_items); B = fastfeat.collate_compact(b_items)
    G = fastfeat.expand_graphormer(B['graphormer_compact'])
    for k, v in A['graphormer_input'].items():
        if not (v.shape == G[k].shape and v.dtype == G[k].dtype and torch.equal(v, G[k])):
            bad += 1; print('MISMATCH graphormer', k, v.shape, G[k].shape, v.dtype, G[k].dtype)
    for k in ['num_atoms', 'adducts', 'collision_engs', 'instruments', 'masses', 'adduct_mass_shifts', 'atom_form_vecs', 'root_form_vecs', 'atom_hs', 'total_hs', 'adj_matrices']:
        va, vb = A[k], B[k]
        same = va.shape == vb.shape and va.dtype == vb.dtype and torch.equal(torch.nan_to_num(va.double(), nan=-7), torch.nan_to_num(vb.double(), nan=-7))
        if not same: bad += 1; print('MISMATCH', k, va.shape, vb.shape, va.dtype, vb.dtype)
print('mismatches', bad, 'stock s/mol', ts / len(pick), 'fast s/mol', tf / len(pick))
