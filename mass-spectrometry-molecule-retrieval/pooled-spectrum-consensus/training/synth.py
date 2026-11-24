"""Mixing the supplied synthetic-augmentation spectra into GLACIER training.

The synthetic corpus (ICEBERG simulations of ~432k structures that are in neither the
validation nor the test fold; ``prepare_synth.py``) has peak lists but no MAGMa fragment
annotation. Each training step therefore keeps the stock joint loss on the real train-fold
batch and adds an end-to-end intensity loss on a batch of synthetic spectra:

    loss = stock_joint(real) + weight * (1 - magma_weight) * intensity_loss(synthetic)

The factor ``1 - magma_weight`` is the stock weight of the end-to-end intensity term, so the
synthetic term is absent while the fragment decoder is still trained with teacher forcing
only. Synthetic spectra are marked with their own instrument index (the otherwise unused
``IT-FT`` slot of the stock instrument one-hot) so that the simulator can keep a separate
"style" for simulated and measured spectra; inference always uses the real instrument index.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ADDUCTS = ('[M+H]+', '[M+Na]+')
ELECTRON = 0.000548579909
SHIFT = (1.00782503223 - ELECTRON, 22.989769282 - ELECTRON)
FLAG_INSTRUMENT = 2          # 'IT-FT' slot of common.instrument2onehot_pos; unused by MassSpecGym rows


class SynthMixDataset(Dataset):
    """Items are (real train item, list of synthetic items)."""

    def __init__(self, base, root, per_item=1, seed=1, instrument='flag'):
        self.base, self.root = base, Path(root)
        manifest = json.loads((self.root / 'manifest.json').read_text())
        self.count = int(manifest['counts']['spectra'])
        self.per_item, self.seed, self.instrument = per_item, seed, instrument
        self.epoch = 0
        self.store = None
        self.processor = None

    def __len__(self):
        return len(self.base)

    def __getstate__(self):
        return dict(self.__dict__, store=None, processor=None)

    def load(self):
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        from fastfeat import CompactProcessor
        stock = self.base.processor
        self.processor = CompactProcessor(pe_embed_k=stock.pe_embed_k, root_encode='graphormer',
                                          embed_elem_group=stock.embed_elem_group,
                                          multi_hop_max_dist=stock.multi_hop_max_dist)
        data = np.load(self.root / 'spectra.npz')
        store = {key: data[key] for key in ('structure', 'adduct', 'instrument', 'energy', 'offset', 'mz', 'inten')}
        structures = json.loads((self.root / 'structures.json').read_text())
        store['smiles'] = [s['smiles'] for s in structures]
        store['mass'] = np.asarray([s['mass'] for s in structures], dtype=np.float64)
        self.store = store

    def choose(self, index):
        rng = random.Random((self.seed * 1000003 + self.epoch) * 1000003 + index)
        return [rng.randrange(self.count) for _ in range(self.per_item)]

    def synth_item(self, row):
        from ms_pred import common
        store = self.store
        structure, adduct = int(store['structure'][row]), int(store['adduct'][row])
        energy = float(store['energy'][row])
        feat = dict(self.processor.featurize_tree(
            {'root_canonical_smiles': store['smiles'][structure], 'adduct': ADDUCTS[adduct], 'collision_energy': 0.0},
            include_inten_targs=False, include_frag_targs=False))
        low, high = int(store['offset'][row]), int(store['offset'][row + 1])
        feat['collision_energy'] = energy
        feat['inten_targs'] = np.stack([store['mz'][low:high], store['inten'][low:high]], axis=1).astype(np.float64)
        feat.update(name=f'synth_{row}', adduct=common.ion2onehot_pos[ADDUCTS[adduct]],
                    instrument=FLAG_INSTRUMENT if self.instrument == 'flag' else int(store['instrument'][row]),
                    precursor=float(store['mass'][structure] + SHIFT[adduct]))
        return feat

    def __getitem__(self, index):
        item = self.base[index]
        if self.store is None:
            self.load()
        extra = []
        for row in self.choose(index):
            try:
                extra.append(self.synth_item(row))
            except Exception:
                continue
        return item, extra


def collate_synth(batch):
    from fastfeat import collate_compact
    from ms_pred.glacier.dataset import IntenDataset
    out = {'targ': IntenDataset.collate_fn([entry[0] for entry in batch])}
    flat = [item for entry in batch for item in entry[1]]
    if flat:
        synth = collate_compact(flat)
        synth['inten_targs'] = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(item['inten_targs']) for item in flat], batch_first=True)
        synth['precursor_mzs'] = torch.FloatTensor([item['precursor'] for item in flat])
        out['synth'] = synth
    return out


class SynthStep:
    """Stock joint loss on the real batch plus the weighted synthetic end-to-end intensity loss."""

    def __init__(self, model, weight=1.0, schedule='e2e'):
        self.model, self.weight, self.schedule = model, weight, schedule

    def __call__(self, batch, step):
        from contrastive import model_inputs
        model = self.model
        loss = model.training_step(batch['targ'], step)['loss']
        model.log('train_joint_loss', loss)
        factor = self.weight * ((1.0 - model.magma_weight_scheduler()) if self.schedule == 'e2e' else 1.0)
        if 'synth' in batch and factor > 0:
            synth = batch['synth']
            pred = model.forward(**model_inputs(model, synth), include_magma=False,
                                 is_decoy=True)['inten_pred_end_to_end']['output']
            synth_loss = model.inten_loss_fn(pred, synth['inten_targs'], parent_mass=synth['precursor_mzs'])['loss'].mean()
            loss = loss + factor * synth_loss
            model.log('train_synth_loss', synth_loss)
            model.log('train_synth_factor', factor)
            model.log('train_synth_items', float(synth['inten_targs'].shape[0]))
        model.log('train_loss', loss)
        return loss
