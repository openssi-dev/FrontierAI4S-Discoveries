"""Contrastive ranking term for GLACIER fine-tuning (train fold only).

The stock ms-pred contrastive stage (``train_contr_joint.py``) ranks the observed
spectrum's distance to the target's simulation against its distance to decoy
simulations. Here the same idea is added to the all-condition trainer:

* decoys come from ``prepare_decoys.py`` (same-formula molecules of the supplied
  augmentation list / train fold, and stock ``mutate`` rearrangements);
* the ranked distance mirrors the released retrieval score: Jensen-Shannon distance on
  0.01 Da bins over the fragment region, strongest ``topk`` predicted peaks, predicted
  intensity power ``power``;
* the usual joint training loss (MAGMa-weighted intensity + fragmentation loss) on the
  target is kept unchanged, so a fork differs from its parent run by the added term only.
"""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset


class ContrastiveDataset(Dataset):
    """Wraps ``AllConditionDataset``; items are (target item, list of decoy items)."""

    def __init__(self, base, root, decoy_path, num_decoys=3, mutation_rate=0.5, seed=1):
        self.base = base
        table = json.loads(Path(decoy_path).read_text())
        smiles_of = {}
        with (Path(root) / 'train.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                smiles_of[row['query_id']] = row['target_smiles']
        empty = ([], [])
        shared = {block: (entry['isomers'], entry['mutations']) for block, entry in table['decoys'].items()}
        self.decoys = [shared.get(table['by_smiles'].get(smiles_of[row['query_id']]), empty) for row in base.rows]
        self.num_decoys, self.mutation_rate, self.seed = num_decoys, mutation_rate, seed
        self.epoch = 0
        self.processor = None

    def __len__(self):
        return len(self.base)

    def __getstate__(self):
        return dict(self.__dict__, processor=None)

    def choose(self, index):
        isomers, mutations = self.decoys[index]
        rng = random.Random((self.seed * 1000003 + self.epoch) * 1000003 + index)
        isomers = rng.sample(isomers, min(self.num_decoys, len(isomers)))
        mutations = rng.sample(mutations, min(self.num_decoys, len(mutations)))
        chosen = []
        while len(chosen) < self.num_decoys and (isomers or mutations):
            use_mutation = bool(mutations) and (not isomers or rng.random() < self.mutation_rate)
            chosen.append((mutations if use_mutation else isomers).pop())
        return chosen

    def __getitem__(self, index):
        item = self.base[index]
        if self.processor is None:
            from rdkit import RDLogger
            RDLogger.DisableLog('rdApp.*')
            from fastfeat import CompactProcessor
            stock = self.base.processor
            self.processor = CompactProcessor(pe_embed_k=stock.pe_embed_k, root_encode='graphormer',
                                              embed_elem_group=stock.embed_elem_group,
                                              multi_hop_max_dist=stock.multi_hop_max_dist)
        row = self.base.rows[index]
        decoys = []
        for smiles in self.choose(index):
            try:
                feat = self.processor.featurize_tree(
                    {'root_canonical_smiles': smiles, 'adduct': row['adduct'], 'collision_energy': 0.0},
                    include_inten_targs=False, include_frag_targs=False)
            except Exception:
                continue
            feat = dict(feat)
            feat['collision_energy'] = item['collision_energy']
            feat.update(name=item['name'] + '_decoy', adduct=item['adduct'], instrument=item['instrument'],
                        precursor=item['precursor'])
            decoys.append(feat)
        return item, decoys


def collate_contrastive(batch):
    from fastfeat import collate_compact
    from ms_pred.glacier.dataset import IntenDataset
    out = {'targ': IntenDataset.collate_fn([entry[0] for entry in batch]),
           'num_decoys_per_entry': torch.LongTensor([len(entry[1]) for entry in batch])}
    flat = [decoy for entry in batch for decoy in entry[1]]
    if flat:
        out['decoy'] = collate_compact(flat)
    return out


def model_inputs(model, batch):
    return dict(
        graphormer_input=batch.get('graphormer_input'), num_atoms=batch['num_atoms'], adducts=batch['adducts'],
        collision_engs=batch['collision_engs'], root_form_vecs=batch['root_form_vecs'], masses=batch['masses'],
        adduct_mass_shifts=batch['adduct_mass_shifts'], atom_form_vecs=batch['atom_form_vecs'],
        adj_matrices=batch['adj_matrices'], atom_hs=batch['atom_hs'], total_hs=batch['total_hs'],
        instruments=batch['instruments'] if model.embed_instrument else None)


class ContrastiveStep:
    """Joint training loss on the targets plus ``weight`` x ranking loss against decoys."""

    def __init__(self, model, weight=1.0, kind='sinkhorn', tau=0.05, threshold=0.5, window=0.5, power=0.75,
                 topk=100):
        self.model, self.weight, self.kind, self.tau, self.threshold = model, weight, kind, tau, threshold
        self.window, self.power, self.topk = window, power, topk

    def distance(self, pred, targ, parent_mass):
        """Retrieval-style distance: JSD on the model's bins over the fragment region."""
        model = self.model
        pred_inten, targ_inten = pred[:, :, 1], targ[:, :, 1]
        if self.window is not None:
            limit = parent_mass.view(-1, 1).to(pred.dtype) - self.window
            targ_low = targ[:, :, 0] < limit
            # spectra without any fragment peak keep the full comparison (as the released scorer does)
            full = ~((targ_low & (targ_inten > 0)).any(dim=1, keepdim=True))
            targ_inten = torch.where(targ_low | full, targ_inten, torch.zeros_like(targ_inten))
            pred_inten = torch.where((pred[:, :, 0] < limit) | full, pred_inten, torch.zeros_like(pred_inten))
        if self.topk and self.topk < pred_inten.shape[1]:
            kth = torch.topk(pred_inten.detach(), self.topk, dim=1).values[:, -1:]
            pred_inten = torch.where(pred_inten >= kth, pred_inten, torch.zeros_like(pred_inten))
        if self.power != 1.0:
            positive = pred_inten > 0
            pred_inten = torch.where(positive, pred_inten, torch.ones_like(pred_inten)).pow(self.power) * positive
        return model.entropy_loss_sparse(torch.stack([pred[:, :, 0], pred_inten], dim=-1),
                                         torch.stack([targ[:, :, 0], targ_inten], dim=-1))['loss']

    def ranking(self, target_distance, decoy_distance, counts):
        size, most = target_distance.shape[0], int(counts.max())
        padded = torch.ones(size, most, dtype=target_distance.dtype, device=target_distance.device)
        valid = torch.arange(most, device=counts.device)[None, :] < counts[:, None]
        padded = padded.masked_scatter(valid, decoy_distance)
        distances = torch.cat([target_distance[:, None], padded], dim=1)
        if self.kind == 'sinkhorn':        # stock ms-pred: soft top-1 probability from a Sinkhorn ranking
            import pygmtools as pygm
            ordered = torch.sort(distances, dim=-1).values.detach()
            cost = torch.abs(distances[:, :, None] - ordered[:, None, :])
            top1 = pygm.sinkhorn(-cost, n1=counts + 1, n2=counts + 1, tau=self.tau, backend='pytorch')[:, 0, 0]
            loss = torch.relu(-torch.log(top1 + self.threshold))
        else:                              # softmax cross-entropy over negative distances
            keep = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
            logits = (-distances / self.tau).masked_fill(~keep, float('-inf'))
            loss = -torch.log_softmax(logits, dim=1)[:, 0]
        with torch.no_grad():
            has = counts > 0
            best = torch.where(valid, padded, torch.full_like(padded, float('inf'))).min(dim=1).values
            first = ((target_distance < best) & has).sum() / has.sum().clamp_min(1)
            margin = (best - target_distance)[has].mean() if has.any() else target_distance.new_zeros(())
        return loss.mean(), first, margin

    def __call__(self, batch):
        model, targ = self.model, batch['targ']
        pred = model.forward(**model_inputs(model, targ), include_magma=True, frag_targs=targ['frag_targs'],
                             num_frag_targs=targ['num_frag_targs'])
        pred_inten = pred['inten_pred_end_to_end']['output']
        parent = targ['precursor_mzs']
        end_to_end = model.inten_loss_fn(pred_inten, targ['inten_targs'], parent_mass=parent)['loss'].mean()
        magma = model.inten_loss_fn(pred['inten_pred_magma']['output'], targ['inten_targs'],
                                    parent_mass=parent)['loss'].mean()
        breakpoints = pred['breakpoints_pred']
        if model.enable_aux_loss:
            frag = 0
            for i in range(model.frag_decoder_layers):
                frag = frag + model.frag_loss(
                    breakpoints['frag_logits'][i], breakpoints['frag_card_logits'][i], targ['frag_targs'],
                    targ['num_frag_targs'], targ['num_atoms'], targ['adj_matrices'],
                ) * 0.9 ** (model.frag_decoder_layers - 1 - i)
        else:
            frag = model.frag_loss(breakpoints['frag_logits'][-1], breakpoints['frag_card_logits'][-1],
                                   targ['frag_targs'], targ['num_frag_targs'], targ['num_atoms'],
                                   targ['adj_matrices'])
        model.step += 1
        magma_weight = model.magma_weight_scheduler()
        if magma_weight == 1:
            loss = magma * model.inten_weight + model.frag_weight * frag
        else:
            loss = model.inten_weight * (magma_weight * magma + (1 - magma_weight) * end_to_end) \
                + model.frag_weight * magma_weight * frag
        model.log('train_end_to_end_inten_loss', end_to_end)
        model.log('train_magma_inten_loss', magma)
        model.log('train_frag_loss', frag)
        model.log('train_joint_loss', loss)
        counts = batch['num_decoys_per_entry']
        if 'decoy' in batch and int(counts.sum()) > 0:
            decoy = batch['decoy']
            decoy_pred = model.forward(**model_inputs(model, decoy), include_magma=False,
                                       is_decoy=True)['inten_pred_end_to_end']['output']
            target_distance = self.distance(pred_inten, targ['inten_targs'], parent)
            decoy_distance = self.distance(decoy_pred, targ['inten_targs'].repeat_interleave(counts, dim=0),
                                           parent.repeat_interleave(counts, dim=0))
            contrast, first, margin = self.ranking(target_distance, decoy_distance, counts)
            loss = loss + self.weight * contrast
            model.log('train_contr_loss', contrast)
            model.log('train_contr_first', first)
            model.log('train_contr_margin', margin)
            model.log('train_contr_target_distance', target_distance.mean())
            model.log('train_contr_decoys', counts.float().mean())
        model.log('train_loss', loss)
        return loss
