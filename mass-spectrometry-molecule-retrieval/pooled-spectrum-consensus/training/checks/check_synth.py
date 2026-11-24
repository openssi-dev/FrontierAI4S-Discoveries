#!/usr/bin/env python3
"""Checks of the synthetic-mixing step (`synth.py`).

check_synth.py CKPT [--steps 3]
1. no synthetic structure shares a 2D InChIKey block with a validation label (audit re-check);
2. the joint part of the step equals the stock training_step;
3. synthetic loss is finite, gradients are finite; timing and memory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path('/workspace/research')
sys.path.insert(0, str(ROOT / 'ms-pred/src'))
sys.path.insert(0, str(ROOT / 'allcond'))
sys.path.insert(0, str(ROOT / 'allcond/pkg'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--per-item', type=int, default=1)
    p.add_argument('--instrument', default='flag')
    args = p.parse_args()
    import numpy as np
    import torch
    from ms_pred.glacier.joint_model import JointModel
    from dataset_all import AllConditionDataset
    from synth import SynthMixDataset, SynthStep, collate_synth
    from fastfeat import expand_graphormer

    blocks = {s['block'] for s in json.loads((ROOT / 'synth/structures.json').read_text())}
    held = {json.loads(line)['target_inchikey'][:14] for line in open('/workspace/data/validation.jsonl')}
    train = {json.loads(line)['target_inchikey'][:14] for line in open('/workspace/data/train.jsonl')}
    print('synthetic structures', len(blocks), 'shared with validation labels', len(blocks & held),
          'shared with train labels', len(blocks & train))
    assert not blocks & held

    config = json.loads((ROOT / 'allcond/config.json').read_text())
    base = AllConditionDataset(ROOT / 'prep_all', 'train', config, subset='all', limit=4096)
    data = SynthMixDataset(base, ROOT / 'synth', per_item=args.per_item, seed=1, instrument=args.instrument)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = JointModel(**dict(config, node_feats=base.processor.get_node_feats(),
                              edge_feats=base.processor.get_edge_feats()))
    model.load_state_dict(saved['state_dict'])
    logged = {}
    model.log = lambda name, value, **kwargs: logged.__setitem__(name, float(value))
    model.cuda().train()
    model.step = saved.get('global_step', 40000)
    step = SynthStep(model, weight=1.0)

    def to_device(batch):
        return {k: (v.cuda() if torch.is_tensor(v) else to_device(v) if isinstance(v, dict) else v)
                for k, v in batch.items()}

    for i in range(args.steps):
        started = time.time()
        batch = collate_synth([data[j] for j in range(i * 32, (i + 1) * 32)])
        made = time.time() - started
        batch = to_device(batch)
        batch['synth']['graphormer_input'] = expand_graphormer(batch['synth'].pop('graphormer_compact'))
        model.eval()                       # deterministic comparison of the joint part
        before = model.step
        with torch.no_grad():
            torch.manual_seed(0)
            stock = float(model._common_step(batch['targ'], name='train')['loss'])
            model.step = before
            torch.manual_seed(0)
            step(batch, 0)
            mine = logged['train_joint_loss']
        model.step = before
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.time()
        loss = step(batch, 0)
        loss.backward()
        torch.cuda.synchronize()
        norm = float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in model.parameters() if p.grad is not None)))
        finite = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        synth = batch['synth']
        print(json.dumps({'batch': i, 'stock_joint_eval': round(stock, 6), 'joint_eval': round(mine, 6),
                          'train_joint': round(logged['train_joint_loss'], 4),
                          'synth_loss': round(logged.get('train_synth_loss', float('nan')), 4),
                          'factor': round(logged.get('train_synth_factor', float('nan')), 4),
                          'synth_items': int(synth['inten_targs'].shape[0]),
                          'synth_peaks': int((synth['inten_targs'][:, :, 1] > 0).sum(1).float().mean()),
                          'energies': [round(float(v), 1) for v in synth['collision_engs'][:5]],
                          'instruments': sorted(set(int(v) for v in synth['instruments'])),
                          'grad_norm': round(norm, 4), 'grad_finite': finite, 'featurize_seconds': round(made, 2),
                          'step_seconds': round(time.time() - started, 3),
                          'peak_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}))


if __name__ == '__main__':
    main()
