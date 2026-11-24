#!/usr/bin/env python3
"""Train native GLACIER from random initialization on all acquisition conditions.

Plain PyTorch loop around the pinned ``JointModel`` (same losses, optimizer,
LR and MAGMa schedules as the native recipe). Differences from the starter
wrapper: native batch size 32 without gradient accumulation, several loader
workers, every adduct/instrument/collision-energy condition, optional EMA
weights and optional warm start from one of OUR OWN train-fold checkpoints.
No test input is read. Validation rows are used for a monitoring loss only.
"""

import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seed_worker(base, worker):
    import numpy as np
    random.seed(base + worker)
    np.random.seed((base + worker) % 2**32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--source-root', type=Path, default=Path('/workspace/research/ms-pred'))
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--subset', choices=['all', 'released', 'other'], default='all')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--max-steps', type=int, required=True)
    p.add_argument('--max-seconds', type=float, default=1e9)
    p.add_argument('--checkpoint-every', type=int, default=5000)
    p.add_argument('--resume-every', type=int, default=1000)
    p.add_argument('--validate-every', type=int, default=5000)
    p.add_argument('--validation-rows', type=int, default=2048)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--init', type=Path, help='warm start from our own exported train-fold checkpoint')
    p.add_argument('--override', action='append', default=[], help='config override key=value (JSON value)')
    p.add_argument('--limit-train', type=int)
    p.add_argument('--anneal-from', type=int, help='step at which a cosine learning-rate anneal starts (forks only)')
    p.add_argument('--anneal-steps', type=int, default=5000, help='length of the cosine anneal')
    p.add_argument('--anneal-floor', type=float, default=0.02, help='final learning-rate factor of the anneal')
    p.add_argument('--fork', type=Path, help='resume state (last.ckpt copy) of another of our runs to branch from')
    p.add_argument('--loss-precursor-window', type=float,
                   help='fragment-only intensity loss: ignore predicted and target peaks at or above precursor - window')
    p.add_argument('--decoys', type=Path, help='decoy table (prepare_decoys.py): adds the contrastive ranking term')
    p.add_argument('--num-decoys', type=int, default=3)
    p.add_argument('--mutation-rate', type=float, default=0.5, help='share of decoys taken from mutations')
    p.add_argument('--contr-weight', type=float, default=1.0)
    p.add_argument('--contr-loss', choices=['sinkhorn', 'softmax'], default='sinkhorn')
    p.add_argument('--contr-tau', type=float, default=0.05)
    p.add_argument('--contr-threshold', type=float, default=0.5)
    p.add_argument('--contr-window', type=float, default=0.5, help='fragment-only ranked distance; negative = full')
    p.add_argument('--contr-power', type=float, default=0.75)
    p.add_argument('--contr-topk', type=int, default=100)
    p.add_argument('--synth', type=Path,
                   help='synthetic-augmentation store (prepare_synth.py): adds an end-to-end intensity loss on it')
    p.add_argument('--synth-per-item', type=int, default=1, help='synthetic spectra per real spectrum per step')
    p.add_argument('--synth-weight', type=float, default=1.0)
    p.add_argument('--synth-schedule', choices=['e2e', 'constant'], default='e2e',
                   help="e2e: weight x (1 - magma_weight), the stock end-to-end intensity weight")
    p.add_argument('--synth-instrument', choices=['flag', 'label'], default='flag',
                   help='flag: synthetic spectra use their own instrument index; label: their labelled instrument')
    args = p.parse_args()
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    source = args.source_root.resolve() / 'src'
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'pkg'))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Sampler
    from ms_pred.glacier.joint_model import JointModel
    from dataset_all import AllConditionDataset

    config = json.loads(args.config.read_text())
    for item in args.override:
        key, value = item.split('=', 1)
        config[key] = json.loads(value)
    manifest_path = args.data_root / 'manifest.json'
    source_digest = hashlib.sha256()
    for path in sorted((source / 'ms_pred').rglob('*.py')):
        source_digest.update(str(path.relative_to(source)).encode())
        source_digest.update(path.read_bytes())
    identity = {
        'initialization': 'random' if not args.init else f'own-checkpoint:{sha256(args.init)}',
        'data_manifest_sha256': sha256(manifest_path), 'subset': args.subset,
        'config': config, 'source_sha256': source_digest.hexdigest(), 'seed': args.seed,
        'batch_size': args.batch_size, 'ema_decay': args.ema_decay, 'limit_train': args.limit_train,
        'trainer': 'allcond-plain-loop-v1',
    }
    if args.loss_precursor_window is not None:
        identity['loss_precursor_window'] = args.loss_precursor_window
    if args.decoys:
        identity['contrastive'] = {
            'decoys_sha256': sha256(args.decoys), 'num_decoys': args.num_decoys, 'mutation_rate': args.mutation_rate,
            'weight': args.contr_weight, 'loss': args.contr_loss, 'tau': args.contr_tau,
            'threshold': args.contr_threshold, 'window': args.contr_window, 'power': args.contr_power,
            'topk': args.contr_topk,
        }
    if args.synth:
        if args.decoys:
            raise ValueError('--synth and --decoys are exclusive')
        identity['synthetic'] = {
            'manifest_sha256': sha256(args.synth / 'manifest.json'), 'per_item': args.synth_per_item,
            'weight': args.synth_weight, 'schedule': args.synth_schedule, 'instrument': args.synth_instrument,
        }
    if args.fork:
        if args.init:
            raise ValueError('--fork and --init are exclusive')
        identity['initialization'] = f'own-checkpoint:{sha256(args.fork)}'
        identity['fork'] = str(args.fork)
    if args.anneal_from is not None:
        identity['anneal'] = {'from': args.anneal_from, 'steps': args.anneal_steps, 'floor': args.anneal_floor}
    recipe = args.work_dir / 'recipe.json'
    last_path = args.work_dir / 'last.ckpt'
    if recipe.exists() and json.loads(recipe.read_text()) != identity:
        raise ValueError('recipe changed; use a new work directory')
    recipe.write_text(json.dumps(identity, indent=2) + '\n')
    if not (args.work_dir / 'training-source').exists():
        shutil.copytree(Path(__file__).parent, args.work_dir / 'training-source',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train = AllConditionDataset(args.data_root, 'train', config, subset=args.subset, limit=args.limit_train)
    validation = AllConditionDataset(args.data_root, 'validation', config, subset=args.subset,
                                     limit=args.validation_rows)
    model = JointModel(**dict(config, node_feats=train.processor.get_node_feats(),
                              edge_feats=train.processor.get_edge_feats()))
    logged = {}
    model.log = lambda name, value, **kwargs: logged.__setitem__(name, float(value))
    if args.init:
        saved = torch.load(args.init, map_location='cpu', weights_only=False)
        if saved.get('task_training', {}).get('pretrained_assets', []) != []:
            raise ValueError('warm start must come from our own random-initialized train-fold run')
        model.load_state_dict(saved['state_dict'])
    if args.loss_precursor_window is not None:
        full_loss, precursor_window = model.inten_loss_fn, float(args.loss_precursor_window)

        def fragment_loss(pred, targ, parent_mass=None, use_hun=False):
            # compare fragment regions only; spectra without any fragment target keep the full comparison
            limit = parent_mass.view(-1, 1).to(pred.dtype) - precursor_window
            targ_low = targ[:, :, 0] < limit
            full = ~((targ_low & (targ[:, :, 1] > 0)).any(dim=1, keepdim=True))
            targ_inten = torch.where(targ_low | full, targ[:, :, 1], torch.zeros_like(targ[:, :, 1]))
            pred_inten = torch.where((pred[:, :, 0] < limit) | full, pred[:, :, 1], torch.zeros_like(pred[:, :, 1]))
            return full_loss(torch.stack([pred[:, :, 0], pred_inten], dim=-1),
                             torch.stack([targ[:, :, 0], targ_inten], dim=-1), parent_mass=parent_mass, use_hun=use_hun)

        model.inten_loss_fn = fragment_loss
    contrast, train_items, train_collate = None, train, train.collate_fn
    if args.decoys:
        from contrastive import ContrastiveDataset, ContrastiveStep, collate_contrastive
        from fastfeat import expand_graphormer
        train_items = ContrastiveDataset(train, args.data_root, args.decoys, num_decoys=args.num_decoys,
                                         mutation_rate=args.mutation_rate, seed=args.seed)
        train_collate = collate_contrastive
        contrast = ContrastiveStep(model, weight=args.contr_weight, kind=args.contr_loss, tau=args.contr_tau,
                                   threshold=args.contr_threshold,
                                   window=args.contr_window if args.contr_window >= 0 else None,
                                   power=args.contr_power, topk=args.contr_topk)
    synth_step = None
    if args.synth:
        from synth import SynthMixDataset, SynthStep, collate_synth
        from fastfeat import expand_graphormer
        train_items = SynthMixDataset(train, args.synth, per_item=args.synth_per_item, seed=args.seed,
                                      instrument=args.synth_instrument)
        train_collate = collate_synth
        synth_step = SynthStep(model, weight=args.synth_weight, schedule=args.synth_schedule)
    device = torch.device('cuda')
    model.to(device)
    optim_config = model.configure_optimizers()
    optimizer = optim_config['optimizer']
    scheduler = optim_config['lr_scheduler']['scheduler']
    ema = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    state = {'step': 0, 'epoch': 0, 'batch_in_epoch': 0, 'elapsed': 0.0, 'skipped': 0}
    resume_path = last_path if last_path.exists() else args.fork
    if resume_path is not None and resume_path.exists():
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        if resume_path != last_path and saved['identity'].get('initialization') != 'random' \
                and not str(saved['identity'].get('initialization')).startswith('own-checkpoint:'):
            raise ValueError('fork source must be one of our own train-fold runs')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        ema = {k: v.to(device) for k, v in saved['ema_state_dict'].items()}
        state = saved['loop_state']
        model.step = saved['magma_step']
        print(json.dumps({'event': 'resumed', 'source': str(resume_path), **state}), flush=True)

    class EpochSampler(Sampler):
        """Deterministic per-epoch permutation that can restart mid-epoch."""

        def __init__(self, size, epoch, start):
            self.size, self.epoch, self.start = size, epoch, start

        def __iter__(self):
            generator = torch.Generator().manual_seed(args.seed * 1000003 + self.epoch)
            order = torch.randperm(self.size, generator=generator).tolist()
            usable = (self.size // args.batch_size) * args.batch_size
            return iter(order[self.start * args.batch_size:usable])

        def __len__(self):
            return (self.size // args.batch_size) * args.batch_size - self.start * args.batch_size

    def loader_for(epoch, start):
        if contrast is not None or synth_step is not None:
            train_items.epoch = epoch
        return DataLoader(train_items, batch_size=args.batch_size, sampler=EpochSampler(len(train), epoch, start),
                          num_workers=args.workers, collate_fn=train_collate, drop_last=True,
                          multiprocessing_context='spawn' if args.workers else None,
                          prefetch_factor=4 if args.workers else None,
                          worker_init_fn=functools.partial(seed_worker, args.seed * 7919 + epoch * 131))

    def to_device(batch):
        out = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                out[key] = value.to(device, non_blocking=True)
            elif isinstance(value, dict):
                out[key] = to_device(value)
            else:
                out[key] = value
        return out

    validation_batches = None

    def validate(weights=None):
        nonlocal validation_batches
        if validation_batches is None:
            validation_batches = [validation.collate_fn([validation[i] for i in range(s, min(s + 64, len(validation)))])
                                  for s in range(0, len(validation), 64)]
        backup = None
        if weights is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in weights}
            model.load_state_dict(weights, strict=False)
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in validation_batches:
                size = len(batch['names'])
                loss = model.validation_step(to_device(batch), 0)['loss']
                total += float(loss) * size
                count += size
        model.train()
        if backup is not None:
            model.load_state_dict(backup, strict=False)
        return total / max(count, 1)

    def export(path, weights, kind):
        state_dict = dict(model.state_dict())
        state_dict.update(weights)
        payload = {
            'state_dict': {k: v.detach().cpu() for k, v in state_dict.items()},
            'hyper_parameters': dict(model.hparams), 'global_step': state['step'], 'weights': kind,
            'task_training': dict(identity, elapsed_seconds=state['elapsed'], pretrained_assets=[],
                                  data='MassSpecGym v1.5 train fold'),
        }
        temporary = Path(str(path) + '.tmp')
        torch.save(payload, temporary)
        os.replace(temporary, path)

    def save_resume():
        payload = {
            'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'ema_state_dict': ema, 'loop_state': state,
            'magma_step': model.step, 'identity': identity,
        }
        temporary = Path(str(last_path) + '.tmp')
        torch.save(payload, temporary)
        os.replace(temporary, last_path)

    checkpoints = args.work_dir / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    print(json.dumps({'parameters': sum(p.numel() for p in model.parameters()), 'train_rows': len(train),
                      'validation_rows': len(validation), 'steps_per_epoch': len(train) // args.batch_size,
                      'identity': identity['initialization'], 'gpu': torch.cuda.get_device_name()}), flush=True)
    model.train()
    started = time.monotonic()
    base_elapsed = state['elapsed']
    window = []
    done = state['step'] >= args.max_steps
    while not done:
        loader = loader_for(state['epoch'], state['batch_in_epoch'])
        for batch in loader:
            batch = to_device(batch)
            if contrast is not None:
                if 'decoy' in batch:
                    batch['decoy']['graphormer_input'] = expand_graphormer(batch['decoy'].pop('graphormer_compact'))
                loss = contrast(batch)
            elif synth_step is not None:
                if 'synth' in batch:
                    batch['synth']['graphormer_input'] = expand_graphormer(batch['synth'].pop('graphormer_compact'))
                loss = synth_step(batch, state['step'])
            else:
                loss = model.training_step(batch, state['step'])['loss']
            if not torch.isfinite(loss):
                state['skipped'] += 1
                optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), 5)
                optimizer.step()
                window.append(float(loss))
            scheduler.step()
            if args.anneal_from is not None and state['step'] + 1 >= args.anneal_from:
                # cosine anneal on top of the stock step schedule (LambdaLR recomputes from base_lrs every step)
                progress = min(1.0, (state['step'] + 1 - args.anneal_from) / max(args.anneal_steps, 1))
                factor = args.anneal_floor + (1 - args.anneal_floor) * 0.5 * (1 + math.cos(math.pi * progress))
                for group, scheduled in zip(optimizer.param_groups, scheduler.get_last_lr()):
                    group['lr'] = scheduled * factor
            state['step'] += 1
            state['batch_in_epoch'] += 1
            with torch.no_grad():
                decay = min(args.ema_decay, (1 + state['step']) / (10 + state['step']))
                for key, value in model.state_dict().items():
                    if key in ema:
                        ema[key].mul_(decay).add_(value.detach(), alpha=1 - decay)
            state['elapsed'] = base_elapsed + time.monotonic() - started
            step = state['step']
            if step % 100 == 0:
                record = {'step': step, 'epoch': state['epoch'], 'elapsed_seconds': state['elapsed'],
                          'train_loss': float(np.mean(window)) if window else None,
                          'lr': optimizer.param_groups[0]['lr'], 'magma_weight': model.magma_weight_scheduler(),
                          'skipped': state['skipped'], 'metrics': dict(logged)}
                window = []
                with (args.work_dir / 'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(record) + '\n')
            if step % args.validate_every == 0 or step == args.max_steps:
                record = {'step': step, 'elapsed_seconds': state['elapsed'], 'validation_loss': validate(),
                          'validation_loss_ema': validate(ema)}
                print(json.dumps(record), flush=True)
                with (args.work_dir / 'validation.jsonl').open('a') as f:
                    f.write(json.dumps(record) + '\n')
            if step % args.checkpoint_every == 0 or step == args.max_steps:
                export(checkpoints / f'step-{step:07d}.ckpt', {}, 'raw')
                export(checkpoints / f'step-{step:07d}-ema.ckpt', ema, 'ema')
            if step % args.resume_every == 0 or step == args.max_steps:
                save_resume()
            if step >= args.max_steps or state['elapsed'] >= args.max_seconds:
                done = True
                break
        else:
            state['epoch'] += 1
            state['batch_in_epoch'] = 0
        del loader
    save_resume()
    (args.work_dir / 'result.json').write_text(json.dumps({
        'global_step': state['step'], 'elapsed_seconds': state['elapsed'], 'skipped_batches': state['skipped'],
        'hardware': torch.cuda.get_device_name(),
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
