#!/usr/bin/env python3
"""Train the set-level inverse model (``pkg/inverse.SetFormer``).

One training item = a random subset of the spectra of one training structure (experimental
train fold, grouped by fingerprint + formula; synthetic corpus, grouped by structure), merged
into one annotated peak list (``inverse.merge_sets``), target = Morgan-4096 of the structure.
At inference all queries sharing a candidate pool are merged the same way under every
candidate formula. Validation labels are only used to report retrieval.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
sys.path.insert(0, str(HERE))
import inverse
import invdata
from train_inv import targets_of
from invrun import SetPools


class Grouped:
    """Padded store whose rows are grouped by structure."""

    def __init__(self, path, device, by_fingerprint):
        self.data = invdata.load_padded(path, device)
        mol = self.data['mol'].cpu().numpy()
        if by_fingerprint:          # same fingerprint and formula = same training structure
            fps = self.data['fps'].cpu().numpy()
            root = self.data['root'].cpu().numpy()
            first = np.zeros(len(fps), dtype=np.int64)
            first[mol[::-1]] = np.arange(len(mol))[::-1]
            key = np.concatenate([fps, root[first].astype(np.int16).view(np.uint8).reshape(len(fps), -1)], axis=1)
            _, group_of_mol = np.unique(key, axis=0, return_inverse=True)
            group = group_of_mol.reshape(-1)[mol]
        else:
            group = mol
        order = np.argsort(group, kind='stable')
        count = np.bincount(group)
        start = np.concatenate([[0], np.cumsum(count)[:-1]])
        self.group = torch.from_numpy(group).to(device)
        self.rows = torch.from_numpy(order).to(device)
        self.start = torch.from_numpy(start).to(device)
        self.size = torch.from_numpy(count).to(device)
        self.groups = len(count)
        self.n = len(group)

    def sample(self, anchors, max_set, single, augment, gen):
        d, device = self.data, anchors.device
        b = anchors.shape[0]
        rand = lambda *shape: torch.rand(*shape, device=device, generator=gen)
        g = self.group[anchors]
        n = self.size[g]
        members = torch.ceil(n.clamp(max=max_set).float() ** rand(b)).long().clamp(min=1)       # log-uniform set size
        members = torch.where(rand(b) < single, torch.ones_like(members), members)
        pick = self.start[g].unsqueeze(1) + torch.minimum((rand(b, max_set) * n.unsqueeze(1)).long(), (n - 1).unsqueeze(1))
        rows = self.rows[pick]
        rows[:, 0] = anchors
        use = torch.arange(max_set, device=device).unsqueeze(0) < members.unsqueeze(1)
        peaks = d['peaks'][rows]                                  # [B, M, K, E]
        inten = d['inten'][rows].float()
        count = d['count'][rows].long()
        k, e = peaks.shape[2], peaks.shape[3]
        position = torch.arange(k, device=device).view(1, 1, k)
        valid = (position < count.unsqueeze(-1)) & use.unsqueeze(-1)
        if augment:
            if augment.get('truncate', 0) > 0:
                cut = rand(b, max_set) < augment['truncate']
                limit = (augment['min_keep'] + rand(b, max_set) * (k + 1 - augment['min_keep'])).long()
                limit = torch.where(cut, limit, torch.full_like(limit, k))
                valid = valid & (position < limit.unsqueeze(-1))
            if augment.get('peak_drop', 0) > 0:
                rate = rand(b, max_set, 1) * augment['peak_drop']
                kept = valid & (rand(b, max_set, k) >= rate)
                valid = torch.where(kept.flatten(1).any(1).view(b, 1, 1), kept, valid)
            if augment.get('jitter', 0) > 0:
                inten = (inten * torch.exp(torch.randn(b, max_set, k, device=device, generator=gen) * augment['jitter'])).clamp(max=1.0)
        adduct = d['adduct'][rows].long()
        spectra = torch.stack([(use & (adduct == 0)).sum(1), (use & (adduct == 1)).sum(1)], dim=1).float()
        merged, channels, mask = inverse.merge_sets(peaks.view(b, max_set * k, e).long(), inten.view(b, max_set * k),
                                                   adduct.unsqueeze(-1).expand(-1, -1, k).reshape(b, max_set * k),
                                                   valid.view(b, max_set * k), spectra)
        instrument = d['instrument'][rows].long()
        same = ((instrument == instrument[:, :1]) | ~use).all(1)
        instrument = torch.where(same, instrument[:, 0], torch.full_like(instrument[:, 0], 2))
        energy = d['energy'][rows].float()
        known = use & ~torch.isnan(energy)
        energy = (torch.nan_to_num(energy, nan=0.0) * known).sum(1) / known.sum(1)        # 0/0 = NaN: none recorded
        if augment:
            if augment.get('energy_drop', 0) > 0:
                energy = torch.where(rand(b) < augment['energy_drop'], torch.full_like(energy, float('nan')), energy)
            if augment.get('instrument_drop', 0) > 0:
                instrument = torch.where(rand(b) < augment['instrument_drop'], torch.full_like(instrument, 2), instrument)
        return (d['root'][anchors].long(), merged, channels, mask, spectra, instrument, energy), d['fps'][d['mol'][anchors]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, default=Path('/workspace/research/inv'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pools', default='pools-validation-input.npz')
    p.add_argument('--input', type=Path, default=Path('/workspace/research/validation-input'))
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--real-frac', type=float, default=0.2)
    p.add_argument('--real-balance', type=float, default=0.5)
    p.add_argument('--max-set', type=int, default=32)
    p.add_argument('--single', type=float, default=0.25, help='probability of a one-spectrum set')
    p.add_argument('--lr', type=float, default=6e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--layers', type=int, default=6)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--peak-drop', type=float, default=0.3)
    p.add_argument('--truncate', type=float, default=0.3)
    p.add_argument('--min-keep', type=int, default=4)
    p.add_argument('--jitter', type=float, default=0.15)
    p.add_argument('--synth-energy-drop', type=float, default=0.3)
    p.add_argument('--synth-instrument-drop', type=float, default=0.3)
    p.add_argument('--cosine-loss', type=float, default=0.0, help='weight of 1 - cos(sigmoid(logits), fingerprint)')
    p.add_argument('--validate-every', type=int, default=5000)
    p.add_argument('--retrieve-every', type=int, default=10000)
    p.add_argument('--retrieve-pools', type=int, default=0)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    real = Grouped(args.store / 'real-train.npz', device, True)
    synth = Grouped(args.store / 'synth.npz', device, False)
    real_weight = real.size[real.group].float() ** -args.real_balance
    pools = SetPools(args.store / args.pools, device) if args.pools else None
    target = targets_of(args.input, args.store / f'targets-{args.input.name}.npy') if pools else None
    subset = None if not args.retrieve_pools else list(range(0, len(pools.members), args.retrieve_pools))

    model = inverse.SetFormer(dim=args.dim, layers=args.layers, heads=args.heads, dropout=args.dropout).to(device)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    decay, no_decay = [], []
    for name, q in model.named_parameters():
        (no_decay if q.ndim < 2 else decay).append(q)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=args.lr, betas=(0.9, 0.98))
    schedule = lambda s: min(1.0, (s + 1) / args.warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    step = 0
    last = args.out / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        step = state['step']
    recipe = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'parameters': sum(q.numel() for q in model.parameters()), 'model': model.config, 'class': 'SetFormer',
              'real_rows': real.n, 'real_groups': real.groups, 'synth_rows': synth.n, 'synth_groups': synth.groups,
              'stores': {f.name: json.loads(f.read_text()).get('sha256') for f in sorted(args.store.glob('*.manifest.json'))},
              'gpu': torch.cuda.get_device_name(0), 'load_seconds': time.monotonic() - started}
    (args.out / 'recipe.json').write_text(json.dumps(recipe, indent=1) + '\n')
    print(json.dumps(recipe), flush=True)

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 1000003 + step)
    n_real = max(1, round(args.batch * args.real_frac))
    n_synth = args.batch - n_real
    aug_real = dict(peak_drop=args.peak_drop, truncate=args.truncate, min_keep=args.min_keep, jitter=args.jitter)
    aug_synth = dict(aug_real, energy_drop=args.synth_energy_drop, instrument_drop=args.synth_instrument_drop)

    def checkpoint(path, full):
        state = {'ema': ema.state_dict(), 'config': model.config, 'class': 'SetFormer', 'step': step}
        if full:
            state.update(model=model.state_dict(), opt=opt.state_dict())
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)

    log = (args.out / 'metrics.jsonl').open('a')
    run_started, run_step, window = time.monotonic(), step, []
    model.train()
    while step < args.steps:
        for group in opt.param_groups:
            group['lr'] = args.lr * schedule(step)
        anchors = torch.multinomial(real_weight, n_real, replacement=True, generator=gen)
        a_in, a_fp = real.sample(anchors, args.max_set, args.single, aug_real, gen)
        anchors = torch.randint(0, synth.n, (n_synth,), device=device, generator=gen)
        b_in, b_fp = synth.sample(anchors, args.max_set, args.single, aug_synth, gen)
        inputs = [torch.cat(x) for x in zip(a_in, b_in)]
        bits = inverse.unpack_bits(torch.cat([a_fp, b_fp]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(*inputs)
        logits = logits.float()
        per = F.binary_cross_entropy_with_logits(logits, bits, reduction='none').mean(1)
        loss = per.mean()
        if args.cosine_loss > 0:
            loss = loss + args.cosine_loss * (1 - F.cosine_similarity(torch.sigmoid(logits), bits, dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for a, b in zip(ema.parameters(), model.parameters()):
                a.lerp_(b, 1 - d)
        window.append((loss.item(), per[:n_real].mean().item(), per[n_real:].mean().item()))
        if step % 200 == 0:
            w = np.mean(window, axis=0)
            window = []
            log.write(json.dumps({'step': step, 'loss': float(w[0]), 'bce_real': float(w[1]), 'bce_synth': float(w[2]),
                                  'lr': opt.param_groups[0]['lr'], 'elapsed': time.monotonic() - started,
                                  'steps_per_second': (step - run_step) / (time.monotonic() - run_started)}) + '\n')
            log.flush()
        if step % args.validate_every == 0 or step == args.steps:
            row = {'step': step, 'elapsed': time.monotonic() - started}
            if pools is not None:
                tick = time.monotonic()
                full = step % args.retrieve_every == 0 or step == args.steps
                chosen = subset if full else list(range(0, len(pools.members), 8))
                row.update({('' if full else 'sub_') + k: v for k, v in pools.evaluate(ema, target, chosen).items()})
                row['retrieval_seconds'] = time.monotonic() - tick
                if full:
                    checkpoint(args.out / f'step-{step:07d}-ema.pt', False)
            print(json.dumps(row), flush=True)
            with (args.out / 'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            checkpoint(last, True)
            model.train()
    checkpoint(last, True)


if __name__ == '__main__':
    main()
