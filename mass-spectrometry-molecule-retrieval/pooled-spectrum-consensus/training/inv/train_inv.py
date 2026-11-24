#!/usr/bin/env python3
"""Train the inverse branch (``pkg/inverse.FormulaFormer``): annotated spectrum + formula -> Morgan-4096.

Training rows: experimental train-fold spectra annotated under their label formula and the
supplied synthetic corpus (``prepare_inv.py``). Validation: (a) fingerprint loss / cosine on
validation spectra annotated under the label formula (diagnostic), (b) the real retrieval
protocol on an inference-style store (every candidate scored with the fingerprint predicted
under its own formula). Validation never contributes a gradient.
"""
import argparse
import copy
import hashlib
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
from invrun import PoolStore


def targets_of(input_root, cache):
    """Index of the labelled candidate of every validation query (evaluation only)."""
    cache = Path(cache)
    if cache.exists():
        return np.load(cache)
    labels = {}
    for line in open('/workspace/data/validation.jsonl'):
        row = json.loads(line)
        labels[row['query_id']] = hashlib.sha256(row['target_smiles'].encode()).hexdigest()
    ids = {}
    for line in open(Path(input_root) / 'candidate_pools.jsonl'):
        pool = json.loads(line)
        ids[pool['candidate_pool_id']] = {c['candidate_id']: n for n, c in enumerate(pool['candidates'])}
    target = np.array([ids[q['candidate_pool_id']][labels[q['query_id']]]
                       for q in map(json.loads, open(Path(input_root) / 'queries.jsonl'))], dtype=np.int32)
    np.save(cache, target)
    return target


def retrieval(store, target, dist, pools=None):
    """Hit@1 per spectrum and with the pool mean; domain split is reported by the caller."""
    todo = range(len(store.members)) if pools is None else pools
    ind, agg, n = 0, 0, 0
    for s in todo:
        members = store.members[s]
        d = np.stack([dist[i] for i in members])
        t = target[members]
        mean = d.mean(0)
        ind += int((np.argmin(d, axis=1) == t).sum())      # ties are measure-zero for float scores
        agg += int((np.argmin(mean) == t).sum())
        n += len(members)
    return ind / n, agg / n


def isomer_library(real, synth):
    """Same-formula groups over the label molecules of the train fold and of the synthetic corpus.

    Returns (fps [M, bytes], order [M], start [M], size [M]): molecule m (train molecules first,
    then synthetic ones) shares its formula with the molecules order[start[m] : start[m] + size[m]].
    No validation or test structure is involved.
    """
    def roots(store):
        mol = store['mol'].cpu().numpy()
        first = np.full(store['fps'].shape[0], -1, dtype=np.int64)
        first[mol[::-1]] = np.arange(len(mol))[::-1]
        return store['root'].cpu().numpy()[first]

    parts = [roots(real)] + ([roots(synth)] if synth is not None else [])
    _, group, counts = np.unique(np.concatenate(parts), axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    order = np.argsort(group, kind='stable')
    begin = np.concatenate([[0], np.cumsum(counts)[:-1]])
    device = real['fps'].device
    fps = torch.cat([real['fps']] + ([synth['fps']] if synth is not None else []))
    return (fps, torch.from_numpy(order).to(device), torch.from_numpy(begin[group]).to(device),
            torch.from_numpy(counts[group]).to(device))


def contrast_term(logits, bits, molecule, library, k, tau, generator):
    """InfoNCE of the packaged score (cosine between predicted bit probabilities and a candidate
    fingerprint) against ``k`` molecules sampled from the label's own formula group.

    Returns (loss per row [B], target-first indicator [B], rows with at least one decoy [B])."""
    fps, order, start, size = library
    pick = (torch.rand(len(molecule), k, device=logits.device, generator=generator) * size[molecule].unsqueeze(1)).long()
    decoy = order[start[molecule].unsqueeze(1) + pick.minimum(size[molecule].unsqueeze(1) - 1)]
    packed = fps[decoy]                                                       # [B, k, bytes]
    valid = (packed != fps[molecule].unsqueeze(1)).any(-1)                    # same fingerprint (or the label itself) = no decoy
    cand = torch.cat([bits.unsqueeze(1), inverse.unpack_bits(packed)], dim=1)   # [B, 1 + k, bits]
    prob = torch.sigmoid(logits.float())
    sim = torch.einsum('bd,bkd->bk', F.normalize(prob, dim=-1), F.normalize(cand, dim=-1)) / tau
    keep = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
    sim = sim.masked_fill(~keep, float('-inf'))
    return -F.log_softmax(sim, dim=1)[:, 0], sim.argmax(1) == 0, valid.any(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, default=Path('/workspace/research/inv'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pools', default='pools-validation-input.npz')
    p.add_argument('--input', type=Path, default=Path('/workspace/research/validation-input'))
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--real-frac', type=float, default=0.2)
    p.add_argument('--real-balance', type=float, default=0.5, help='real sampling weight = spectra_of_molecule ** -x')
    p.add_argument('--no-synth', action='store_true')
    p.add_argument('--target', default='',
                   help='E56: alternative fingerprint target (inv/alt-NAME built by altfp.py); empty = released Morgan-4096')
    p.add_argument('--heavy-boost', type=float, default=1.0,
                   help='E53: sampling weight of a row x (1 + (boost - 1) * clip((mass - lo) / (hi - lo), 0, 1)); 1 = off')
    p.add_argument('--synth-structures', type=float, default=1.0,
                   help='E59: keep only this fraction of the synthetic STRUCTURES (hash of the structure slot); 1 = all')
    p.add_argument('--extra-store', type=Path,
                   help='E60: additional simulated store in the prepare_inv layout (selfsim.py annotate: our own forward simulations of supplied structures)')
    p.add_argument('--extra-frac', type=float, default=0.0, help='E60: share of the synthetic part of every batch drawn from --extra-store')
    p.add_argument('--heavy-lo', type=float, default=450.0)
    p.add_argument('--heavy-hi', type=float, default=850.0)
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
    p.add_argument('--validate-every', type=int, default=5000)
    p.add_argument('--retrieve-every', type=int, default=10000)
    p.add_argument('--retrieve-pools', type=int, default=0, help='evaluate retrieval on every k-th pool only (0 = all)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--contrast-weight', type=float, default=0.0,
                   help='weight of the same-formula decoy InfoNCE term on the cosine score (0 = off)')
    p.add_argument('--contrast-k', type=int, default=31, help='decoys sampled per spectrum from its formula group')
    p.add_argument('--contrast-tau', type=float, default=0.05)
    p.add_argument('--noise-rate', type=float, default=0.0, help='E68: share of the simulated rows that get spurious annotated peaks')
    p.add_argument('--noise-max', type=int, default=12)
    p.add_argument('--noise-scatter', type=float, default=0.35)
    p.add_argument('--noise-shape', type=float, default=2.0)
    p.add_argument('--noise-real-rate', type=float, default=0.0, help='E70: share of the real rows that get the same spurious peaks')
    p.add_argument('--synth-peak-drop', type=float, default=-1.0, help='E70: peak-drop bound of the simulated rows (default: --peak-drop)')
    p.add_argument('--synth-jitter', type=float, default=-1.0, help='E70: log-normal intensity jitter of the simulated rows (default: --jitter)')
    p.add_argument('--synth-rank-drop', type=float, default=0.0,
                   help='E70: rank-dependent thinning of the simulated rows; per-sample strength uniform in [0, value], 1 = the train-fold share (--rank-keep)')
    p.add_argument('--rank-keep', default='inv/rank_keep.json')
    p.add_argument('--noise-near', type=float, default=0.0, help='E70: share of the spurious peaks that are a small formula step away from a kept peak')
    p.add_argument('--noise-deltas', default='inv/noise_deltas.json', help='E70: train-fold table of those steps (analysis/noise_deltas.py)')
    p.add_argument('--merge-rate', type=float, default=0.0,
                   help='E72: share of the rows replaced by the union spectrum of 2..merge-max rows of the same molecule, adduct and instrument')
    p.add_argument('--merge-max', type=int, default=8)
    p.add_argument('--max-peaks', type=int, default=24, help='E73: peaks per spectrum read from the stores (the stores must hold as many)')
    p.add_argument('--sim-max-peaks', type=int, default=0, help='E73: peaks per simulated row (corpus and --extra-store); 0 = --max-peaks')
    p.add_argument('--merge-agg', default='mean', choices=('mean', 'sqrt'), help='E72: union intensity = mean of the raw or of the square-root intensity')
    p.add_argument('--init', type=Path, help='start model and EMA from the EMA weights of one of OUR OWN runs (fresh optimizer)')
    p.add_argument('--max-steps-this-run', type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    real = invdata.load_padded(args.store / 'real-train.npz', device, args.max_peaks)
    val = invdata.load_padded(args.store / 'real-validation.npz', device, args.max_peaks)
    sim_peaks = args.sim_max_peaks or args.max_peaks
    synth = None if args.no_synth else invdata.load_padded(args.store / 'synth.npz', device, sim_peaks, pad_to=args.max_peaks)
    per_mol = torch.bincount(real['mol']).float()
    real_weight = per_mol[real['mol']] ** -args.real_balance
    synth_weight = None
    if args.heavy_boost != 1.0:
        mono = torch.tensor(inverse.MONO, dtype=torch.float32, device=device)

        def ramp(store):
            mass = store['root'].float() @ mono
            return 1.0 + (args.heavy_boost - 1.0) * ((mass - args.heavy_lo) / (args.heavy_hi - args.heavy_lo)).clamp(0, 1)
        real_weight = real_weight * ramp(real)
        if synth is not None:
            synth_weight = ramp(synth)
    if synth is not None and args.synth_structures < 1.0:
        slot = synth['mol'].long()
        keep = ((slot * 2654435761) % 4294967296).double() / 4294967296.0 < args.synth_structures
        synth_weight = keep.float() if synth_weight is None else synth_weight * keep.float()
        print(json.dumps({'synth_structures_kept': int(torch.unique(slot[keep]).numel()), 'synth_rows_kept': int(keep.sum())}), flush=True)
    extra_store = invdata.load_padded(args.extra_store, device, sim_peaks, pad_to=args.max_peaks) if args.extra_store and args.extra_frac > 0 else None
    if extra_store is not None:
        assert synth is not None and not args.target and extra_store['fps'].shape[1] == synth['fps'].shape[1]
        print(json.dumps({'extra_rows': int(extra_store['root'].shape[0]), 'extra_structures': int(torch.unique(extra_store['mol']).numel())}), flush=True)
    pools = PoolStore(args.store / args.pools, device, max_peaks=args.max_peaks) if args.pools else None
    fp_bits = inverse.FP_BITS
    if args.target:
        alt = args.store / f'alt-{args.target}'
        for store, name in ((real, 'real-train'), (val, 'real-validation'), (synth, 'synth')):
            if store is not None:
                fps = torch.from_numpy(np.load(alt / f'{name}.fps.npy')).to(device)
                assert fps.shape[0] == store['fps'].shape[0]
                store['fps'] = fps
        fp_bits = real['fps'].shape[1] * 8
        if pools is not None:
            fps = torch.from_numpy(np.load(alt / (Path(args.pools).stem + '.cand_fps.npy'))).to(device)
            assert fps.shape[0] == pools.cand_fps.shape[0]
            pools.cand_fps = fps
    target = targets_of(args.input, args.store / f'targets-{args.input.name}.npy') if pools else None
    subset = None if not args.retrieve_pools else list(range(0, len(pools.members), args.retrieve_pools))
    domain = None

    model = inverse.FormulaFormer(dim=args.dim, layers=args.layers, heads=args.heads, dropout=args.dropout, fp_bits=fp_bits).to(device)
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
    if args.init and not last.exists():
        state = torch.load(args.init, map_location=device, weights_only=True)
        model.load_state_dict(state['ema'])
        ema.load_state_dict(state['ema'])
    if last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        step = state['step']
    recipe = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'parameters': sum(q.numel() for q in model.parameters()), 'model': model.config,
              'real_rows': int(real['root'].shape[0]), 'synth_rows': 0 if synth is None else int(synth['root'].shape[0]),
              'stores': {f.name: json.loads(f.read_text()).get('sha256') for f in sorted(args.store.glob('*.manifest.json'))},
              'gpu': torch.cuda.get_device_name(0), 'load_seconds': time.monotonic() - started}
    if args.init:
        recipe['init'] = {'path': str(args.init), 'sha256': hashlib.sha256(args.init.read_bytes()).hexdigest()}
    if extra_store is not None:
        manifest = Path(str(args.extra_store).replace('.npz', '.manifest.json'))
        recipe['extra_store'] = {'path': str(args.extra_store), 'rows': int(extra_store['root'].shape[0]),
                                 'manifest': json.loads(manifest.read_text()) if manifest.exists() else None}
    library = isomer_library(real, synth) if args.contrast_weight > 0 else None
    if library is not None:
        recipe['isomer_library'] = {'molecules': int(library[0].shape[0]),
                                    'with_same_formula_molecule': float((library[3] > 1).float().mean())}
    (args.out / 'recipe.json').write_text(json.dumps(recipe, indent=1) + '\n')
    print(json.dumps(recipe), flush=True)

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 1000003 + step)
    n_real = args.batch if synth is None else max(1, round(args.batch * args.real_frac))
    n_synth = args.batch - n_real
    n_extra = round(n_synth * args.extra_frac) if extra_store is not None else 0
    n_synth -= n_extra
    aug_real = dict(peak_drop=args.peak_drop, truncate=args.truncate, min_keep=args.min_keep, jitter=args.jitter)
    aug_synth = dict(aug_real, energy_drop=args.synth_energy_drop, instrument_drop=args.synth_instrument_drop)
    if args.synth_peak_drop >= 0:
        aug_synth['peak_drop'] = args.synth_peak_drop
    if args.synth_jitter >= 0:
        aug_synth.update(jitter=args.synth_jitter, renorm=True)
    if args.merge_rate > 0:
        merge = dict(merge_rate=args.merge_rate, merge_max=args.merge_max, merge_mean_raw=args.merge_agg == 'mean')
        aug_real.update(merge)
        aug_synth.update(merge)
        for name, store in (('real', real), ('synth', synth), ('extra', extra_store)):
            if store is not None:
                print(json.dumps({'merge_groups': name, **invdata.add_groups(store)}), flush=True)
    if args.synth_rank_drop > 0:
        table = json.load(open(args.rank_keep))
        assert table['schema'] == 'allcond-inverse-rank-keep/v1' and len(table['keep']) == 3
        assert invdata.SODIUM_INDEX == inverse.ADDUCTS.index('[M+Na]+')
        invdata.RANK_KEEP = torch.tensor(table['keep'], dtype=torch.float32)
        aug_synth['rank_drop'] = args.synth_rank_drop
    if args.noise_rate > 0 or args.noise_real_rate > 0:
        assert inverse.H == invdata.H_INDEX
        invdata.RDBE_SIGN = inverse.RDBE_SIGN
        noise = dict(noise_max=args.noise_max, noise_scatter=args.noise_scatter, noise_shape=args.noise_shape)
        if args.noise_near > 0:
            table = json.load(open(args.noise_deltas))
            assert table['elements'] == list(inverse.ELEMENTS)
            invdata.NOISE_DELTAS = torch.tensor(table['deltas'], dtype=torch.long)
            invdata.NOISE_DELTA_WEIGHTS = torch.tensor(table['weights'], dtype=torch.float32)
            noise['noise_near'] = args.noise_near
        if args.noise_rate > 0:
            aug_synth.update(noise, noise_rate=args.noise_rate)
        if args.noise_real_rate > 0:
            aug_real = dict(aug_real, noise_rate=args.noise_real_rate, **noise)

    @torch.no_grad()
    def validate(net):
        net.eval()
        loss, cosine, n = 0.0, 0.0, val['root'].shape[0]
        for start in range(0, n, 4096):
            index = torch.arange(start, min(start + 4096, n), device=device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = net(*invdata.batch_of(val, index)).float()
            bits = inverse.unpack_bits(val['fps'][val['mol'][index]])
            loss += F.binary_cross_entropy_with_logits(logits, bits, reduction='none').mean(1).sum().item()
            cosine += F.cosine_similarity(torch.sigmoid(logits), bits, dim=-1).sum().item()
        return loss / n, cosine / n

    def checkpoint(path, full):
        state = {'ema': ema.state_dict(), 'config': model.config, 'step': step}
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
        index = torch.multinomial(real_weight, n_real, replacement=True, generator=gen)
        parts = [invdata.batch_of(real, index, aug_real, gen)]
        mols = [real['fps'][real['mol'][index]]]
        ids = [real['mol'][index]]
        if n_synth:
            if synth_weight is None:
                index = torch.randint(0, synth['root'].shape[0], (n_synth,), device=device, generator=gen)
            else:
                index = torch.multinomial(synth_weight, n_synth, replacement=True, generator=gen)
            parts.append(invdata.batch_of(synth, index, aug_synth, gen))
            mols.append(synth['fps'][synth['mol'][index]])
            ids.append(synth['mol'][index] + real['fps'].shape[0])
        if n_extra:
            index = torch.randint(0, extra_store['root'].shape[0], (n_extra,), device=device, generator=gen)
            parts.append(invdata.batch_of(extra_store, index, aug_synth, gen))
            mols.append(extra_store['fps'][extra_store['mol'][index]])
            ids.append(extra_store['mol'][index] + real['fps'].shape[0])
        inputs = [torch.cat(x) for x in zip(*parts)]
        bits = inverse.unpack_bits(torch.cat(mols))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(*inputs)
        per = F.binary_cross_entropy_with_logits(logits.float(), bits, reduction='none').mean(1)
        loss = per.mean()
        extra = (0.0, 0.0, 0.0, 0.0)
        if library is not None:
            nce, first, has = contrast_term(logits, bits, torch.cat(ids), library, args.contrast_k, args.contrast_tau, gen)
            loss = loss + args.contrast_weight * nce.mean()
            real_has, synth_has = has[:n_real], has[n_real:]
            extra = (nce[:n_real][real_has].mean().item() if real_has.any() else 0.0,
                     nce[n_real:][synth_has].mean().item() if synth_has.any() else 0.0,
                     first[:n_real][real_has].float().mean().item() if real_has.any() else 0.0,
                     first[n_real:][synth_has].float().mean().item() if synth_has.any() else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for a, b in zip(ema.parameters(), model.parameters()):
                a.lerp_(b, 1 - d)
        window.append((loss.item(), per[:n_real].mean().item(), per[n_real:n_real + n_synth].mean().item() if n_synth else 0.0) + extra
                      + (per[n_real + n_synth:].mean().item() if n_extra else 0.0,))
        if step % 200 == 0:
            w = np.mean(window, axis=0)
            window = []
            row = {'step': step, 'loss': float(w[0]), 'loss_real': float(w[1]), 'loss_synth': float(w[2]),
                   'lr': opt.param_groups[0]['lr'], 'elapsed': time.monotonic() - started,
                   'steps_per_second': (step - run_step) / (time.monotonic() - run_started)}
            if library is not None:
                row.update(nce_real=float(w[3]), nce_synth=float(w[4]), first_real=float(w[5]), first_synth=float(w[6]))
            if n_extra:
                row['loss_extra'] = float(w[7])
            log.write(json.dumps(row) + '\n')
            log.flush()
        if step % args.validate_every == 0 or step == args.steps:
            row = {'step': step, 'elapsed': time.monotonic() - started}
            row['val_loss'], row['val_cos'] = validate(model)
            row['val_loss_ema'], row['val_cos_ema'] = validate(ema)
            if pools is not None and (step % args.retrieve_every == 0 or step == args.steps):
                tick = time.monotonic()
                cos, nll = pools.distances(ema, subset)
                row['ind_cos'], row['agg_cos'] = retrieval(pools, target, cos, subset)
                row['ind_nll'], row['agg_nll'] = retrieval(pools, target, nll, subset)
                row['retrieval_seconds'] = time.monotonic() - tick
                checkpoint(args.out / f'step-{step:07d}-ema.pt', False)
            print(json.dumps(row), flush=True)
            with (args.out / 'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            checkpoint(last, True)
            model.train()
        if args.max_steps_this_run and step - run_step >= args.max_steps_this_run:
            break
    checkpoint(last, True)


if __name__ == '__main__':
    main()
