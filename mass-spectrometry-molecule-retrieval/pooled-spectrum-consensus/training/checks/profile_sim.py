"""Where does simulation time go, and what do cheaper numerics change? (development only)

profile_sim.py BUILD_DIR INPUT_ROOT [--batches 12] [--batch-size 128]

Loads the first forward member of BUILD_DIR/model.pt, featurizes the first simulation batches
of INPUT_ROOT in-process, and times `predict_topk` (GPU synchronised) under
  fp32      the released numerics,
  tf32      torch.backends.cuda.matmul.allow_tf32 = True,
  bf16      torch.autocast(bfloat16),
reporting simulations per second and the deviation of the predicted masses / intensities from
fp32, followed by an operator profile of the fp32 path. No labels are read.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('--batches', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--profile', action='store_true')
    args = p.parse_args()
    sys.path.insert(0, str(args.build.resolve()))
    sys.path.insert(0, str(args.build.resolve() / 'vendor'))
    import infer
    from ms_pred import common
    from fastfeat import expand_graphormer
    config = json.loads((args.build / 'model_config.json').read_text())
    queries = list(infer.read_jsonl(args.root / 'queries.jsonl'))
    pools = {r['candidate_pool_id']: r['candidates'] for r in infer.read_jsonl(args.root / 'candidate_pools.jsonl')}
    inst = lambda name: common.instrument2onehot_pos.get(name or 'Unknown', common.instrument2onehot_pos['Unknown'])
    plan = infer.Plan(queries, pools, 6, inst, set(common.ion2onehot_pos))
    size = args.batch_size or int(config['inference_batch_size'])
    dataset = infer.TaskBatches(plan, size, config['model'])
    members = infer.load_members([args.build / 'model.pt'])[0]
    device = torch.device('cuda')
    model = infer.build_model(members[0], device)
    k = int(config['sparse_k'])
    batches = []
    for number in range(min(args.batches, len(dataset))):
        batch = dataset[number]
        if batch is None:
            continue
        batch.pop('task_index')
        compact = {key: value.to(device) for key, value in batch.pop('graphormer_compact').items()}
        batch = {key: value.to(device) for key, value in batch.items()}
        batch['graphormer_input'] = expand_graphormer(compact)
        batches.append(batch)
    rows = sum(int(b['num_atoms'].shape[0]) for b in batches)

    def run(mode):
        torch.backends.cuda.matmul.allow_tf32 = mode == 'tf32'
        torch.backends.cudnn.allow_tf32 = mode != 'fp32-strict'
        out = []
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            for batch in batches:
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mode == 'bf16'):
                    mass, top = infer.predict_topk(model, batch, k)
                out.append((mass.double().cpu(), top.double().cpu()))
        torch.cuda.synchronize()
        return time.monotonic() - started, out

    run('fp32')                                    # warm-up
    reference = None
    for mode in ('fp32', 'tf32', 'bf16', 'fp32', 'tf32', 'bf16'):
        seconds, out = run(mode)
        line = {'mode': mode, 'batch_size': size, 'simulations': rows, 'seconds': round(seconds, 3),
                'per_second': round(rows / seconds, 1)}
        if reference is None:
            reference = out
        else:
            mass_dev, top_dev, moved = 0.0, 0.0, 0
            total = 0
            for (m0, t0), (m1, t1) in zip(reference, out):
                # compare as sets of peaks: sort by mass
                o0, o1 = torch.argsort(m0, dim=1), torch.argsort(m1, dim=1)
                a, b = torch.gather(m0, 1, o0), torch.gather(m1, 1, o1)
                ta, tb = torch.gather(t0, 1, o0), torch.gather(t1, 1, o1)
                same = (a - b).abs() < 1e-3
                moved += int((~same).sum())
                total += a.numel()
                mass_dev = max(mass_dev, float((a - b).abs()[same].max()) if same.any() else 0.0)
                top_dev = max(top_dev, float((ta - tb).abs()[same].max()) if same.any() else 0.0)
            line.update(peaks=total, peaks_not_aligned=moved, max_mass_dev_aligned=mass_dev, max_inten_dev_aligned=top_dev)
        print(json.dumps(line), flush=True)
    if args.profile:
        torch.backends.cuda.matmul.allow_tf32 = False
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.inference_mode():
                for batch in batches[:4]:
                    infer.predict_topk(model, batch, k)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=18, max_name_column_width=40))
        print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=18, max_name_column_width=40))


if __name__ == '__main__':
    main()
