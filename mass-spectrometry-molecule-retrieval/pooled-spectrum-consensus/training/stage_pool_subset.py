#!/usr/bin/env python3
"""Fixed validation subset made of whole candidate pools (all spectra of a pool stay together).

Pools are selected by a salted hash of the pool id, so the subset is stable and
independent of any label. Used only for development diagnostics.
"""
import argparse, hashlib, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, default=Path('/workspace/research/validation-input'))
p.add_argument('--output', type=Path, required=True)
p.add_argument('--fraction', type=float, default=0.12)
p.add_argument('--salt', default='subset-v1')
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
keep = lambda pid: int(hashlib.sha256((a.salt + pid).encode()).hexdigest()[:8], 16) / 2**32 < a.fraction
nq = npool = 0
h = hashlib.sha256()
with (a.source / 'queries.jsonl').open() as src, (a.output / 'queries.jsonl').open('w') as dst:
    for line in src:
        if keep(json.loads(line)['candidate_pool_id']):
            dst.write(line); h.update(line.encode()); nq += 1
with (a.source / 'candidate_pools.jsonl').open() as src, (a.output / 'candidate_pools.jsonl').open('w') as dst:
    for line in src:
        if keep(json.loads(line)['candidate_pool_id']):
            dst.write(line); npool += 1
(a.output / 'manifest.json').write_text(json.dumps({'schema': 'development-subset', 'queries': nq, 'pools': npool,
    'fraction': a.fraction, 'salt': a.salt, 'queries_sha256': h.hexdigest()}, indent=2) + '\n')
print(nq, npool, h.hexdigest())
