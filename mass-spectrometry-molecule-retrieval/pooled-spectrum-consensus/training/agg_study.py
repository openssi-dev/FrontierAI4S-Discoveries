"""Study pool-level aggregation variants from saved per-query distances (development only)."""
import json, pickle, sys
from pathlib import Path
import numpy as np
root, pred = Path(sys.argv[1]), Path(sys.argv[2])
labels = {}
for line in open('/workspace/data/validation.jsonl'):
    r = json.loads(line); labels[r['query_id']] = r['target_smiles']
import hashlib
queries = [json.loads(l) for l in open(root / 'queries.jsonl')]
pools = {}
for l in open(root / 'candidate_pools.jsonl'):
    r = json.loads(l); pools[r['candidate_pool_id']] = r['candidates']
dist = pickle.load(open(pred / 'distances.pkl', 'rb'))
target_pos = {}
for q in queries:
    cands = pools[q['candidate_pool_id']]
    tid = hashlib.sha256(labels[q['query_id']].encode()).hexdigest()
    pos = [i for i, c in enumerate(cands) if c['candidate_id'] == tid]
    target_pos[q['query_id']] = pos[0] if pos else None
by_pool = {}
for q in queries:
    by_pool.setdefault(q['candidate_pool_id'], []).append(q['query_id'])
def hit(scores):
    h = 0
    for q in queries:
        d = scores[q['query_id']]; t = target_pos[q['query_id']]
        if d is None or t is None: continue
        ids = np.array([c['candidate_id'] for c in pools[q['candidate_pool_id']]])
        order = np.lexsort((ids, d)); h += order[0] == t
    return h / len(queries)
print('independent', hit(dist))
def blend(transform, weight, reducer=np.mean):
    out = {}
    for pid, members in by_pool.items():
        ds = [transform(dist[m]) for m in members if dist[m] is not None]
        if not ds: 
            for m in members: out[m] = None
            continue
        agg = reducer(ds, axis=0)
        for m in members:
            out[m] = agg if dist[m] is None else (1 - weight) * transform(dist[m]) + weight * agg
    return out
ident = lambda d: d
zs = lambda d: (d - d.mean()) / (d.std() + 1e-9)
logd = lambda d: np.log(np.maximum(d, 1e-6))
rank = lambda d: np.argsort(np.argsort(d)).astype(float)
sim = lambda d: -np.log(np.maximum(1 - d, 1e-6))
for name, tf in [('raw', ident), ('z', zs), ('log', logd), ('rank', rank), ('neglog-sim', sim)]:
    print(name, {w: round(hit(blend(tf, w)), 4) for w in [0.5, 0.8, 1.0]})
print('raw median', hit(blend(ident, 1.0, np.median)), 'raw min', hit(blend(ident, 1.0, np.min)))
