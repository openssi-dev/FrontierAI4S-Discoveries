#!/usr/bin/env python3
"""Development tool: turn saved per-query distances into rankings for a given
pool-aggregation weight (same rule as ``pkg/infer.py::aggregate``) without
re-simulating. Usage: rerank.py INPUT_ROOT PRED_DIR OUTPUT_RANKINGS --weight W
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_root', type=Path)
    parser.add_argument('pred', type=Path, nargs='+')
    parser.add_argument('output', type=Path)
    parser.add_argument('--weight', type=float, default=1.0)
    args = parser.parse_args()
    queries = [json.loads(line) for line in open(args.input_root / 'queries.jsonl')]
    pools = {}
    for line in open(args.input_root / 'candidate_pools.jsonl'):
        row = json.loads(line)
        pools[row['candidate_pool_id']] = np.array([c['candidate_id'] for c in row['candidates']])
    members = [pickle.load(open(p / 'distances.pkl', 'rb')) for p in args.pred]
    dist = {}
    for q in queries:
        ds = [m[q['query_id']] for m in members]
        dist[q['query_id']] = None if any(d is None for d in ds) else np.mean(ds, axis=0)
    by_pool = {}
    for q in queries:
        by_pool.setdefault(q['candidate_pool_id'], []).append(q['query_id'])
    final = {}
    for pid, qids in by_pool.items():
        scored = [dist[q] for q in qids if dist[q] is not None]
        mean = np.mean(scored, axis=0) if scored else None
        for q in qids:
            if dist[q] is None:
                final[q] = mean if (mean is not None and args.weight > 0) else np.ones(len(pools[pid]))
            else:
                final[q] = (1 - args.weight) * dist[q] + args.weight * mean
    with open(args.output, 'w') as out:
        for q in queries:
            ids = pools[q['candidate_pool_id']]
            order = np.lexsort((ids, final[q['query_id']]))
            out.write(json.dumps({'query_id': q['query_id'], 'ranking': ids[order].tolist()}) + '\n')


if __name__ == '__main__':
    main()
