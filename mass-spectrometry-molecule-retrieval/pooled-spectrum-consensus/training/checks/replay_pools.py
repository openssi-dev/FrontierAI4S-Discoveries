"""Pool-level comparison of two ranking files on their common queries (validation labels: analysis only).

replay_pools.py NEW/rankings.jsonl BASE/rankings.jsonl [--list N]

Prints per-query and pool-macro Hit@1/5/20 of both files, the pools that enter / leave the top 1,
and (with --list) the largest changed pools with their size and label ranks.
"""
import argparse
import collections
import hashlib
import json

import numpy as np

DATA = '/workspace/data'


def load(path):
    return {r['query_id']: r['ranking'] for r in map(json.loads, open(path))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('new')
    p.add_argument('base')
    p.add_argument('--list', type=int, default=0)
    args = p.parse_args()
    new, base = load(args.new), load(args.base)
    truth, pool = {}, {}
    for line in open(f'{DATA}/validation.jsonl'):
        r = json.loads(line)
        if r['query_id'] in new and r['query_id'] in base:
            truth[r['query_id']] = hashlib.sha256(r['target_smiles'].encode()).hexdigest()   # the scorer's molecule id
            pool[r['query_id']] = r['candidate_pool_id']
    assert all(v is not None for v in truth.values()), 'label field not found'
    members = collections.defaultdict(list)
    for q in truth:
        members[pool[q]].append(q)

    def rank(table, q):
        return table[q].index(truth[q]) + 1 if truth[q] in table[q] else 10 ** 6

    rn = {q: rank(new, q) for q in truth}
    rb = {q: rank(base, q) for q in truth}
    out = {'queries': len(truth), 'pools': len(members)}
    for n in (1, 5, 20):
        out[f'hit{n}'] = [round(float(np.mean([rb[q] <= n for q in truth])), 4), round(float(np.mean([rn[q] <= n for q in truth])), 4)]
        out[f'macro{n}'] = [round(float(np.mean([np.mean([rb[q] <= n for q in qs]) for qs in members.values()])), 4),
                            round(float(np.mean([np.mean([rn[q] <= n for q in qs]) for qs in members.values()])), 4)]
    gain = [(len(qs), pid) for pid, qs in members.items() if np.mean([rn[q] <= 1 for q in qs]) > np.mean([rb[q] <= 1 for q in qs])]
    loss = [(len(qs), pid) for pid, qs in members.items() if np.mean([rn[q] <= 1 for q in qs]) < np.mean([rb[q] <= 1 for q in qs])]
    out['pools_gain'], out['pools_loss'] = len(gain), len(loss)
    out['queries_gain'] = int(sum(rn[q] <= 1 and rb[q] > 1 for q in truth))
    out['queries_loss'] = int(sum(rn[q] > 1 and rb[q] <= 1 for q in truth))
    print(json.dumps(out))
    if args.list:
        for tag, rows in (('gain', gain), ('loss', loss)):
            for size, pid in sorted(rows, reverse=True)[:args.list]:
                qs = members[pid]
                print(tag, 'size', size, 'base rank', int(np.median([rb[q] for q in qs])), '-> new', int(np.median([rn[q] for q in qs])), pid[:10])


if __name__ == '__main__':
    main()
