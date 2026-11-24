"""Robustness input for the union-spectrum input of the inverse branch (E72): the edge root plus odd GROUPS.

make_edge_groups.py EDGE_ROOT OUT_ROOT

No labels are read. Every added case is a new pool with three or more spectra of one adduct, so that the
package merges them (`invrun.merged_queries`): groups of empty spectra, of an unsupported adduct, of spectra
with zero / negative intensities, non-positive m/z, duplicate and unsorted peaks, 900 peaks, identical
spectra, a single-candidate pool, a pool without any usable candidate, a group mixing spectra with and
without a recorded energy. `make_edge_root.py check OUT_ROOT RANKINGS` verifies the output.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path


def read(path):
    return [json.loads(line) for line in open(path)]


def write(path, rows):
    with open(path, 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    queries, pools = read(source / 'queries.jsonl'), read(source / 'candidate_pools.jsonl')
    by_pool = {p['candidate_pool_id']: p for p in pools}
    extra_queries, extra_pools = [], []

    def group(index, note, edits, pool_edit=None):
        """New pool (a copy of the pool of query ``index``) with one clone of that query per entry of ``edits``."""
        pool = copy.deepcopy(by_pool[queries[index]['candidate_pool_id']])
        pool['candidate_pool_id'] = hashlib.sha256(f'edge-group-pool-{note}'.encode()).hexdigest()
        if pool_edit is not None:
            pool_edit(pool['candidates'])
        extra_pools.append(pool)
        for n, changes in enumerate(edits):
            q = copy.deepcopy(queries[index])
            q['query_id'] = hashlib.sha256(f'edge-group-{note}-{n}'.encode()).hexdigest()
            q['candidate_pool_id'] = pool['candidate_pool_id']
            q.update(changes)
            extra_queries.append(q)

    def cand(smiles):
        return {'candidate_id': hashlib.sha256(smiles.encode()).hexdigest(), 'smiles': smiles}

    base = queries[0]
    mzs, intens = list(base['mzs']), list(base['intensities'])
    sodium = dict(adduct='[M+Na]+', collision_energy=None)
    group(0, 'all-empty', [dict(sodium, mzs=[], intensities=[])] * 3)
    group(1, 'unknown-adduct', [dict(adduct='[M+K]+')] * 4)
    group(2, 'mixed-odd-sodium', [
        dict(sodium, mzs=[], intensities=[]),
        dict(sodium, intensities=[0.0] * len(queries[2]['mzs'])),
        dict(sodium, mzs=[91.0542], intensities=[1.0]),
        dict(sodium, mzs=[50.0 + 0.37 * i for i in range(900)], intensities=[((i * 37) % 101 + 1) / 101 for i in range(900)]),
        dict(sodium)])
    group(3, 'domain-odd', [
        dict(adduct='[M+H]+', collision_energy=10.0, mzs=[200.1, 100.05, 200.1, 150.07, 0.0, -5.0], intensities=[0.5, 1.0, 0.5, 0.2, 0.3, 0.4]),
        dict(adduct='[M+H]+', collision_energy=20.0, mzs=[queries[3]['precursor_mz'] + 5.0, 100.05], intensities=[1.0, -0.5]),
        dict(adduct='[M+H]+', collision_energy=40.0),
        dict(adduct='[M+H]+', collision_energy=40.0, intensities=[0.0] * len(queries[3]['mzs']))])
    group(4, 'identical', [dict()] * 6)
    group(5, 'single-candidate', [dict(sodium)] * 3, pool_edit=lambda c: c.__delitem__(slice(1, None)))
    group(6, 'no-usable-candidate', [dict(sodium)] * 3,
          pool_edit=lambda c: (c.clear(), c.extend([cand('not a smiles'), cand('[Na+].[Cl-]'), cand('[Fe+2]')])))
    group(7, 'energy-mixed', [dict(adduct='[M+H]+', collision_energy=e) for e in (None, None, None, 15.0, 30.0, 45.0, 60.0)])
    group(8, 'two-plus-two', [dict(adduct='[M+H]+', collision_energy=30.0)] * 2 + [dict(sodium)] * 2)
    group(9, 'close-peaks', [dict(sodium, mzs=[100.000 + 0.004 * i for i in range(60)], intensities=[1.0] * 60)] * 3)
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'queries.jsonl', queries + extra_queries)
    write(out / 'candidate_pools.jsonl', pools + extra_pools)
    json.dump({'schema': 'development-robustness-input', 'queries': len(queries) + len(extra_queries),
               'pools': len(pools) + len(extra_pools), 'edge_group_queries': len(extra_queries)}, open(out / 'manifest.json', 'w'), indent=2)
    print('queries', len(queries) + len(extra_queries), 'pools', len(pools) + len(extra_pools), 'added', len(extra_queries))


if __name__ == '__main__':
    main()
