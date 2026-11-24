"""Robustness input: the tiny validation subset with deliberately odd queries and candidates.

make_edge_root.py SOURCE_ROOT OUT_ROOT

No labels are read. The released package must write one complete ranking (a permutation of the
pool's candidate ids) for every query of this input without crashing. `check` verifies that.

make_edge_root.py check OUT_ROOT RANKINGS.jsonl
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


def check(root, rankings):
    queries = read(Path(root) / 'queries.jsonl')
    pools = {p['candidate_pool_id']: [c['candidate_id'] for c in p['candidates']] for p in read(Path(root) / 'candidate_pools.jsonl')}
    ranked = {r['query_id']: r['ranking'] for r in read(rankings)}
    bad = 0
    for q in queries:
        got = ranked.get(q['query_id'])
        if got is None or sorted(got) != sorted(pools[q['candidate_pool_id']]):
            bad += 1
            print('BAD', q['query_id'], q.get('note'))
    print(f'queries {len(queries)} rankings {len(ranked)} incomplete {bad}')
    return bad


def main():
    if sys.argv[1] == 'check':
        sys.exit(1 if check(sys.argv[2], sys.argv[3]) else 0)
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    queries, pools = read(source / 'queries.jsonl'), read(source / 'candidate_pools.jsonl')
    by_pool = {p['candidate_pool_id']: p for p in pools}
    extra_queries, extra_pools = [], []

    def clone(index, note, pool_edit=None, **changes):
        q = copy.deepcopy(queries[index])
        q['query_id'] = hashlib.sha256(f'edge-{note}'.encode()).hexdigest()
        q.update(changes)
        if pool_edit is not None:
            pool = copy.deepcopy(by_pool[q['candidate_pool_id']])
            pool['candidate_pool_id'] = hashlib.sha256(f'edge-pool-{note}'.encode()).hexdigest()
            pool_edit(pool['candidates'])
            q['candidate_pool_id'] = pool['candidate_pool_id']
            extra_pools.append(pool)
        extra_queries.append(q)

    def cand(smiles):
        return {'candidate_id': hashlib.sha256(smiles.encode()).hexdigest(), 'smiles': smiles}

    clone(0, 'no-peaks', mzs=[], intensities=[])
    clone(1, 'zero-intensities', intensities=[0.0] * len(queries[1]['mzs']))
    clone(2, 'one-peak', mzs=[91.0542], intensities=[1.0])
    clone(3, 'peaks-above-precursor', mzs=[queries[3]['precursor_mz'] + 5.0, queries[3]['precursor_mz'] + 9.0], intensities=[1.0, 0.5])
    clone(4, 'unknown-adduct', adduct='[M+K]+')
    clone(5, 'ammonium-adduct', adduct='[M+NH4]+')
    clone(6, 'negative-adduct', adduct='[M-H]-')
    clone(7, 'instrument-none', instrument_type=None)
    clone(8, 'instrument-unknown', instrument_type='FT-ICR')
    clone(9, 'energy-none', collision_energy=None)
    clone(10, 'energy-zero', collision_energy=0.0)
    clone(11, 'energy-huge', collision_energy=400.0)
    clone(12, 'energy-fraction', collision_energy=17.3)
    clone(13, 'precursor-huge', precursor_mz=1830.52, mzs=[150.1, 900.4, 1620.7, 1700.2], intensities=[0.2, 1.0, 0.4, 0.1])
    clone(14, 'precursor-tiny', precursor_mz=45.03, mzs=[18.03, 27.02, 44.9], intensities=[1.0, 0.3, 0.2])
    clone(15, 'many-peaks', mzs=[50.0 + 0.37 * i for i in range(900)], intensities=[((i * 37) % 101 + 1) / 101 for i in range(900)])
    clone(16, 'unsorted-duplicate-peaks', mzs=[200.1, 100.05, 200.1, 150.07], intensities=[0.5, 1.0, 0.5, 0.2])
    clone(17, 'single-candidate', pool_edit=lambda c: c.__delitem__(slice(1, None)))
    clone(18, 'two-candidates', pool_edit=lambda c: c.__delitem__(slice(2, None)))
    clone(19, 'odd-candidates', pool_edit=lambda c: c.extend([
        cand('not a smiles'), cand(''), cand('[Na+].[Cl-]'), cand('C[Se]C'), cand('c1ccccc1[Hg]Cl'), cand('[Fe+2]'),
        cand('CC(=O)O.CCN'), cand('C[N+](C)(C)C'), cand('[O-]C(=O)c1ccccc1'), cand('C' * 180), cand('[2H]C([2H])([2H])O'),
        cand('N[C@@H](C)C(=O)' + 'N[C@@H](C)C(=O)' * 40 + 'O'), cand('C1CC1' * 1), cand('[13CH3]O'), cand('B(O)(O)c1ccccc1'),
        cand('C[Si](C)(C)O'), cand('FC(F)(F)S(=O)(=O)O'), cand('[H][H]'), cand('C')]))
    clone(20, 'all-odd-candidates', pool_edit=lambda c: (c.clear(), c.extend([cand('not a smiles'), cand('[Na+].[Cl-]'), cand('[Fe+2]')])))
    clone(21, 'sodium-no-peaks', adduct='[M+Na]+', mzs=[], intensities=[])
    clone(22, 'int-typed-values', collision_energy=30, precursor_mz=int(round(queries[22]['precursor_mz'])))
    clone(23, 'energy-none-unknown-instrument-sodium', adduct='[M+Na]+', collision_energy=None, instrument_type=None)
    out.mkdir(parents=True, exist_ok=True)
    notes = {}
    for q, note in zip(extra_queries, [None] * len(extra_queries)):
        pass
    write(out / 'queries.jsonl', queries + extra_queries)
    write(out / 'candidate_pools.jsonl', pools + extra_pools)
    json.dump({'schema': 'development-robustness-input', 'queries': len(queries) + len(extra_queries),
               'pools': len(pools) + len(extra_pools), 'edge_queries': len(extra_queries)}, open(out / 'manifest.json', 'w'), indent=2)
    print('queries', len(queries) + len(extra_queries), 'pools', len(pools) + len(extra_pools))


if __name__ == '__main__':
    main()
