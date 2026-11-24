"""Compare the GPU scorer with the reference ms-pred sparse entropy distance."""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/workspace/research/ms-pred/src'); sys.path.insert(0, '/workspace/research/allcond/pkg')
import infer
from ms_pred import common
from ms_pred.common.misc_utils import MassSpec
from ms_pred.retrieval.retrieval_benchmark import _entropy_sparse
root, pred = Path(sys.argv[1]), Path(sys.argv[2])
queries = list(infer.read_jsonl(root / 'queries.jsonl'))
pools = {r['candidate_pool_id']: r['candidates'] for r in infer.read_jsonl(root / 'candidate_pools.jsonl')}
inst = lambda n: common.instrument2onehot_pos.get(n or 'Unknown', common.instrument2onehot_pos['Unknown'])
plan = infer.Plan(queries, pools, 4, inst, set(common.ion2onehot_pos))
masses = np.load(pred / 'masses.npy')[0]; intens = np.load(pred / 'intens.npy')[0].astype(np.float32)
mine = pickle.load(open(pred / 'distances.pkl', 'rb'))
worst = 0
for qi in range(0, len(queries), 7):
    q = queries[qi]; group = plan.groups[plan.query_group[qi]]
    peaks = infer.observed_peaks(q)
    dense = common.bin_spectra([np.column_stack(peaks)], num_bins=150000, upper_limit=1500)[0]
    idx = np.flatnonzero(dense > 0).astype(np.uint32); true = (idx, dense[idx])
    cands = []
    for t in group['tasks']:
        if t < 0: cands.append({}); continue
        keep = intens[t] > 0
        spec = np.column_stack([masses[t][keep], intens[t][keep]])
        cands.append({0: MassSpec._bin_spec_sparse(spec, num_bins=150000, upper_limit=1500, pool_fn='add')})
    ref = _entropy_sparse(cands, true, 0)
    diff = np.abs(ref - mine[q['query_id']]).max(); worst = max(worst, diff)
    same_order = (np.argsort(ref, kind='stable')[:5] == np.argsort(mine[q['query_id']], kind='stable')[:5]).all()
    print(qi, len(cands), f'{diff:.2e}', same_order)
print('worst abs diff', worst)
