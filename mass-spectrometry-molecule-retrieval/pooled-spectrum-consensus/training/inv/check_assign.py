"""Check of inverse.SubformulaTable against the sub-formula tables shipped with the synthetic corpus."""
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pkg'))
import inverse

db = sqlite3.connect('file:/tmp/synth/subformulae.sqlite?mode=ro', uri=True)
rows = db.execute("SELECT spec, payload FROM subformulae WHERE spec >= ? LIMIT 400", (sys.argv[1] if len(sys.argv) > 1 else 'msg_synth_filt_part_004',)).fetchall()
same = total = missing = 0
elapsed = 0.0
sizes = []
for spec, payload in rows:
    p = json.loads(payload)
    table = p.get('output_tbl')
    if not table:
        continue
    root = inverse.parse_formula(p['cand_form'])
    mz = np.asarray(table['mz'])
    start = time.perf_counter()
    sub = inverse.SubformulaTable(root)
    found, counts, err = sub.assign(mz - inverse.ION_SHIFT[p['cand_ion']], inverse.tolerance_of(mz, 20, 0.004))
    elapsed += time.perf_counter() - start
    sizes.append(sub.count)
    for i, text in enumerate(table['formula']):
        total += 1
        if not found[i]:
            missing += 1
        elif np.array_equal(counts[i], inverse.parse_formula(text)):
            same += 1
        elif total - same - missing < 6:
            print('differs', spec, p['cand_form'], mz[i], text, dict(zip(inverse.ELEMENTS, counts[i])), err[i], table['abs_mass_diff'][i])
print(f'peaks {total} identical {same} unassigned {missing}; {elapsed / len(rows) * 1000:.2f} ms per spectrum; heavy combos median {np.median(sizes):.0f} max {max(sizes)}')
