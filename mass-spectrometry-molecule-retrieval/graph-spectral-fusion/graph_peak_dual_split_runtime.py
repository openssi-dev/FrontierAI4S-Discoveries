"""Disjoint fixed known head and unchanged selected outside scorer, executed sequentially."""
import time
import numpy as np
from graph_peak_dual_runtime import outside as original_outside

def outside(row):
    # The existing postprocessor imports this legacy symbol as its active-row predicate.
    return True

def score(queries,pools,configuration,root):
    start=time.monotonic();cfg=configuration
    assert cfg['architecture']=='graph_peak_dual_split/v1'
    assert cfg['coefficient']==.125 and cfg['domain']=='all' and cfg['scope']=='all'
    selected=cfg['outside_configuration'];known=cfg['known_configuration']
    assert selected['domain']=='outside' and selected['scope']=='all' and selected['coefficient']==.125
    assert known['domain']=='known' and known['scope']=='all' and known['coefficient']==.125
    architecture=selected['architecture']
    if architecture=='graph_peak_dual/v1':
        from graph_peak_dual_runtime import score as outside_score
    elif architecture=='graph_peak_dual_mean/v1':
        from graph_peak_dual_mean_runtime import score as outside_score
    elif architecture=='graph_peak_dual_wide/v1':
        from graph_peak_dual_wide_runtime import score as outside_score
    elif architecture=='graph_peak_late/v1':
        from graph_peak_late_runtime import score as outside_score
    elif architecture=='graph_peak_global_local/v1':
        from graph_peak_global_local_runtime import score as outside_score
    else:
        raise ValueError(architecture)
    # Preserve the outside invocation's full input list and every encoder batch.
    old,old_report=outside_score(queries,pools,selected,root)
    from graph_peak_dual_known_runtime import score as known_score
    extra,known_report=known_score(queries,pools,known,root)
    assert old.shape==extra.shape==(len(queries),256)
    known_rows=np.array([not original_outside(q) for q in queries],dtype=bool)
    assert np.count_nonzero(old[known_rows])==0 and np.count_nonzero(extra[~known_rows])==0
    combined=old.copy();combined[known_rows]=extra[known_rows]
    assert np.array_equal(combined[~known_rows],old[~known_rows])
    assert np.isfinite(combined).all() and (np.abs(combined)<=1).all()
    return combined,dict(queries=len(queries),known_queries=int(known_rows.sum()),
        outside_queries=int((~known_rows).sum()),outside=old_report,known=known_report,
        outside_component_bitwise_preserved=True,elapsed_seconds=time.monotonic()-start,
        scope='Two disjoint metadata routes. Original selected outside scorer is invoked first and unchanged; one fixed own known-condition head is invoked separately. Fresh supplied structure/spectrum features, sequential singleGPU, no fitting or persistent inference cache.')
