"""Use one allowance fitted to the worst training-plant error quantile."""
import json,time
from pathlib import Path
import numpy as np
from fit_shape_margin import weighted_quantile

start=time.monotonic();r=Path('/workspace/research');source=r/'train-r110-shape-margin';out=r/'train-r111-robust-shape-margin'
assert not out.exists();out.mkdir();old=json.loads((source/'report.json').read_text());rows=old['rows'];cases=sorted({row['case'] for row in rows})
plan=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),hypothesis='Pooled training quantiles under-cover heterogeneous held-out plants. Fit one shared allowance to the maximum case-balanced95th-percentile error among whole training seeds.',
          source=str(source),validation_gates=old['plan']['validation_gates'],runtime_rule=old['plan']['runtime_rule'],inference='One common scalar; no seed or case-specific lookup',new_simulator_steps=0,automatic_export=False,automatic_publication=False)
(out/'plan.json').write_text(json.dumps(plan,indent=2))
def arrays(subset):
    values=[];weights=[];labels=[]
    represented=sorted({row['case'] for row in subset})
    for row in subset:
        d=np.load(source/row['file'])['values'];values.extend(d)
        weights.extend([1/len(represented)/sum(q['case']==row['case'] for q in subset)/len(d)]*len(d));labels.extend([row['case']]*len(d))
    return np.asarray(values),np.asarray(weights),np.asarray(labels)
byseed={}
for seed in sorted({row['seed'] for row in rows if not row['validation']}):
    values,weights,_=arrays([row for row in rows if not row['validation'] and row['seed']==seed])
    byseed[str(seed)]=max(0.,weighted_quantile(values[:,2]-values[:,1],weights,.95))
allowance=max(byseed.values())
def evaluate(validation):
    values,weights,labels=arrays([row for row in rows if row['validation']==validation]);result={}
    for case in ['all']+cases:
        take=np.ones(len(values),bool) if case=='all' else labels==case
        d=values[take];w=weights[take];w=w/w.sum();upper=d[:,1]+allowance;good=d[:,2]<.008
        result[case]=dict(samples=len(d),upper_bound_coverage=float(np.sum(w*(d[:,2]<=upper))),
            positive_budget_good_shape_fraction=float(np.sum(w[good]*(upper[good]<.01))/np.sum(w[good])) if np.any(good) else None,
            mean_allowable_budget_mm=float(1000*np.sum(w*np.minimum(.002,np.maximum(0,.01-upper)))))
    return result
train=evaluate(False);valid=evaluate(True)
eligible=valid['all']['upper_bound_coverage']>=.90 and min(valid[c]['upper_bound_coverage'] for c in cases)>=.80 and valid['all']['positive_budget_good_shape_fraction']>=.25
np.savez(out/'shape-margin.npz',uncertainty_m=np.array(allowance),tolerance_m=np.array(.01))
report=dict(plan=plan,uncertainty_m=allowance,training_seed_quantiles_m=byseed,training=train,validation=valid,eligible_for_runtime_candidate=eligible,
            source_archived_steps=old['source_archived_steps'],source_preparation_wall_s=old['wall_s'],training_episodes=old['training_episodes'],validation_episodes=old['validation_episodes'],
            fitted_parameters=1,new_simulator_steps=0,new_gradient_updates=0,wall_s=time.monotonic()-start,
            scope='One all-case scalar fitted on training seeds only; empirical held-out coverage is not a future-control guarantee.')
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['training','plan']}),flush=True)
