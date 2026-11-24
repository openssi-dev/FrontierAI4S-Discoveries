"""Fit one conservative internal solenoid reserve from all-case current/noise trajectories."""
import json,time
from collections import Counter
from pathlib import Path
import numpy as np
root=Path('/workspace/research');out=root/'train-r056-solenoid-reserve';out.mkdir(exist_ok=True);start=time.monotonic()
records=[];sources=[];held=[21016,21020,21024]
for ep in sorted((root/'data-r001-wide-extended').glob('mastu_*')):
    if not ep.is_dir():continue
    case,seed=ep.name.rsplit('_',1);seed=int(seed);previous=None;steps=0;paths=[]
    for path in sorted(ep.glob('fields_*.npz')):
        fields=dict(np.load(path));chunks=dict(np.load(path.with_name(path.name.replace('fields_','chunk_'))))
        index={int(s):i for i,s in enumerate(chunks['step'])};steps+=len(chunks['step']);paths.append(str(path))
        for j,step in enumerate(fields['step']):
            truth=float(fields['true_I'][j,0]);measurement=float(chunks['obs'][index[int(step)],500])
            change=0. if previous is None else abs(truth-previous[1])/max(int(step)-previous[0],1)
            previous=(int(step),truth)
            if not np.isfinite(truth+measurement+change):continue
            records.append(dict(case=case,seed=seed,noise=abs(measurement-truth),change=change,validation=seed in held))
    sources.append(dict(episode=ep.name,source_control_steps=steps,fields=paths))
def quantile(rows,key,q):
    counts=Counter(r['case'] for r in rows);x=np.array([r[key] for r in rows]);w=np.array([1/counts[r['case']] for r in rows]);order=np.argsort(x)
    return float(np.interp(q,np.cumsum(w[order])/w.sum(),x[order]))
train=[r for r in records if not r['validation']];validation=[r for r in records if r['validation']]
noise=quantile(train,'noise',.999);change=quantile(train,'change',.999)
# Fixed engineering allowances: the reference governor's 400 A tracking band,
# 1.5x the learned diagnostic tail, and two command intervals of measured slew.
training_reserve=float(np.clip(np.ceil((400+1.5*noise+2*change)/100)*100,1500,5500))
calibration_noise=quantile(validation,'noise',.999);calibration_change=quantile(validation,'change',.999)
calibration_reserve=float(np.clip(np.ceil((400+1.5*calibration_noise+2*calibration_change)/100)*100,1500,5500))
reserve=max(training_reserve,calibration_reserve)
report=dict(reserve_a=reserve,original_reserve_a=6600.,soft_solenoid_limits_a=[-55000+reserve,55000-reserve],
    training_reserve_a=training_reserve,calibration_reserve_a=calibration_reserve,
    unchanged_physical_limits_a=[-55000,55000],train_noise_quantile_a=noise,train_current_increment_quantile_a=change,
    validation_noise_quantile_a=quantile(validation,'noise',.999),validation_current_increment_quantile_a=quantile(validation,'change',.999),
    train_frames=len(train),validation_frames=len(validation),validation_seeds=held,source_control_steps=sum(r['source_control_steps'] for r in sources),
    sources=sources,new_controlled_steps=0,fit_wall_s=time.monotonic()-start,
    method='Case-balanced .999 quantiles. Reserve=max(1500, round up to 100 A of 400 + 1.5*diagnostic tail + 2*per-step current slew), capped at 5500 A. The calibration split can raise the training reserve; it is used for selection, not an independent performance test.',
    scope='One jointly fitted internal reference reserve; physical current limits are untouched. Tail allowances are a design heuristic, not a robustness guarantee.')
(out/'report.json').write_text(json.dumps(report,indent=2));np.savez(out/'solenoid-reserve.npz',reserve_a=reserve)
print(json.dumps({k:v for k,v in report.items() if k!='sources'}),flush=True)
