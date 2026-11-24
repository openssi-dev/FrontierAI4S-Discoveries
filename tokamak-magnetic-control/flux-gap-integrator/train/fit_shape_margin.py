"""Fit one all-case boundary uncertainty allowance, with whole-plant validation."""
import json,sys,time
from pathlib import Path
import numpy as np

def weighted_quantile(values,weights,quantile):
    order=np.argsort(values);v=values[order];w=weights[order]
    return float(v[np.searchsorted(np.cumsum(w),quantile*w.sum(),side='left')])

def main():
    start=time.monotonic();r=Path('/workspace/research');out=r/'train-r110-shape-margin';assert not out.exists();out.mkdir()
    plan=json.loads((r/'shape-aware-gap-plan.json').read_text());sys.path.insert(0,str(r/plan['observer']));from policy import Controller
    rows=[];sources=[];source_steps=0
    for source in plan['sources']:
        for ep in sorted((r/source).glob('mastu_*')):
            if not ep.is_dir() or not (ep/'summary.json').exists():continue
            case,seed=ep.name.rsplit('_',1);seed=int(seed);assert seed not in plan['excluded_seeds']
            parts=[dict(np.load(p)) for p in sorted(ep.glob('chunk_*.npz'))]
            if not parts:continue
            obs=np.concatenate([p['obs'] for p in parts]);steps=np.concatenate([p['step'] for p in parts]);source_steps+=len(obs)
            summary=json.loads((ep/'summary.json').read_text());c=Controller();c.reset(-c.vmax,c.vmax);c.gap_integral_params[0]=0.
            key=None;items=[]
            for o,t in zip(obs,steps):
                c.act(o)
                if t<1 or t%5:continue
                radial_error=c.est.previous[:32]-c.r_t;gap_error=c.est.gap_observer.previous-c.gap_t
                radial=np.sqrt(np.mean(radial_error**2))
                if radial>=.02 or np.max(abs(gap_error))>=.02:continue
                if key is None or not np.array_equal(c.points,key):
                    tangent=np.roll(c.points,-1,axis=0)-np.roll(c.points,1,axis=0)
                    normal=np.c_[-tangent[:,1],tangent[:,0]];normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
                    direction=(c.points-np.array([.95,0.]))/c.r_t[:,None]
                    cosine=np.abs(np.sum(direction*normal,axis=1));key=c.points.copy()
                proxy=float(np.sqrt(np.mean((radial_error*cosine)**2)))
                truth=float(summary['trace'][int(t)-1]['shape_rms'])
                if not np.isfinite(truth):continue
                items.append([int(t),proxy,truth,radial,*gap_error])
            if not items:continue
            data=np.asarray(items);name=f'{len(rows):03d}.npz';np.savez_compressed(out/name,values=data)
            rows.append(dict(file=name,source=str(ep),case=case,seed=seed,validation=seed in plan['validation_seeds'],samples=len(items)))
            sources.append(dict(source=str(ep),archived_steps=len(obs),samples=len(items)))
    cases=sorted({row['case'] for row in rows});assert len(cases)==7
    def arrays(validation):
        subset=[row for row in rows if row['validation']==validation];values=[];weights=[];labels=[]
        for row in subset:
            d=np.load(out/row['file'])['values'];values.extend(d)
            weights.extend([1/len(cases)/sum(q['case']==row['case'] for q in subset)/len(d)]*len(d));labels.extend([row['case']]*len(d))
        return np.asarray(values),np.asarray(weights),np.asarray(labels)
    train,tw,tc=arrays(False);valid,vw,vc=arrays(True)
    allowance=max(0.,weighted_quantile(train[:,2]-train[:,1],tw,.95))
    def evaluate(values,weights,labels):
        result={}
        for case in ['all']+cases:
            take=np.ones(len(values),bool) if case=='all' else labels==case
            d=values[take];w=weights[take];w=w/w.sum();upper=d[:,1]+allowance;good=d[:,2]<.008
            result[case]=dict(samples=len(d),upper_bound_coverage=float(np.sum(w*(d[:,2]<=upper))),
                positive_budget_good_shape_fraction=float(np.sum(w[good]*(upper[good]<.01))/np.sum(w[good])) if np.any(good) else None,
                mean_allowable_budget_mm=float(1000*np.sum(w*np.minimum(.002,np.maximum(0,.01-upper)))))
        return result
    tm=evaluate(train,tw,tc);vm=evaluate(valid,vw,vc)
    eligible=vm['all']['upper_bound_coverage']>=.90 and min(vm[c]['upper_bound_coverage'] for c in cases)>=.80 and vm['all']['positive_budget_good_shape_fraction']>=.25
    np.savez(out/'shape-margin.npz',uncertainty_m=np.array(allowance),tolerance_m=np.array(.01))
    report=dict(plan=plan,uncertainty_m=allowance,training=tm,validation=vm,eligible_for_runtime_candidate=eligible,
                source_archived_steps=source_steps,sources=sources,training_episodes=sum(not row['validation'] for row in rows),validation_episodes=sum(row['validation'] for row in rows),rows=rows,
                fitted_parameters=1,new_simulator_steps=0,new_gradient_updates=0,wall_s=time.monotonic()-start,
                scope='Development calibration only. Coverage is empirical and does not guarantee future closed-loop boundary compliance.')
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['rows','sources','plan','training']}),flush=True)

if __name__=='__main__':main()
