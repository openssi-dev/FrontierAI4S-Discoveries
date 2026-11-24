"""Fit one slow gap-integral gain using archived all-case errors and shared Jacobians.

This is a reduced quasi-static control study, not nonlinear score evidence. The
same two bounded integrator states and gain serve every target and plant. Whole
plant seeds remain held out. No source trajectory is regenerated.
"""
import json,sys,time
from pathlib import Path
import numpy as np

root=Path('/workspace/research');out=root/'gap-integral-design';assert not out.exists();out.mkdir();start=time.monotonic()
sys.path.insert(0,str(root/'candidates/r078-field-gap-reserve'))
from policy import Controller,polar,interp_periodic

rows=[];arrays=[];steps=0
sources=[root/'data-r001-wide',root/'data-r001-wide-extended']
for source in sources:
 for ep in sorted(source.glob('mastu_*')):
  if not ep.is_dir() or not (ep/'summary.json').exists():continue
  case,seed=ep.name.rsplit('_',1);seed=int(seed)
  chunks=[dict(np.load(f)) for f in sorted(ep.glob('chunk_*.npz'))]
  if not chunks:continue
  d={k:np.concatenate([x[k] for x in chunks]) for k in ['obs','rho','xlow','xup','gaps','step']}
  summary=json.loads((ep/'summary.json').read_text());c=Controller();c.reset(-c.vmax,c.vmax)
  # A transient and late near-equilibrium frame from each trajectory, determined
  # without examining any candidate outcome. Replaying every observation preserves
  # the inherited field correction's causal low-pass state.
  wanted={min(50,len(d['obs'])-1),min(max(0,len(d['obs'])-26),1000)}
  for j,o in enumerate(d['obs']):
   c.act(o);steps+=1
   if j not in wanted:continue
   est=np.r_[c.est.previous,c.est.gap_observer.previous]
   theta,_=polar(c.points)
   truth=np.r_[interp_periodic(theta,d['rho'][j]),d['xlow'][j],d['xup'][j],d['gaps'][j]]
   error=c.native_target-est;true_error=c.native_target-truth
   if not np.isfinite(true_error).all() or np.sqrt(np.mean(true_error[:32]**2))>.03 or max(abs(error[36:38]))>.03:continue
   mask=0
   for k in range(2):
    if k<c.nx and np.all(abs(error[32+2*k:34+2*k])<c.p['x_gate']):mask|=1<<k
    else:error[32+2*k:34+2*k]=0;true_error[32+2*k:34+2*k]=0
   K=c.native_operators[mask]/c.S[:,None]
   lo=(np.r_[c.lo[1:],c.lim[11,0]]-o[501:512])/c.S
   hi=(np.r_[c.hi[1:],c.lim[11,1]]-o[501:512])/c.S
   arrays.append(dict(A=c.A_all.copy(),K=K.copy(),error=error,true_error=true_error,lo=lo,hi=hi))
   rows.append(dict(source=str(ep),case=case,seed=seed,step=int(d['step'][j]),split='validation' if seed in [21016,21020,21024] else 'train'))
cases=sorted({r['case'] for r in rows});assert len(cases)==7
data={k:np.array([r[k] for r in arrays]) for k in arrays[0]};N=len(rows);dt=.0005;cap=.02
rates=np.r_[np.full(10,300.),150.]
def simulate(gain):
 q=np.zeros((N,11));h=np.zeros((N,2));losses=[];metrics=[];bound_hits=np.zeros(N)
 for t in range(400):
  change=np.einsum('nij,nj->ni',data['A'],q);error=data['error']-change
  eligible=(np.mean(error[:,:32]**2,axis=1)<.02**2)&(np.max(abs(error[:,36:38]),axis=1)<.02)
  h=np.clip(h+dt*gain*error[:,36:38]*eligible[:,None],-cap,cap)
  control=np.clip(error,-.05,.05);control[:,36:38]=np.clip(control[:,36:38]+h,-.05,.05)
  dq=rates*np.einsum('nij,nj->ni',data['K'],control)*dt
  proposal=q+dq;bound_hits+=(np.any((proposal<data['lo'])|(proposal>data['hi']),axis=1))
  q=np.clip(proposal,data['lo'],data['hi'])
  if t>=200:
   actual=data['true_error']-np.einsum('nij,nj->ni',data['A'],q)
   metric=np.column_stack((np.sqrt(np.mean(actual[:,:32]**2,axis=1)),abs(actual[:,36:38]),abs(actual[:,33])))
   metrics.append(metric)
 mean=np.mean(metrics,axis=0);ratio=mean/np.array([.01,.008,.008,.01])
 # A margin on gaps covers measured observer errors. All four physical geometry
 # objectives enter; no case-specific gain or score override is introduced.
 score=np.mean(ratio**2,axis=1)+np.maximum(ratio.max(1)-1,0)**2+.1*bound_hits/400
 bycase={}
 for split in ['train','validation']:
  bycase[split]={case:dict(samples=sum(r['case']==case and r['split']==split for r in rows),
   loss=float(np.mean(score[[r['case']==case and r['split']==split for r in rows]])),
   mean_geometry_cm=(100*np.mean(mean[[r['case']==case and r['split']==split for r in rows]],axis=0)).tolist()) for case in cases}
 return dict(gain_per_s=gain,score={s:float(np.mean([v['loss'] for v in bycase[s].values()])) for s in bycase},bycase=bycase)
search=[simulate(g) for g in [0.,5.,10.,20.,40.,80.]]
ranked=sorted(search,key=lambda r:r['score']['train']);selected=min(ranked[:2],key=lambda r:r['score']['validation'])
np.savez(out/'data.npz',**data)
report=dict(hypothesis='Slow bounded integration removes the measured gap residual left by the competing boundary objective.',
 rows=rows,samples=N,source_control_steps=steps,new_simulator_steps=0,search=search,selected=selected,
 cap_m=cap,gate_shape_rms_m=.02,gate_gap_max_m=.02,validation_seeds=[21016,21020,21024],
 selection='Two lowest equal-case training losses, then held-out-plant loss; one global gain.',
 limitations='Quasi-static inherited Jacobians with ideal current tracking; no supply dynamics, passive-state evolution or nonlinear critical-point prediction. Nonlinear pilot required.',
 wall_s=time.monotonic()-start)
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['rows','search']},indent=2))
