"""Fit a shared gap integrator with a2mm whole-boundary deformation budget.

The bound is on the inherited linear model's equilibrium response to the
integral alone. It is not a guarantee on the nonlinear plasma boundary.
"""
import json,time
from pathlib import Path
import numpy as np

root=Path('/workspace/research');out=root/'shape-bounded-gap-design';assert not out.exists();out.mkdir();start=time.monotonic()
source=root/'gap-integral-design';old=json.loads((source/'report.json').read_text());data=dict(np.load(source/'data.npz'));rows=old['rows'];cases=sorted({r['case'] for r in rows});N=len(rows)
plan=dict(hypothesis='Bound the whole-boundary displacement caused by accumulated gap correction; the prior gap integrator saturated at2cm and degraded boundary/vertical control.',
    bound='For each observed target/mask, D=A_boundary pinv(K A) K_gap. Project the two integral states radially into mean((D h)^2)<=budget^2.',
    budgets_m=[0.,.0005,.001,.002],gain_per_s=80.,integral_cap_m=.02,near_equilibrium_gate_m=.02,
    maximum_budget_basis='2mm reserves80percent of the1cm boundary tolerance for baseline tracking and reconstruction error; this remains a surrogate bound.',
    selection='Lowest equal-case training loss among the two best training candidates, tie/final selection by original held-out-plant loss.',
    nonlinear_gate='Six full wider high-current/ramp pilots retained,atleastfour successes;two P4prefixesnoearlierloss than75. Then full all-case suites required.',
    source_archived_steps=old['source_control_steps'],new_simulator_steps=0)
(out/'plan.json').write_text(json.dumps(plan,indent=2))
KA=data['K']@data['A'];response=np.linalg.pinv(KA,rcond=1e-10)@data['K'][:,:,36:38];D=data['A'][:,:32]@response;Q=np.einsum('nri,nrj->nij',D,D)/32
assert np.linalg.eigvalsh(Q).min()>-1e-12
dt=.0005;rates=np.r_[np.full(10,300.),150.]
def simulate(budget):
    q=np.zeros((N,11));h=np.zeros((N,2));metrics=[];bound_hits=np.zeros(N);projection_hits=np.zeros(N)
    for t in range(400):
        error=data['error']-np.einsum('nij,nj->ni',data['A'],q)
        eligible=(np.mean(error[:,:32]**2,axis=1)<.02**2)&(np.max(abs(error[:,36:38]),axis=1)<.02)
        h=np.clip(h+dt*80*error[:,36:38]*eligible[:,None],-.02,.02)
        norm=np.sqrt(np.maximum(0,np.einsum('ni,nij,nj->n',h,Q,h)));scale=np.minimum(1,budget/np.maximum(norm,1e-30));h*=scale[:,None];projection_hits+=scale<1
        assert np.max(np.einsum('ni,nij,nj->n',h,Q,h))<=budget**2+1e-16
        control=np.clip(error,-.05,.05);control[:,36:38]=np.clip(control[:,36:38]+h,-.05,.05)
        proposal=q+rates*np.einsum('nij,nj->ni',data['K'],control)*dt;bound_hits+=np.any((proposal<data['lo'])|(proposal>data['hi']),axis=1);q=np.clip(proposal,data['lo'],data['hi'])
        if t>=200:
            actual=data['true_error']-np.einsum('nij,nj->ni',data['A'],q)
            metrics.append(np.column_stack([np.sqrt(np.mean(actual[:,:32]**2,axis=1)),abs(actual[:,36:38]),abs(actual[:,33])]))
    mean=np.mean(metrics,axis=0);ratio=mean/np.array([.01,.008,.008,.01]);score=np.mean(ratio**2,axis=1)+np.maximum(ratio.max(1)-1,0)**2+.1*bound_hits/400
    bycase={s:{c:dict(loss=float(np.mean(score[[r['split']==s and r['case']==c for r in rows]])),geometry_cm=(100*np.mean(mean[[r['split']==s and r['case']==c for r in rows]],axis=0)).tolist()) for c in cases} for s in ['train','validation']}
    return dict(boundary_budget_m=budget,score={s:float(np.mean([v['loss'] for v in x.values()])) for s,x in bycase.items()},bycase=bycase,projected_step_fraction=float(np.mean(projection_hits)/400),maximum_final_integral_cm=float(abs(h).max()*100))
search=[simulate(b) for b in plan['budgets_m']];ranked=sorted(search,key=lambda r:r['score']['train']);selected=min(ranked[:2],key=lambda r:r['score']['validation'])
report=dict(plan,search=search,selected=selected,rows=rows,samples=N,geometry_response_rank_min=int(np.linalg.matrix_rank(KA).min()),wall_s=time.monotonic()-start,
    eligible_for_package=selected['boundary_budget_m']>0,scope='Reduced inherited-Jacobian ideal-current-tracking fit. Excludes supply/passive/nonlinear dynamics; no physical score.')
(out/'report.json').write_text(json.dumps(report,indent=2));np.savez(out/'projection.npz',Q=Q,D=D)
print(json.dumps({k:v for k,v in report.items() if k not in ['rows','search']},indent=2))
