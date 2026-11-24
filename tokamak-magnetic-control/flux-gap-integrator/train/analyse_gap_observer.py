"""Fit shared target gap descriptors and audit inferred gap radii on whole held-out plants.

No case/time identifier enters the fitted target map. The same nearest-grid-height
separatrix convention as FreeGS4E is used. All simulator fields are offline labels.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from train_flux import load_rows

ROOT=Path('/workspace/research')
RGRID=np.linspace(.1,2.,65);ZGRID=np.linspace(-2.2,2.2,65)

def line_gaps(line,level,axis_r=.95):
    ia=int(np.argmin(abs(RGRID-axis_r)))
    inside=np.flatnonzero(line[:ia]<=level)
    outside=np.flatnonzero(line[ia:]<=level)+ia
    if not len(inside):rin=RGRID[0]
    else:
        i=int(inside[-1]);den=line[i+1]-line[i]
        rin=RGRID[i]+(level-line[i])*(RGRID[i+1]-RGRID[i])/den if abs(den)>1e-15 else np.nan
    if not len(outside):rout=RGRID[-1]
    else:
        i=int(outside[0]);den=line[i]-line[i-1]
        rout=RGRID[i-1]+(level-line[i-1])*(RGRID[i]-RGRID[i-1])/den if i and abs(den)>1e-15 else np.nan
    return np.array([rin,rout])

def main():
    start=time.monotonic();out=ROOT/'gap-observer-analysis';out.mkdir(exist_ok=True)
    rows,sources=load_rows(ROOT/'data-r001-wide-extended');val=np.array([r['seed'] in [21016,21020,21024] for r in rows])
    target=np.array([r['obs'][513:577] for r in rows]);labels=np.array([np.r_[r['target_gaps'],r['gap_z']] for r in rows])
    mu=target[~val].mean(0);X=np.column_stack((np.ones(len(rows)),target-mu))
    # Exact known-task target interpolation is tested across independent whole plants.
    W,_,rank,sv=np.linalg.lstsq(X[~val],labels[~val],rcond=1e-9)
    inferred=X@W
    np.savez(out/'gap-targets.npz',mean=mu,weights=W)
    base=dict(np.load(ROOT/'candidates/r047-governor-decouple/flux-model.npz'))
    sys.path.insert(0,str(ROOT/'candidates/r059-ray-roots'))
    from native_compact_flux import NativeCompactGeometry
    grouped={}
    for i,r in enumerate(rows):grouped.setdefault(r['episode'],[]).append(i)
    estimated=np.full((len(rows),2),np.nan);truth_grid=estimated.copy();critical_failure=0
    coeffs=np.empty((len(rows),129))
    for episode,ids in grouped.items():
        rr=[rows[i] for i in ids];keep=np.ones(513,bool);keep[:500]=rr[0]['obs'][:500]!=0
        A=base['G'][np.ix_(keep,keep)]+np.diag(base['var'][keep]+float(base['lam']))
        weights=np.linalg.solve(A,base['C'][keep])
        features=np.array([r['obs'][:513]*(620000/r['ip'])/base['sx']-base['mu_x'] for r in rr])
        coeff=base['mu_y']+features[:,keep]@weights;coeffs[ids]=coeff
        geom=NativeCompactGeometry(base['basis'].astype(np.float32),base['psi_mean'].astype(np.float32))
        # Full field projection here is an offline audit, not the proposed runtime.
        fields=(base['psi_mean']+coeff[:,:-1]@base['basis']).reshape(-1,65,65)
        for j,i in enumerate(ids):
            r=rows[i];iz=int(np.argmin(abs(ZGRID-r['gap_z'])))
            truth_grid[i]=line_gaps(r['psi'][:,iz],r['psi_bndry'])
            points=r['obs'][513:577].reshape(32,2);xp=r['obs'][577:581].reshape(2,2)
            decoded=geom(coeff[j,:-1],points,xp)
            if decoded is None or geom.last_level is None:critical_failure+=1;continue
            boundary=(geom.last_level-.005*decoded[2][2])/.995
            izhat=int(np.argmin(abs(ZGRID-inferred[i,2])))
            estimated[i]=line_gaps(fields[j,:,izhat],boundary,float(decoded[2][0]))
    truth=np.array([r['gaps'] for r in rows]);cases=sorted(set(r['case'] for r in rows));ci=np.array([cases.index(r['case']) for r in rows])
    summaries=[]
    for c,case in enumerate(cases):
        ids=val&(ci==c);error=np.nan_to_num(estimated[ids]-truth[ids],nan=.5)
        summaries.append(dict(case=case,heldout_frames=int(ids.sum()),rms_cm=(100*np.sqrt(np.mean(error**2,axis=0))).tolist(),bias_cm=(100*np.mean(error,axis=0)).tolist(),
            target_descriptor_max_error=float(np.max(abs(inferred[ids]-labels[ids]))),true_grid_max_error_m=float(np.nanmax(abs(truth_grid[ids]-truth[ids])))))
    source_steps=sum(len(np.load(Path(f).with_name(Path(f).name.replace('fields_','chunk_')))['step']) for f in sources)
    np.savez(out/'data.npz',coeff=coeffs,estimated=estimated,truth=truth,target=labels,target_points=target,validation=val,case_index=ci,
             step=[r['step'] for r in rows],episode=[r['episode'] for r in rows])
    report=dict(rows=len(rows),source_control_steps=source_steps,sources=sources,validation_seeds=[21016,21020,21024],target_map_rank=int(rank),
        target_map_train_max_error=float(np.max(abs(inferred[~val]-labels[~val]))),target_map_validation_max_error=float(np.max(abs(inferred[val]-labels[val]))),
        critical_failure=critical_failure,bycase=summaries,wall_s=time.monotonic()-start,
        scope='Offline whole-plant validation at saved 2.5ms field frames; no controlled simulator steps, no benchmark score')
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='sources'}),flush=True)

if __name__=='__main__':main()
