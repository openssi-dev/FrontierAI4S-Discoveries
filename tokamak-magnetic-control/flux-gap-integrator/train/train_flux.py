"""Shared normalized-flux reconstruction with exact vacuum-field augmentation.

Train/validation split is by complete plant seed. Hyperparameters are fixed before replay.
No case IDs or privileged quantities enter inference.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from flux_geometry import decode,interpolate


def load_rows(root,manifest=None):
    rows=[];sources=[]
    allowed=set(manifest) if manifest is not None else None
    for ep in sorted(Path(root).glob('mastu_*')):
        if not ep.is_dir():continue
        case,seed=ep.name.rsplit('_',1)
        for f in sorted(ep.glob('fields_*.npz')):
            if allowed is not None and str(f) not in allowed:continue
            d=np.load(f);o=np.load(f.with_name(f.name.replace('fields_','chunk_')))
            steps={int(s):i for i,s in enumerate(o['step'])}
            for k,step in enumerate(d['step']):
                i=steps[int(step)];z=float(o['zcur'][i]);ip=float(d['ip'][k])
                if not np.isfinite(z) or abs(z)>.25:continue
                factor=620000/ip
                clean=o['obs'][i,:513].copy();clean[:500]=o['clean'][i];clean[500:512]=d['true_I'][k]
                psi=d['psi'][k].astype(float);gauge=psi[32,32];psi=(psi-gauge)*factor
                rows.append(dict(obs=o['obs'][i],clean=clean*factor,psi=psi,z=z,ip=ip,
                                 psi_axis=(float(d['psi_axis'][k])-gauge)*factor if 'psi_axis' in d else None,
                                 psi_bndry=(float(d['psi_bndry'][k])-gauge)*factor if 'psi_bndry' in d else None,
                                 currents=d['currents'][k]*factor,seed=int(seed),case=case,
                                 episode=ep.name,step=int(step),rho=o['rho'][i],
                                 gaps=o['gaps'][i] if 'gaps' in o else None,
                                 target_gaps=d['target_gaps'][k] if 'target_gaps' in d else None,
                                 gap_z=float(d['gap_z'][k]) if 'gap_z' in d else None,
                                 x=np.r_[o['xlow'][i],o['xup'][i]],
                                 probe_scale=o['probe_scale'][i]*factor))
            sources.append(str(f))
    return rows,sources


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='/workspace/research/data-r001-wide-extended')
    p.add_argument('--out',required=True)
    p.add_argument('--rank',type=int,default=128)
    p.add_argument('--validation-seeds',nargs='+',type=int,default=[21016,21020,21024])
    p.add_argument('--vacuum-strengths',nargs='+',type=float,default=[0,.3,1,3])
    p.add_argument('--probe-variances',nargs='+',type=float,default=[.0002,.0005,.001])
    p.add_argument('--vacuum', default='/workspace/research/vacuum.npz')
    p.add_argument('--manifest',help='Previous report.json: reuse its exact source-file snapshot')
    a=p.parse_args();start=time.monotonic();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(a.manifest).read_text())['sources'] if a.manifest else None
    rows,sources=load_rows(a.data,manifest=manifest)
    source_steps=sum(len(np.load(Path(f).with_name(Path(f).name.replace('fields_','chunk_')))['step']) for f in sources)
    train=[r for r in rows if r['seed'] not in a.validation_seeds]
    val=[r for r in rows if r['seed'] in a.validation_seeds]
    print(json.dumps(dict(train=len(train),validation=len(val),sources=len(sources))),flush=True)
    sx=np.load('/workspace/baseline/shape_vc/package/estimator.npz')['sx']
    counts=Counter(r['case'] for r in train)
    weight=np.array([1/counts[r['case']] for r in train]);weight/=weight.sum()
    X=np.array([r['clean']/sx for r in train]);mx=weight@X;X-=mx
    psi=np.array([r['psi'].ravel() for r in train]);pm=weight@psi;psi-=pm
    vac=np.load(a.vacuum)
    coil=np.array([r['currents'] for r in train]);coil-=weight@coil
    passive=coil[:,12:]*np.sqrt(weight[:,None])
    _,s,V=np.linalg.svd(passive,full_matrices=False)
    modes=np.zeros((150,44));modes[:12,:12]=200*np.eye(12);modes[12:,12:]=(V[:32].T*s[:32])
    vx=np.zeros((513,44));vx[:500]=vac['probe']@modes;vx[500:512]=modes[:12];vx/=sx[:,None]
    fields=vac['psi'].reshape(150,-1);fields=fields-fields[:,32*65+32,None]
    vf=modes.T@fields
    R,Z=vac['R'],vac['Z'];spatial=np.where((R>.22)&(R<1.65)&(abs(Z)<1.65),1.,.1).ravel()
    import torch
    torch.set_num_threads(1);torch.manual_seed(31)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    t=torch.tensor(np.vstack((psi*np.sqrt(weight[:,None]),vf))*spatial,dtype=torch.float64,device=device)
    _,sv,V=torch.pca_lowrank(t,q=a.rank,center=False,niter=5)
    V=V.cpu().numpy();basis=V.T/spatial
    Y=np.column_stack(((psi*spatial)@V,np.array([r['z'] for r in train])))
    my=weight@Y;Y-=my
    G=X.T@(weight[:,None]*X);C=X.T@(weight[:,None]*Y)
    vy=np.column_stack(((vf*spatial)@V,np.zeros(44)))
    dG=vx@vx.T;dC=vx@vy
    reports=[];best=None
    # Cache a fixed validation subset to bound offline search time; whole-seed separation is unchanged.
    val=val[::max(1,len(val)//1500)]
    targets=np.array([r['obs'][513:577].reshape(32,2) for r in val])
    xpt=np.array([r['obs'][577:581].reshape(2,2) for r in val])
    clean_x=np.array([r['clean']/sx for r in val])
    obs_x=np.array([r['obs'][:513]*(620000/r['ip'])/sx for r in val])
    truefield=np.array([r['psi'] for r in val])
    case_idx={c:np.array([i for i,r in enumerate(val) if r['case']==c]) for c in sorted(counts)}
    for strength in a.vacuum_strengths:
      Gaug=G+strength*strength*dG;Caug=C+strength*strength*dC
      for variance in a.probe_variances:
        noise=np.full(513,variance);noise[500:512]=(80/sx[500:512])**2;noise[512]=1e-8
        cache={};pred=[]
        for r,x in zip(val,obs_x):
            keep=np.ones(513,bool);keep[:500]=r['obs'][:500]!=0
            key=keep.tobytes()
            if key not in cache:
                cache[key]=np.linalg.solve(Gaug[np.ix_(keep,keep)]+np.diag(noise[keep]+1e-8),Caug[keep])
            pred.append(my+(x[keep]-mx[keep])@cache[key])
        pred=np.array(pred);ph=(pm+pred[:,:-1]@basis).reshape(-1,65,65)
        errs=[];zerr=100*(pred[:,-1]-np.array([r['z'] for r in val]));decode_err=[];fail=0
        for i,r in enumerate(val):
            true=truefield[i];dr,dz=np.gradient(true,1.9/64,4.4/64)
            axis=np.array([[.95,r['z']]])
            xp_delta=interpolate(true,xpt[i])-interpolate(true,axis)[0]
            xi=np.argmin(abs(xp_delta));delta=ph[i]-true
            de=interpolate(delta,targets[i])-.995*interpolate(delta,xpt[i])[xi]-.005*interpolate(delta,axis)[0]
            grad=np.hypot(interpolate(dr,targets[i]),interpolate(dz,targets[i]))
            errs.append(float(np.mean((100*de[grad>.005]/grad[grad>.005])**2)))
            got=decode(ph[i],targets[i],xpt[i]);truth=decode(true,targets[i],xpt[i])
            if got is None or truth is None:
                fail+=1;decode_err.append(np.nan)
            else:decode_err.append(float(np.mean((100*(got[0]-truth[0]))**2)))
        bycase={c:dict(flux_normal_rms_cm=float(np.sqrt(np.mean(np.array(errs)[ids]))),
                        zcur_rms_cm=float(np.sqrt(np.mean(zerr[ids]**2))),
                        decoded_radial_rms_cm=float(np.sqrt(np.nanmean(np.array(decode_err)[ids]))))
                for c,ids in case_idx.items() if len(ids)}
        score=float(np.mean([v['flux_normal_rms_cm']**2+v['zcur_rms_cm']**2 for v in bycase.values()]))
        row=dict(vacuum_strength=strength,probe_variance=variance,score=score,bycase=bycase,decode_failures=fail)
        reports.append(row);print(json.dumps(row),flush=True)
        if best is None or score<best['score']:
            best=row
            np.savez(out/'flux-model.npz',sx=sx,mu_x=mx,G=Gaug,C=Caug,mu_y=my,
                     psi_mean=pm,basis=basis,var=noise,lam=1e-8)
    report=dict(train=len(train),validation=len(val),sources=sources,validation_seeds=a.validation_seeds,
                rank=a.rank,reports=reports,selected=best,wall_s=time.monotonic()-start,
                complete_episodes=sum((Path(a.data)/e/'summary.json').exists() for e in set(r['episode'] for r in rows)),
                source_control_steps=source_steps,
                augmentation='Exact vacuum superposition: independent 200 A active currents plus 32 passive covariance modes')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('FINISHED',json.dumps(dict(wall_s=report['wall_s'],selected=best)),flush=True)


if __name__=='__main__':main()
