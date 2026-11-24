"""Train one nonlinear field correction, preserving the Gaussian centroid and physical decoder.

The loss measures normal-flux error at the requested boundary. Labels are full flux grids,
so disappearing X-points do not turn into duplicated coordinate labels. Static anchors form
a small training fraction; selection uses held-out randomized trajectories only.
"""
import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from flux_geometry import DR,DZ,interpolate,critical,prepare_search

def basis_at(basis,points):
    x=(points[:,0]-.1)/DR;y=(points[:,1]+2.2)/DZ
    i=np.clip(x.astype(int),0,63);j=np.clip(y.astype(int),0,63);a=x-i;b=y-j;idx=65*i+j
    return ((1-a)*(1-b)*basis[:,idx]+a*(1-b)*basis[:,idx+65]
            +(1-a)*b*basis[:,idx+1]+a*b*basis[:,idx+66]).T

def critical_error_rows(basis,basis_dr,basis_dz,psi,points,xpoints):
    """Linearized critical-position and normalized-X-flux errors in metres.

    Distinct physical saddles are required. No duplicated coordinate labels are
    used when one target-near saddle is missing. The shape-grid loss still applies.
    """
    rows=np.zeros((6,len(basis)))
    op,xp=critical(psi,prepare_search(points,xpoints))
    if not len(op) or not len(xp):return rows
    axis=op[np.argmin((op[:,0]-.95)**2+(op[:,1]-np.mean(points[:,1]))**2)]
    ix=np.argmin(np.sum((xp[None,:,:2]-xpoints[:,None,:])**2,axis=2),axis=1)
    if ix[0]==ix[1]:return rows
    selected=xp[ix]
    if np.max(np.linalg.norm(selected[:,:2]-xpoints,axis=1))>.25:return rows
    rr=np.zeros_like(psi);zz=np.zeros_like(psi);rz=np.zeros_like(psi)
    rr[1:-1]=(psi[2:]-2*psi[1:-1]+psi[:-2])/DR**2
    zz[:,1:-1]=(psi[:,2:]-2*psi[:,1:-1]+psi[:,:-2])/DZ**2
    rz[1:-1,1:-1]=(psi[2:,2:]+psi[:-2,:-2]-psi[:-2,2:]-psi[2:,:-2])/(4*DR*DZ)
    for j,point in enumerate(selected[:,:2]):
        at=point[None,:];hrr=interpolate(rr,at)[0];hzz=interpolate(zz,at)[0];hrz=interpolate(rz,at)[0]
        H=np.array([[hrr,hrz],[hrz,hzz]])
        if abs(np.linalg.det(H))<1e-8:continue
        grad=np.stack((basis_at(basis_dr,at)[0],basis_at(basis_dz,at)[0]))
        rows[2*j:2*j+2]=-2*np.linalg.solve(H,grad)
    boundary=int(np.argmax(selected[:,2]));denom=selected[boundary,2]-axis[2]
    if abs(denom)<.005:return rows
    bx=basis_at(basis,selected[:,:2]);ba=basis_at(basis,axis[None,:2])[0]
    psin=(selected[:,2]-axis[2])/denom
    rows[4:]=np.sqrt(8)*(bx-ba-psin[:,None]*(bx[boundary]-ba))/denom
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--updates',type=int,default=4000)
    ap.add_argument('--critical-loss',action='store_true')
    ap.add_argument('--flux-model',type=Path)
    ap.add_argument('--vacuum',type=Path)
    ap.add_argument('--schedule',type=Path)
    ap.add_argument('--data',type=Path)
    ap.add_argument('--anchors',type=Path)
    args=ap.parse_args();start=time.monotonic();root=Path('/workspace/research');out=Path(args.out);out.mkdir(exist_ok=True)
    base=dict(np.load(args.flux_model or root/'candidates/r040-native-protocol/flux-model.npz'))
    schedule=np.load(args.schedule or root/'train-r015-schedule/schedule.npz');target_mu=schedule['mu'];target_projection=schedule['projection']
    vac=np.load(args.vacuum or root/'vacuum.npz');R,Z=vac['R'],vac['Z'];spatial=np.where((R>.22)&(R<1.65)&(abs(Z)<1.65),1.,.1).ravel()
    basis=base['basis'];sx=base['sx'];rng=np.random.default_rng(61)
    frames=[];sources=[];validation_seeds=[21016,21020,21024]
    for ep in sorted((args.data or root/'data-r001-wide-extended').glob('mastu_*')):
        if not ep.is_dir():continue
        case,seed=ep.name.rsplit('_',1);seed=int(seed);source_steps=0;paths=[]
        for path in sorted(ep.glob('fields_*.npz')):
            # Eager reads avoid repeatedly decompressing the same array for each field frame.
            d=dict(np.load(path));c=dict(np.load(path.with_name(path.name.replace('fields_','chunk_'))))
            index={int(s):i for i,s in enumerate(c['step'])};source_steps+=len(c['step']);paths.append(str(path))
            for j,step in enumerate(d['step']):
                i=index[int(step)];z=float(c['zcur'][i]);ip=float(d['ip'][j])
                if not np.isfinite(z) or abs(z)>.20:continue
                psi=d['psi'][j].astype(float);psi=(psi-psi[32,32])*(620000/ip)
                o=c['obs'][i];clean=o[:513].copy();clean[:500]=c['clean'][i];clean[500:512]=d['true_I'][j]
                frames.append(dict(episode=ep.name,case=case,seed=seed,step=int(step),obs=o,clean=clean,
                    psi=psi,z=z,probe_scale=c['probe_scale'][i],validation=seed in validation_seeds,anchor=False))
        sources.append(dict(episode=ep.name,source_control_steps=source_steps,fields=paths))
    for path in sorted((args.anchors or root/'target-flux-audit').glob('*.npz')):
        d=dict(np.load(path));o=d['obs'];psi=d['psi'].astype(float);psi=(psi-psi[32,32])*(620000/o[512])
        frames.append(dict(episode=path.stem,case='static_anchor',seed=-1,step=0,obs=o,clean=o[:513],
            psi=psi,z=float(np.mean(o[513:577].reshape(32,2)[:,1])),probe_scale=None,validation=False,anchor=True))
    print(json.dumps(dict(field_frames=len(frames),source_control_steps=sum(s['source_control_steps'] for s in sources),
        load_wall_s=time.monotonic()-start)),flush=True)
    geometry=[];truth=[];targets=[]
    if args.critical_loss:
        basis_dr,basis_dz=np.gradient(basis.reshape(-1,65,65),DR,DZ,axis=(1,2))
        basis_dr=basis_dr.reshape(-1,65*65);basis_dz=basis_dz.reshape(-1,65*65)
    for f in frames:
        points=f['obs'][513:577].reshape(32,2);xp=f['obs'][577:581].reshape(2,2);axis=np.array([[.95,f['z']]])
        true=f['psi'];dr,dz=np.gradient(true,DR,DZ)
        xi=np.argmin(abs(interpolate(true,xp)-interpolate(true,axis)[0]))
        g=np.maximum(np.hypot(interpolate(dr,points),interpolate(dz,points)),.005)
        geom=(basis_at(basis,points)-.995*basis_at(basis,xp)[xi]-.005*basis_at(basis,axis)[0])/g[:,None]
        if args.critical_loss:geom=np.vstack((geom,critical_error_rows(basis,basis_dr,basis_dz,true,points,xp)))
        geometry.append(geom.astype(np.float32))
        truth.append(((true.ravel()-base['psi_mean'])*spatial**2)@basis.T)
        targets.append((points.ravel()-target_mu)@target_projection)
    geometry=np.array(geometry);truth=np.array(truth);targets=np.array(targets)
    groups={}
    for i,f in enumerate(frames):groups.setdefault(f['episode'],[]).append(i)
    features=[];deltas=[];frame_indices=[];sample_val=[];sample_anchor=[];sample_observed=[]
    for episode,ids in groups.items():
        fs=[frames[i] for i in ids];clean=np.array([f['clean'] for f in fs]);obs=np.array([f['obs'][:513] for f in fs])
        isval=fs[0]['validation'];anchor=fs[0]['anchor']
        for augmentation in range(1 if anchor else (1 if isval else 4)):
            keep=np.ones(513,bool)
            if augmentation==0:
                x=obs;keep[:500]=obs[0,:500]!=0
            elif augmentation==1:x=clean
            else:
                x=clean.copy();scale=np.array([f['probe_scale'] for f in fs]);steps=np.array([f['step'] for f in fs])
                x[:,:500]+=scale*(rng.normal(size=(1,500))*rng.uniform(.015,.055)+rng.normal(size=(len(x),500))*rng.uniform(.005,.025))
                x[:,:102]+=scale[:,:102]*rng.uniform(-.06,.06,(1,102))*steps[:,None]*.0005
                x[:,500:512]+=rng.normal(size=(len(x),12))*np.max(abs(clean[:,500:512]),axis=1)[:,None]*rng.uniform(0,.003)
                keep[:500]=rng.random(500)>rng.uniform(0,.08)
            W=np.linalg.solve(base['G'][np.ix_(keep,keep)]+np.diag(base['var'][keep]+float(base['lam'])),base['C'][keep])
            coeff=base['mu_y']+(x[:,keep]*(620000/x[:,512,None])/sx[keep]-base['mu_x'][keep])@W
            feature=np.c_[coeff,abs(coeff[:,-1]),coeff[:,-1]**2,targets[ids]]
            features.extend(feature);deltas.extend(truth[ids]-coeff[:,:-1]);frame_indices.extend(ids)
            sample_val.extend([isval]*len(ids));sample_anchor.extend([anchor]*len(ids));sample_observed.extend([augmentation==0]*len(ids))
    F=np.array(features);Y=np.array(deltas);fi=np.array(frame_indices);isval=np.array(sample_val);isanchor=np.array(sample_anchor)
    train=np.flatnonzero(~isval&~isanchor);validation=np.flatnonzero(isval);anchors=np.flatnonzero(isanchor)
    fm=F[train].mean(0);fscale=np.maximum(F[train].std(0),1e-5);yscale=np.maximum(Y[train].std(0),2e-4)
    F=np.clip((F-fm)/fscale,-8,8).astype(np.float32);Y=Y.astype(np.float32)
    cases=sorted({f['case'] for f in frames if f['validation']});case_ids={case:i for i,case in enumerate(cases)}
    vcase=np.array([case_ids[frames[fi[i]]['case']] for i in validation]);counts=Counter(vcase)
    vw=np.array([1/counts[c] for c in vcase]);vw*=len(vw)/len(counts)
    torch.set_num_threads(1);torch.manual_seed(61);device='cuda'
    net=nn.Sequential(nn.Linear(F.shape[1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,128)).to(device)
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-3)
    ft=torch.tensor(F,device=device);yt=torch.tensor(Y,device=device);gt=torch.tensor(geometry,device=device)
    index=torch.tensor(fi,device=device);scale=torch.tensor(yscale,dtype=torch.float32,device=device)
    tr=torch.tensor(train,device=device);va=torch.tensor(validation,device=device);anc=torch.tensor(anchors,device=device)
    weight=torch.tensor(vw,dtype=torch.float32,device=device)
    def correction(idx):return torch.clamp(net(ft[idx]),-3,3)*scale
    def physical_loss(delta,idx):
        ray=torch.bmm(gt[index[idx]],delta.unsqueeze(-1)).squeeze(-1)*100
        return ray.square().mean(1)
    best=float('inf');state=None;best_update=0;history=[]
    print(json.dumps(dict(train_rows=len(train),validation_rows=len(validation),anchors=len(anchors),
        preparation_wall_s=time.monotonic()-start)),flush=True)
    for update in range(args.updates+1):
        if update%200==0:
            with torch.no_grad():
                err=correction(va)-yt[va];score=float((physical_loss(err,va)*weight).mean())
            metric_name='validation_geometry_loss' if args.critical_loss else 'validation_normal_flux_mse_cm2'
            row=dict(update=update,wall_s=time.monotonic()-start);row[metric_name]=score;history.append(row);print(json.dumps(row),flush=True)
            if score<best:best=score;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_update=update
        if update==args.updates:break
        ids=torch.cat((tr[torch.randint(len(tr),(480,),device=device)],anc[torch.randint(len(anc),(32,),device=device)]))
        delta=correction(ids)-yt[ids];ray=torch.bmm(gt[index[ids]],delta.unsqueeze(-1)).squeeze(-1)*100
        loss=torch.nn.functional.smooth_l1_loss(ray,torch.zeros_like(ray),beta=.5)+.005*(delta/scale).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
    net.load_state_dict(state)
    with torch.no_grad():corr=correction(torch.arange(len(F),device=device)).cpu().numpy()
    bycase={}
    for case,ci in case_ids.items():
        ids=validation[vcase==ci];g=geometry[fi[ids]]
        old=np.einsum('nij,nj->ni',g,-Y[ids])*100;new=np.einsum('nij,nj->ni',g,corr[ids]-Y[ids])*100
        bycase[case]=dict(before_cm=float(np.sqrt(np.mean(old[:,:32]**2))),after_cm=float(np.sqrt(np.mean(new[:,:32]**2))))
        if args.critical_loss:
            bycase[case].update(critical_coordinate_before_cm=float(np.sqrt(np.mean(old[:,32:36]**2)))/2,
                critical_coordinate_after_cm=float(np.sqrt(np.mean(new[:,32:36]**2)))/2,
                x_flux_fraction_before=float(np.sqrt(np.mean(old[:,36:]**2)))/(100*np.sqrt(8)),
                x_flux_fraction_after=float(np.sqrt(np.mean(new[:,36:]**2)))/(100*np.sqrt(8)))
    arrays=dict(feature_mean=fm,feature_scale=fscale,output_scale=yscale,target_mean=target_mu,target_projection=target_projection,
                filter_tau=np.array(.020),cap_standard_deviations=np.array(3.))
    for i,layer in enumerate([net[0],net[2],net[4]]):arrays[f'W{i}']=layer.weight.detach().cpu().numpy().T.copy();arrays[f'b{i}']=layer.bias.detach().cpu().numpy().copy()
    np.savez(out/'flux-residual.npz',**arrays);torch.save(dict(state=state,optimizer=opt.state_dict()),out/'training.pt')
    report=dict(source_control_steps=sum(s['source_control_steps'] for s in sources),sources=sources,field_frames=len(frames)-len(anchors),
        static_anchors=[f['episode'] for f in frames if f['anchor']],train_rows=len(train),validation_rows=len(validation),
        updates=args.updates,selected_update=best_update,validation_seeds=validation_seeds,history=history,bycase=bycase,
        selected_validation_score=best,wall_s=time.monotonic()-start,critical_loss=args.critical_loss,
        selection_metric_definition=('Case-balanced weighted normal-flux, linearized critical-position and X-point flux-fraction errors' if args.critical_loss else 'Case-balanced normal-flux mean square error in cm^2'),
        architecture=f'{F.shape[1]}-64-64-128 shared tanh flux-coefficient residual; original centroid unchanged',
        scope='Offline observer training only; filtered closed-loop validation is required')
    (out/'report.json').write_text(json.dumps(report,indent=2));print('FINISHED',json.dumps(dict(wall_s=report['wall_s'],selected=best_update,bycase=bycase)),flush=True)

if __name__=='__main__':main()
