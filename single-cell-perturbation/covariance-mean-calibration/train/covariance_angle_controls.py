"""Source moments for covariance-direction increments and matched target shuffles."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import json
from pathlib import Path
import numpy as np,torch
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'src'))
from joint_context_fit import power
from record import file_hash

def prepare_moments(package,training,beta,old_alpha):
    pkg=Path(package);training=Path(training);prior=json.loads((training/'pilot.json').read_text());sources=json.loads((pkg/'mixture.json').read_text())['sources'];genes=prior['genes'];targets=prior['targets'];gi={g:i for i,g in enumerate(genes)};valid=np.load(training/'training_validation_views.npz')['validation'].astype(bool)
    rr=np.array([i for i,t in enumerate(targets) if t in gi]);cc=np.array([gi[targets[i]] for i in rr]);rank=prior['rank'];basis=torch.tensor(np.load(training/'basis.npy'),device='cuda');deltas=[];means=[];roots=[];inverses=[]
    cov=np.load(training/'covariances.npz');approx=np.load(training/'approximate_covariances.npz')
    for s in sources:
        assert file_hash(pkg/s['delta_file'])==prior['source_delta_sha256'][s['context']]
        tg={t:i for i,t in enumerate(s['targets'])};gg={g:i for i,g in enumerate(s['genes'])};d=np.array(np.load(pkg/s['delta_file'],mmap_mode='r')[np.ix_([tg[t] for t in targets],[gg[g] for g in genes])],np.float32);d[rr,cc]=0.;deltas.append(torch.tensor(d,device='cuda'));means.append(np.load(pkg/s['mean_file'])[[gg[g] for g in genes]])
        a=cov[s['context']];b=approx[s['context']];roots.append(power(a+.1*np.trace(a)/rank*np.eye(rank),.5));inverses.append(power(b+.1*np.trace(b)/rank*np.eye(rank),-.5))
    names=['full','shuffle_20261021','shuffle_20261022','shuffle_20261023'];moments={k:[] for k in names};permutations={};checks=[]
    for q in range(len(sources)):
        ids=[s for s in range(len(sources)) if s!=q];base=torch.zeros_like(deltas[q]);coefficient=torch.zeros((len(targets),rank),device='cuda')
        for s in ids:
            ratio=torch.tensor(np.clip(np.log((means[q]+.05)/(means[s]+.05)),-np.log(4),np.log(4)),device='cuda',dtype=torch.float32);op=torch.tensor(inverses[s]@roots[q]-np.eye(rank),device='cuda',dtype=torch.float32)
            scaled=deltas[s]*torch.exp(beta*ratio);base.add_(scaled,alpha=1/len(ids));coefficient.add_((scaled@basis)@op,alpha=1/len(ids))
        shift=coefficient.double()@basis.double().T;shift[rr,cc]=0.;old=base.double()+old_alpha*shift;truth=deltas[q].double();norm=torch.sum(old*old,1).cpu().numpy();expression=np.array([means[q][gi[t]] if t in gi else 0. for t in targets]);available=np.array([t in gi for t in targets])
        for name in names:
            if name=='full':adjustment=shift
            else:
                rng=np.random.default_rng(int(name.split('_')[1]));perm=np.arange(len(targets))
                for split in [~valid,valid]:
                    for present in [False,True]:
                        members=np.flatnonzero(split&(available==present))
                        for ebin in np.array_split(members[np.argsort(expression[members],kind='stable')],5):
                            for nbin in np.array_split(ebin[np.argsort(norm[ebin],kind='stable')],5):perm[nbin]=rng.permutation(nbin)
                adjustment=shift[torch.tensor(perm,device='cuda')].clone();adjustment[rr,cc]=0.;permutations[f'{q}_{name}']=perm
            v=torch.stack([torch.sum(old*old,1),torch.sum(old*adjustment,1),torch.sum(adjustment*adjustment,1),torch.sum(old*truth,1),torch.sum(adjustment*truth,1),torch.sum(truth*truth,1)],1).cpu().numpy();moments[name].append(v)
            direct=torch.sum((old+.2*adjustment-truth)**2,1).cpu().numpy();analytic=v[:,0]+.4*v[:,1]+.04*v[:,2]-2*v[:,3]-.4*v[:,4]+v[:,5];err=float(np.max(abs(direct-analytic)/np.maximum(direct,1e-12)));assert err<1e-8;checks.append(err)
    return {k:np.stack(v) for k,v in moments.items()},valid,targets,permutations,prior,max(checks)
