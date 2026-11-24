"""Fit joint basal availability and covariance strength on source-only targets."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from covariance_fit import file_hash

def power(a,p):
    e,v=np.linalg.eigh(a)
    return (v*np.maximum(e,1e-10)**p)@v.T

def fit(package,training,out):
    start=time.time();torch.cuda.reset_peak_memory_stats()
    pkg=Path(package);training=Path(training);out=Path(out)
    torch.manual_seed(20261021);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    prior=json.loads((training/'pilot.json').read_text());meta=json.loads((pkg/'mixture.json').read_text())
    sources=meta['sources'];genes=prior['genes'];targets=prior['targets'];rank=prior['rank']
    out.mkdir(parents=True,exist_ok=True)
    validation=np.load(training/'training_validation_views.npz')['validation']
    basis_np=np.load(training/'basis.npy');basis=torch.tensor(basis_np,device='cuda');gram=(basis.double().T@basis.double())
    gi={g:i for i,g in enumerate(genes)};tr=np.array([i for i,t in enumerate(targets) if t in gi],int)
    tc=np.array([gi[targets[i]] for i in tr],int);deltas=[];means=[];hashes={}
    for s in sources:
        digest=file_hash(pkg/s['delta_file']);assert digest==prior['source_delta_sha256'][s['context']]
        hashes[s['context']]=digest;gg={g:i for i,g in enumerate(s['genes'])};tg={t:i for i,t in enumerate(s['targets'])}
        d=np.asarray(np.load(pkg/s['delta_file'],mmap_mode='r')[np.ix_([tg[t] for t in targets],[gg[g] for g in genes])],np.float32)
        d[tr,tc]=0.;deltas.append(torch.tensor(d,device='cuda'))
        means.append(np.load(pkg/s['mean_file'])[[gg[g] for g in genes]])
    cov=np.load(training/'covariances.npz');approx=np.load(training/'approximate_covariances.npz')
    roots=[];inverses=[]
    for s in sources:
        q=cov[s['context']];p=approx[s['context']]
        roots.append(power(q+.1*np.trace(q)/rank*np.eye(rank),.5))
        inverses.append(power(p+.1*np.trace(p)/rank*np.eye(rank),-.5))
    operators={};ratios={}
    for q in range(len(sources)):
        for s in range(len(sources)):
            if q==s:continue
            operators[q,s]=torch.tensor(inverses[s]@roots[q]-np.eye(rank),device='cuda',dtype=torch.float32)
            ratios[q,s]=torch.tensor(np.clip(np.log((means[q]+.05)/(means[s]+.05)),-np.log(4),np.log(4)),device='cuda',dtype=torch.float32)
    cache={};checks=[]
    def views(beta):
        key=float(beta)
        if key in cache:return cache[key]
        result=[]
        for q in range(len(sources)):
            ids=[s for s in range(len(sources)) if s!=q]
            base=torch.zeros_like(deltas[q]);coeff=torch.zeros((len(targets),rank),device='cuda')
            for s in ids:
                scaled=deltas[s]*torch.exp(beta*ratios[q,s])
                base.add_(scaled,alpha=1/len(ids));coeff.add_((scaled@basis)@operators[q,s],alpha=1/len(ids))
            error=base-deltas[q];ecoord=error@basis;c=coeff.double()
            b=error.double().square().sum(1);linear=(ecoord.double()*c).sum(1)
            square=((c@gram)*c).sum(1)
            removed=(c[tr]*basis[tc].double()).sum(1);square[tr]-=removed.square()
            value=torch.stack([b,linear,square],1).cpu().numpy();result.append(value)
            if beta==0.:
                # Check the direct-coordinate exclusion and analytic expansion
                # against an explicit gene-space adjustment on 16 rows.
                n=min(16,len(targets));shift=coeff[:n].double()@basis.double().T
                keep=tr<n;shift[tr[keep],tc[keep]]=0.
                explicit=(error[:n].double()+.3*shift).square().sum(1)
                analytic=b[:n]+.6*linear[:n]+.09*square[:n]
                checks.append(float(((explicit-analytic).abs()/explicit.clamp_min(1e-12)).max()))
        value=np.stack(result);cache[key]=value;return value
    initial=views(0.);norm=initial[:,~validation,0].sum(1).clip(1e-12)
    def alpha_for(v):
        l=np.mean(v[:,~validation,1].sum(1)/norm);s=np.mean(v[:,~validation,2].sum(1)/norm)
        return float(np.clip(-l/(s+.01),0,.5))
    def objective(beta,mode):
        v=views(beta);alpha=alpha_for(v) if mode=='joint' else 0.
        return float(np.mean((v[:,~validation,0]+2*alpha*v[:,~validation,1]+alpha**2*v[:,~validation,2]).sum(1)/norm)+.01*(beta**2+alpha**2))
    methods={};optimizers={}
    for name in ['availability','joint','covariance']:
        if name=='covariance':beta=0.
        else:
            opt=minimize_scalar(lambda b:objective(b,name),bounds=(0,1),method='bounded',options={'xatol':1e-5})
            beta=float(opt.x);optimizers[name]={k:(v.item() if hasattr(v,'item') else v) for k,v in dict(opt).items()}
        v=views(beta);alpha=0. if name=='availability' else alpha_for(v)
        scores={}
        for split,mask in [('training',~validation),('validation',validation)]:
            e=(v[:,mask,0]+2*alpha*v[:,mask,1]+alpha**2*v[:,mask,2]).sum(1)
            scores[split+'_relative_mse']=float(np.mean(e/initial[:,mask,0].sum(1).clip(1e-12)))
            scores[split+'_by_source_query']=(e/initial[:,mask,0].sum(1).clip(1e-12)).tolist()
        methods[name]={'beta':beta,'alpha':alpha,**scores}
    # Archive every exact sufficient-statistic evaluation, including optimizer
    # probes. Inputs, fixed source basis and covariance factors remain in C26.
    betas=list(cache);np.savez_compressed(out/'sufficient_statistics.npz',beta=np.array(betas),views=np.stack([cache[b] for b in betas]),validation=validation)
    accepted=methods['joint']['validation_relative_mse']<min(methods[x]['validation_relative_mse'] for x in ['availability','covariance'])-.001
    result={'source_contexts':[s['context'] for s in sources],'source_delta_sha256':hashes,
        'basis_sha256':file_hash(training/'basis.npy'),'source_training_root':str(training),
        'methods':methods,'optimizers':optimizers,'accepted':accepted,
        'acceptance_rule':'Joint validation MSE must beat each separately fitted single mechanism by 0.001.',
        'n_targets':len(targets),'n_validation_targets':int(validation.sum()),'n_genes':len(genes),
        'analytic_error_max_relative':max(checks),'seconds':time.time()-start,
        'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'limitations':'Source-only target validation, equal source weights, direct coordinates excluded. No outer-context labels or test inputs. Source covariance and learned basis are fixed source-trained artifacts; no covariance or feature hyperparameter search.'}
    assert max(checks)<1e-5
    (out/'pilot.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    del deltas,basis;torch.cuda.empty_cache()
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fit(a.package,a.training,a.out)

if __name__=='__main__':main()
{
  "source_contexts": [
    "k562",
    "hct116",
    "hek293t"
  ],
  "source_delta_sha256": {
    "k562": "c3b323dee3ddfabde04d38ccc27d65d103dc3e4e15ddd4fff1284f692986f387",
    "hct116": "106be14593ed626b49417169ecb4c1b65b270dabdfeafcbbbdf43c99f25a44bf",
    "hek293t": "569318a3168345477b972293d086b9318dbcdb6c79a4df1dbd1f7c57ed7a296e"
  },
  "basis_sha256": "15643db3a5b6f01b0776811aca286a761e5c547841c9649c2ddbbccc8b8ece6d",
  "source_training_root": "/run-state/workspace/research/runs/C54-batch-joint-dependency-weight/jurkat/covariance_training",
  "methods": {
    "availability": {
      "beta": 0.22864063494091538,
      "alpha": 0.0,
      "training_relative_mse": 0.9900030205840195,
      "training_by_source_query": [
        0.9700936746401387,
        0.9881246232263099,
        1.0117907638856096
      ],
      "validation_relative_mse": 0.9900426604973788,
      "validation_by_source_query": [
        0.969839670312679,
        0.9883109575315995,
        1.0119773536478578
      ]
    },
    "joint": {
      "beta": 0.14002416448418178,
      "alpha": 0.49212278249244273,
      "training_relative_mse": 0.9724007180784767,
      "training_by_source_query": [
        0.9393632753353492,
        0.988395546622263,
        0.9894433322778179
      ],
      "validation_relative_mse": 0.9744225965788008,
      "validation_by_source_query": [
        0.9417586839966468,
        0.9912425970068415,
        0.9902665087329146
      ]
    },
    "covariance": {
      "beta": 0.0,
      "alpha": 0.5,
      "training_relative_mse": 0.9761169667626358,
      "training_by_source_query": [
        0.9550556399904206,
        0.9928311676764858,
        0.9804640926210006
      ],
      "validation_relative_mse": 0.9783066357176545,
      "validation_by_source_query": [
        0.957971709857618,
        0.9958512781183132,
        0.9810969191770326
      ]
    }
  },
  "optimizers": {
    "availability": {
      "fun": 0.9905257859834813,
      "status": 0,
      "success": true,
      "message": "Solution found.",
      "x": 0.22864063494091538,
      "nfev": 11,
      "nit": 11
    },
    "joint": {
      "fun": 0.9750186340753527,
      "status": 0,
      "success": true,
      "message": "Solution found.",
      "x": 0.14002416448418178,
      "nfev": 13,
      "nit": 13
    }
  },
  "accepted": true,
  "acceptance_rule": "Joint validation MSE must beat each separately fitted single mechanism by 0.001.",
  "n_targets": 9179,
  "n_validation_targets": 1841,
  "n_genes": 8190,
  "analytic_error_max_relative": 3.0535135827379594e-08,
  "seconds": 9.21443510055542,
  "gpu_peak_allocated_gib": 2.8453497886657715,
  "limitations": "Source-only target validation, equal source weights, direct coordinates excluded. No outer-context labels or test inputs. Source covariance and learned basis are fixed source-trained artifacts; no covariance or feature hyperparameter search."
}
