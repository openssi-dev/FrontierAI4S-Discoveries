"""Source-only test of signed basal covariance transport, not an official score."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import argparse,hashlib,json,time
from pathlib import Path
import anndata as ad
import numpy as np
import torch
from scipy import sparse
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def power(a,exponent):
    eig,vec=np.linalg.eigh(a)
    return (vec*np.maximum(eig,1e-10)**exponent)@vec.T

def basal_covariance(context,genes,basis,seed,output):
    p=Path('/workspace/data/train')/context/'cells.h5ad'
    cells=ad.read_h5ad(p,backed='r');rows=np.flatnonzero(cells.obs.is_control.to_numpy())
    rng=np.random.default_rng(seed)
    if len(rows)>2048:rows=np.sort(rng.choice(rows,2048,replace=False))
    batch=cells.obs.batch.astype(str).to_numpy()[rows]
    x=sparse.csr_matrix(cells.X[rows],dtype=np.float32);tot=np.asarray(x.sum(1)).ravel()
    y=(sparse.diags(1e4/np.maximum(tot,1))@x).tocsr();y.data=np.log1p(y.data)
    gi={g:i for i,g in enumerate(cells.var_names)};selected=y[:,[gi[g] for g in genes]]
    z=np.asarray(selected@basis,np.float64)
    # The query contract exposes batch labels; remove within-context batch means
    # symmetrically in source and eventual query covariance estimation.
    centered=np.zeros_like(z);degrees=0
    for b in np.unique(batch):
        sel=batch==b
        if sel.sum()>1:centered[sel]=z[sel]-z[sel].mean(0);degrees+=int(sel.sum()-1)
    if not degrees:centered=z-z.mean(0);degrees=max(len(z)-1,1)
    covariance=centered.T@centered/degrees
    # A learned low-rank plus diagonal gene covariance supports arbitrary query
    # gene masks without packaging source cells or assuming missing genes exist.
    torch.manual_seed(seed+int(hashlib.sha256(context.encode()).hexdigest()[:6],16))
    yc=torch.as_tensor(selected.toarray(),device='cuda',dtype=torch.float32)
    for b in np.unique(batch):
        ids=np.flatnonzero(batch==b)
        if len(ids)>1:yc[ids]-=yc[ids].mean(0)
        else:yc[ids]=0.
    if len(np.unique(batch))==len(batch):
        yc=torch.as_tensor(selected.toarray(),device='cuda',dtype=torch.float32);yc-=yc.mean(0)
    covariance_rank=min(256,min(yc.shape)-1)
    _,s,v=torch.svd_lowrank(yc,q=min(covariance_rank+16,min(yc.shape)-1),niter=3)
    factor=(v[:,:covariance_rank]*s[:covariance_rank]/np.sqrt(degrees)).cpu().numpy()
    variance=(yc.square().sum(0)/degrees).cpu().numpy()
    residual=np.maximum(variance-np.sum(factor**2,axis=1),0.)
    projection=factor.T@basis
    approximate=projection.T@projection+basis.T@(residual[:,None]*basis)
    np.savez_compressed(output/f'basal_factor_{context}.npz',factor=factor,residual_variance=residual)
    approximation_error=float(np.linalg.norm(approximate-covariance)/max(np.linalg.norm(covariance),1e-12))
    retained_variance=float(np.sum(factor**2)/max(variance.sum(),1e-12))
    del yc,s,v;torch.cuda.empty_cache()
    cells.file.close()
    return covariance,approximate,{'context':context,'n_controls':len(rows),'n_batches':len(set(batch)),
        'covariance_degrees':degrees,'selected_source_rows':rows.tolist(),'gene_covariance_rank':covariance_rank,
        'projected_covariance_relative_error':approximation_error,'retained_gene_variance':retained_variance}

def fit(package,out,rank=64):
    from types import SimpleNamespace
    a=SimpleNamespace(package=Path(package),out=Path(out),rank=rank)
    a.out.mkdir(parents=True,exist_ok=True);started=time.time();seed=20261021
    torch.manual_seed(seed);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True
    meta=json.loads((a.package/'mixture.json').read_text());sources=meta['sources']
    genes=sorted(set.intersection(*(set(s['genes']) for s in sources)))
    targets=sorted(set.intersection(*(set(s['targets']) for s in sources)))
    validation=np.array([int(hashlib.sha256(('covariance:'+t).encode()).hexdigest()[:8],16)%5==0 for t in targets])
    gi={g:i for i,g in enumerate(genes)}
    direct_rows=np.array([i for i,t in enumerate(targets) if t in gi],int)
    direct_cols=np.array([gi[targets[i]] for i in direct_rows],int)
    delta=[];source_hashes={}
    for s in sources:
        tg={t:i for i,t in enumerate(s['targets'])};gg={g:i for i,g in enumerate(s['genes'])}
        d=np.load(a.package/s['delta_file'],mmap_mode='r')
        view=np.asarray(d[np.ix_([tg[t] for t in targets],[gg[g] for g in genes])],np.float32)
        view[direct_rows,direct_cols]=0;delta.append(view)
        source_hashes[s['context']]=file_hash(a.package/s['delta_file'])
    pooled=np.mean(np.stack([d[~validation] for d in delta]),axis=0)
    x=torch.as_tensor(pooled,device='cuda');rank=min(a.rank,min(x.shape)-1)
    _,singular,v=torch.svd_lowrank(x,q=min(rank+16,min(x.shape)-1),niter=4)
    basis=v[:,:rank].cpu().numpy();energy=float((singular[:rank]**2).sum()/(x*x).sum())
    del x,v,pooled;torch.cuda.empty_cache()
    np.save(a.out/'basis.npy',basis)
    covariances=[];approximations=[];control_meta=[]
    for s in sources:
        cov,approx,cm=basal_covariance(s['context'],genes,basis,seed,a.out)
        covariances.append(cov);approximations.append(approx);control_meta.append(cm)
        print('source covariance',s['context'],cm['n_controls'],flush=True)
    np.savez_compressed(a.out/'covariances.npz',**{s['context']:c for s,c in zip(sources,covariances)})
    np.savez_compressed(a.out/'approximate_covariances.npz',**{s['context']:c for s,c in zip(sources,approximations)})
    coordinates=[d@basis for d in delta]
    methods={};all_views={}
    for method in ['full_covariance','diagonal_variance','isotropic_variance']:
        matrices=[];source_matrices=[]
        for collection,values in [(matrices,covariances),(source_matrices,approximations)]:
            for cov in values:
                if method=='diagonal_variance':cov=np.diag(np.diag(cov))
                elif method=='isotropic_variance':cov=np.eye(rank)*np.trace(cov)/rank
                collection.append(cov+.1*np.trace(cov)/rank*np.eye(rank))
        roots=[power(c,.5) for c in matrices];inverse_roots=[power(c,-.5) for c in source_matrices]
        groups=[];views=[]
        for q in range(len(sources)):
            other=[s for s in range(len(sources)) if s!=q]
            base=np.mean(np.stack([delta[s] for s in other]),axis=0)
            coeff=np.mean(np.stack([coordinates[s]@inverse_roots[s]@roots[q]-coordinates[s] for s in other]),axis=0)
            adjustment=np.asarray(coeff@basis.T,np.float32);adjustment[direct_rows,direct_cols]=0
            error=base-delta[q]
            b=np.einsum('ij,ij->i',error,error,dtype=np.float64)
            linear=np.einsum('ij,ij->i',error,adjustment,dtype=np.float64)
            square=np.einsum('ij,ij->i',adjustment,adjustment,dtype=np.float64)
            view=np.stack([b,linear,square],axis=1);views.append(view)
            groups.append({'query':sources[q]['context'],'targets':len(targets),'genes':len(genes)})
        # Equal weighting of the inner query contexts; training targets alone
        # fit one nonnegative mixing coefficient with fixed ridge penalty.
        normalization=np.array([max(v[~validation,0].sum(),1e-12) for v in views])
        linear=sum(v[~validation,1].sum()/n for v,n in zip(views,normalization))/len(views)
        square=sum(v[~validation,2].sum()/n for v,n in zip(views,normalization))/len(views)
        alpha=float(np.clip(-linear/(square+.01),0,.5))
        curve=[]
        for coefficient in np.linspace(0,.5,21):
            values={}
            for split,mask in [('training',~validation),('validation',validation)]:
                values[split]=float(np.mean([(v[mask,0]+2*coefficient*v[mask,1]+coefficient**2*v[mask,2]).sum()/max(v[mask,0].sum(),1e-12) for v in views]))
            curve.append({'alpha':float(coefficient),**values})
        for g,v in zip(groups,views):
            for split,mask in [('training',~validation),('validation',validation)]:
                g[split+'_relative_mse']=float((v[mask,0]+2*alpha*v[mask,1]+alpha**2*v[mask,2]).sum()/max(v[mask,0].sum(),1e-12))
        methods[method]={'alpha':alpha,'training_relative_mse':float(np.mean([g['training_relative_mse'] for g in groups])),
            'validation_relative_mse':float(np.mean([g['validation_relative_mse'] for g in groups])),
            'inner_groups':groups,'curve':curve}
        all_views[method]=np.stack(views)
        print(method,json.dumps({k:v for k,v in methods[method].items() if k!='curve'}),flush=True)
    np.savez_compressed(a.out/'training_validation_views.npz',validation=validation,**all_views)
    result={'kind':'source-only pilot, not a cell-eval score','source_contexts':[s['context'] for s in sources],
        'input_package':str(a.package),'source_delta_sha256':source_hashes,'genes':genes,'targets':targets,
        'n_validation_targets':int(validation.sum()),'rank':rank,'seed':seed,'basis_training_only_targets':True,
        'basis_retained_training_response_energy':energy,'control_sampling':control_meta,'methods':methods,
        'seconds':time.time()-started,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'limitations':'Only source contexts and disjoint validation targets; this is not outer-context validation. Isotropic and diagonal controls distinguish scale changes from cross-program rotation. The direct target coordinate is excluded from all norms and preserved by a future inference implementation. Finite-cell covariance and observation depth can imitate biological regulation.'}
    (a.out/'pilot.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['seconds','gpu_peak_allocated_gib','basis_retained_training_response_energy']}),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--rank',type=int,default=64)
    args=parser.parse_args();fit(args.package,args.out,args.rank)
