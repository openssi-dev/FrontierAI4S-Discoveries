"""Fit a GO-anchored semantic residual using only allowed source responses."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy import sparse

def response_basis(clean,selection,rank,seed):
    torch.manual_seed(seed)
    selected=clean[torch.as_tensor(selection,device='cuda')]
    rank=min(rank,min(selected.shape)-1)
    _,_,vectors=torch.svd_lowrank(selected,q=min(rank+16,min(selected.shape)-1),niter=4)
    basis=vectors[:,:rank].T.contiguous()
    return basis,(clean@basis.T).cpu().numpy()

def go_reference(meta,table,raw_gpu,basis,targets,forbidden,go,gox):
    """All measured donors except held targets and each requested target itself."""
    gidx={g:i for i,g in enumerate(go['genes'])};gi={g:i for i,g in enumerate(meta['genes'])}
    donors=np.array([i for i,t in enumerate(meta['targets']) if t in gidx and t not in forbidden])
    names=[meta['targets'][i] for i in donors];position={t:i for i,t in enumerate(names)}
    bank=gox[[gidx[t] for t in names]]
    projected=(raw_gpu[torch.as_tensor(donors,device='cuda')]@basis.T).cpu().numpy();bcpu=basis.cpu().numpy()
    reference=np.zeros((len(targets),basis.shape[0]),np.float32);rr=[];cc=[];ww=[]
    for i,target in enumerate(targets):
        if target not in gidx:continue
        sim=np.asarray((bank@gox[gidx[target]].T).toarray()).ravel()
        if target in position:sim[position[target]]=-np.inf
        best=np.argsort(-sim)[:go['neighbors']];best=best[sim[best]>=go['min_similarity']]
        if not len(best):continue
        weights=sim[best]**go['similarity_power'];weights=weights/weights.sum()*go['neighbor_amplitude']
        reference[i]=weights@projected[best]
        if target in gi:reference[i]-=float(weights@table[donors[best],gi[target]])*bcpu[:,gi[target]]
        rr.extend([i]*len(best));cc.extend(donors[best]);ww.extend(weights)
    graph=sparse.csr_matrix((ww,(rr,cc)),shape=(len(targets),len(meta['targets'])))
    return reference,graph,len(donors)

def ridge_statistics(feature,label,selection):
    mean=feature[selection].mean(0);scale=np.maximum(feature[selection].std(0),.1)
    x=torch.as_tensor((feature-mean)/scale,device='cuda',dtype=torch.float64)
    ids=torch.as_tensor(selection,device='cuda');xt=x[ids];label_mean=label[selection].mean(0)
    y=torch.as_tensor(np.asarray(label[selection]-label_mean,np.float64),device='cuda')
    gram=xt.T@xt/len(selection);cross=xt.T@y/len(selection)
    return x,gram,cross,mean,scale,label_mean

def solve_ridge(gram,cross,ridge):
    return torch.linalg.solve(gram+ridge*torch.eye(len(gram),device='cuda',dtype=torch.float64),cross)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--package',type=Path,required=True);parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--feature-mode',choices=['all','dependency_only'],default='all')
    parser.add_argument('--depmap',type=Path,default=Path('/workspace/data/priors/depmap_train_lines.csv'));parser.add_argument('--rank',type=int,default=128);args=parser.parse_args()
    start=time.time();torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(20261021)
    p=args.package;output=p.parent/'semantic_ridge_training';output.mkdir(exist_ok=True)
    meta=json.loads((p/'table.json').read_text());fm=json.loads((args.features/'features.json').read_text());feature_genes=fm['genes'];fi={t:i for i,t in enumerate(feature_genes)}
    base=np.load(args.features/'features.npy');dep=pd.read_csv(args.depmap).set_index('symbol');columns=[c for c in meta['contexts'] if c in dep.columns]
    prior=dep[columns].reindex(feature_genes)
    dep_features=np.stack([prior.mean(axis=1).fillna(0),prior.min(axis=1).fillna(0),prior.notna().any(axis=1).astype(float)],axis=1).astype(np.float32)
    features=np.concatenate([base,dep_features],axis=1) if args.feature_mode=='all' else dep_features
    np.save(p/'semantic_ridge_features.npy',features)
    rows=np.array([i for i,t in enumerate(meta['targets']) if t in fi and meta['n_contexts'][i]>=2]);targets=[meta['targets'][i] for i in rows]
    validation=np.array([int(hashlib.sha256(('semantic-val:20261021:'+t).encode()).hexdigest()[:8],16)%5==0 for t in targets])
    train=np.flatnonzero(~validation);valid=np.flatnonzero(validation);feature=np.asarray(features[[fi[t] for t in targets]],np.float64)
    table=np.load(p/'delta.npy',mmap_mode='r');raw_gpu=torch.as_tensor(np.array(table),device='cuda');clean=raw_gpu[torch.as_tensor(rows,device='cuda')].clone()
    gi={g:i for i,g in enumerate(meta['genes'])};has=np.array([i for i,t in enumerate(targets) if t in gi]);direct_cols=np.array([gi[targets[i]] for i in has])
    clean[torch.as_tensor(has,device='cuda'),torch.as_tensor(direct_cols,device='cuda')]=0
    go=json.loads((p/'go.json').read_text());gox=sparse.load_npz(p/'go_features.npz').tocsr()
    # Validation, final refit and package serialization follow below.
    fit_and_package(args,p,output,meta,feature_genes,columns,features,rows,targets,validation,train,valid,feature,table,raw_gpu,clean,gi,go,gox,start)

def fit_and_package(args,p,output,meta,feature_genes,columns,features,rows,targets,validation,train,valid,feature,table,raw_gpu,clean,gi,go,gox,start):
    basis,truth=response_basis(clean,train,args.rank,20261021)
    reference,graph,n_donors=go_reference(meta,table,raw_gpu,basis,targets,{targets[i] for i in valid},go,gox)
    subset=graph[valid].tocoo();indices=torch.as_tensor(np.stack([subset.row,subset.col]),device='cuda')
    values=torch.as_tensor(subset.data,device='cuda',dtype=torch.float32)
    weights=torch.sparse_coo_tensor(indices,values,subset.shape,device='cuda').coalesce()
    baseline=torch.sparse.mm(weights,raw_gpu)
    for local,i in enumerate(valid):
        if targets[i] in gi:baseline[local,gi[targets[i]]]=0
    error=baseline-clean[torch.as_tensor(valid,device='cuda')]
    baseline_error=(error.double()**2).sum(1).cpu().numpy();error_projection=(error@basis.T).double().cpu().numpy()
    bcpu=basis.cpu().numpy();basis_gram=np.asarray(bcpu,np.float64)@np.asarray(bcpu,np.float64).T
    bg=np.zeros((len(valid),len(bcpu)),np.float32)
    for local,i in enumerate(valid):
        if targets[i] in gi:bg[local]=bcpu[:,gi[targets[i]]]
    x,gram,cross,mean,scale,label_mean=ridge_statistics(feature,truth-reference,train)
    curve=[];fitted={};validation_predictions={}
    for ridge in [.01,.1,1.,10.,100.]:
        coefficient=solve_ridge(gram,cross,ridge)
        prediction=(x[torch.as_tensor(valid,device='cuda')]@coefficient).cpu().numpy()+label_mean
        change_norm=np.sum((prediction@basis_gram)*prediction,axis=1)-np.sum(prediction*bg,axis=1)**2
        error_sum=baseline_error+2*np.sum(prediction*error_projection,axis=1)+change_norm
        row={'ridge':ridge,'full_gene_mse_relative_GO':float(error_sum.sum()/baseline_error.sum())};curve.append(row)
        fitted['coefficients_'+str(ridge)]=coefficient.cpu().numpy();validation_predictions['residual_'+str(ridge)]=prediction.astype(np.float32)
    selected=min(curve,key=lambda r:r['full_gene_mse_relative_GO']);active=selected['full_gene_mse_relative_GO']<.99
    np.save(output/'validation_basis.npy',bcpu);sparse.save_npz(output/'validation_GO_graph.npz',graph)
    np.savez_compressed(output/'validation_views.npz',features=feature.astype(np.float32),targets=np.array(targets),table_rows=rows,validation=validation,
        truth=truth,go_reference=reference,baseline_full_error=baseline_error,error_projection=error_projection,basis_target_columns=bg,**validation_predictions)
    np.savez_compressed(output/'validation_statistics.npz',gram=gram.cpu().numpy(),cross=cross.cpu().numpy(),feature_mean=mean,feature_scale=scale,label_mean=label_mean,basis_gram=basis_gram,**fitted)
    validation_report={'curve':curve,'selected':selected,'active':active,'n_training_targets':len(train),'n_validation_targets':len(valid),'n_GO_donors':n_donors,
        'criterion':'Best of five fixed ridge strengths must reduce target-disjoint full-gene response MSE by at least 1% versus GO; otherwise inference returns the unchanged GO prior.'}
    (output/'validation.json').write_text(json.dumps(validation_report,indent=2)+'\n');print(json.dumps(validation_report),flush=True)
    del basis,truth,reference,baseline,error,weights,x,gram,cross,coefficient;torch.cuda.empty_cache()
    # Every allowed target now participates in the refit; outer Q3 exclusions
    # remain absent from table.json and the response basis.
    selection=np.arange(len(targets));basis,truth=response_basis(clean,selection,args.rank,20261022)
    reference,graph,n_donors=go_reference(meta,table,raw_gpu,basis,targets,set(),go,gox)
    x,gram,cross,mean,scale,label_mean=ridge_statistics(feature,truth-reference,selection)
    coefficient=solve_ridge(gram,cross,selected['ridge']).cpu().numpy()
    np.save(p/'semantic_ridge_basis.npy',basis.cpu().numpy())
    np.savez_compressed(p/'semantic_ridge_weights.npz',coefficients=coefficient,feature_mean=mean,feature_scale=scale,label_mean=label_mean)
    sparse.save_npz(output/'refit_GO_graph.npz',graph)
    np.savez_compressed(output/'refit_statistics.npz',gram=gram.cpu().numpy(),cross=cross.cpu().numpy(),feature_mean=mean,feature_scale=scale,label_mean=label_mean,targets=np.array(targets),table_rows=rows)
    info={'active':active,'feature_genes':feature_genes,'output_genes':meta['genes'],'rank':int(basis.shape[0]),'feature_dimension':int(features.shape[1]),'feature_mode':args.feature_mode,
        'ridge':selected['ridge'],'validation_full_gene_mse_relative_GO':selected['full_gene_mse_relative_GO'],'source_contexts':meta['contexts'],'dependency_source_columns':columns,
        'n_training_targets':len(targets),'n_GO_donors':n_donors,'n_excluded_response_targets':len(meta.get('excluded_targets',[])),
        'definition':f'Unseen-target GO response plus a linear residual with feature mode {args.feature_mode} in a rank-128 source response basis; direct target excluded from residual. GO donors include all allowed measured targets and exclude each training query itself.',
        'seed':20261021,'full_basis_seed':20261022,'validation':validation_report,'seconds':time.time()-start,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
    (p/'semantic_ridge.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k not in ['feature_genes','output_genes']}),flush=True)

if __name__=='__main__':main()
