"""Unsupervised, context-independent gene features from mounted ESM-2 and GO.

No perturbation responses enter this representation preparation. The downstream
Q3 model must still exclude its designated targets from supervised training.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy import sparse

def main():
    start=time.time();out=Path('/workspace/research/semantic_features');out.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(20261021)
    prior=torch.load('/workspace/data/priors/esm2_gene_embeddings.pt',map_location='cpu',weights_only=False)
    names=list(prior);z=torch.stack([prior[t].flatten().float() for t in names]).to('cuda')
    z=torch.nn.functional.normalize(z,dim=1);mean=z.mean(0);z-=mean
    _,_,v=torch.pca_lowrank(z,q=272,center=False,niter=4);v=v[:,:256]
    projection=z@v;retained=float((projection*projection).sum()/(z*z).sum())
    projection=torch.nn.functional.normalize(projection,dim=1).cpu().numpy()
    np.savez(out/'esm_preprocessing.npz',mean=mean.cpu().numpy(),projection=v.cpu().numpy())
    df=pd.read_csv('/workspace/data/priors/go_annotations.tsv.gz',sep='\t').drop_duplicates(['symbol','go_id'])
    df=df[df.aspect.isin(['P','C'])];freq=df.groupby('go_id').symbol.nunique();terms=set(freq[(freq>=3)&(freq<=500)].index);df=df[df.go_id.isin(terms)]
    genes=sorted(set(names)|set(df.symbol));gi={g:i for i,g in enumerate(genes)};terms=sorted(terms)
    hashes={t:int(hashlib.sha256(('semantic-go:20261021:'+t).encode()).hexdigest()[:16],16) for t in terms}
    rr=df.symbol.map(gi).to_numpy();cc=np.array([hashes[t]%1024 for t in df.go_id]);sign=np.array([1 if (hashes[t]>>12)%2 else -1 for t in df.go_id])
    weights=np.sqrt(np.log1p(len(set(df.symbol))/freq.loc[df.go_id].to_numpy())).astype(np.float32)*sign
    go=sparse.csr_matrix((weights,(rr,cc)),shape=(len(genes),1024)).toarray().astype(np.float32)
    go/=np.maximum(np.linalg.norm(go,axis=1,keepdims=True),1e-8)
    features=np.zeros((len(genes),1282),np.float32);ix=[gi[t] for t in names]
    features[ix,:256]=projection;features[:,256:1280]=go;features[ix,1280]=1
    features[[gi[t] for t in set(df.symbol)],1281]=1
    np.save(out/'features.npy',features)
    result={'genes':genes,'feature_dimensions':1282,'esm_dimensions':256,'go_dimensions':1024,
        'esm_processing':'Unit protein embeddings, center over prior genes, rank256 PCA, unit row projections',
        'go_processing':'P/C terms, sizes3..500, sqrt-IDF weights, deterministic signed feature hashing to1024, unit rows',
        'last_two_features':['ESM available','GO available'],'esm_retained_variance':retained,
        'seed':20261021,'seconds':time.time()-start,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'supervised_labels_used':False,'sources':['mounted priors/esm2_gene_embeddings.pt','mounted priors/go_annotations.tsv.gz']}
    (out/'features.json').write_text(json.dumps(result)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='genes'}),flush=True)

if __name__=='__main__':main()
