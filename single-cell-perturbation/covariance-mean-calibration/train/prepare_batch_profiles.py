"""Estimate batch offsets from training control cells, for a future data-strategy ablation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse,json,time
from pathlib import Path
import anndata as ad,numpy as np,pandas as pd
from scipy import sparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--contexts',nargs='+',default=['k562','jurkat','hct116','hek293t']);a=ap.parse_args()
    root=Path('/workspace/research/batch_profiles');root.mkdir(exist_ok=True)
    for c in a.contexts:
        start=time.time();out=root/c;out.mkdir(exist_ok=True)
        if (out/'diagnostics.json').exists():continue
        cells=ad.read_h5ad(Path('/workspace/data/train')/c/'cells.h5ad',backed='r')
        control=cells.obs.is_control.to_numpy();codes,names=pd.factorize(cells.obs.batch.astype(str),sort=True)
        ci=np.flatnonzero(control);X=sparse.csr_matrix(cells.X[ci],dtype=np.float32)
        totals=np.asarray(X.sum(1)).ravel();Y=(sparse.diags(1e4/np.maximum(totals,1))@X).tocsr();Y.data=np.log1p(Y.data)
        sums=sparse.csr_matrix((np.ones(len(ci),np.float32),(codes[ci],np.arange(len(ci)))),shape=(len(names),len(ci)))@Y
        nc=np.bincount(codes[ci],minlength=len(names));means=sums.toarray()/np.maximum(nc[:,None],1)
        mu=np.asarray(Y.mean(0)).ravel();sd2=np.asarray(Y.multiply(Y).mean(0)).ravel()-mu**2
        centered=means-mu;centered[nc==0]=0
        norm2=(centered**2).sum(1);noise=sd2.sum()*np.maximum(1/np.maximum(nc,1)-1/len(ci),0)
        shrink=np.clip(1-noise/np.maximum(norm2,1e-10),0,1);shrink[nc==0]=0
        centered*=shrink[:,None]
        tc,targets=pd.factorize(cells.obs.target_gene.astype(str),sort=True)
        counts=sparse.csr_matrix((np.ones(cells.n_obs,np.float32),(tc,codes)),shape=(len(targets),len(names)))
        nt=np.asarray(counts.sum(1)).ravel();weights=(sparse.diags(1/np.maximum(nt,1))@counts).toarray().astype(np.float32)
        np.savez_compressed(out/'profiles.npz',genes=np.array(cells.var_names,dtype=str),targets=np.array(targets,dtype=str),
                            centered=centered.astype(np.float32),target_batch_weights=weights,shrink=shrink.astype(np.float32),n_control=nc)
        sample=np.random.default_rng(20261021).choice(len(targets),min(1000,len(targets)),replace=False)
        correction=weights[sample]@centered
        result={'context':c,'n_controls':len(ci),'n_batches':len(names),'seconds':time.time()-start,
                'batch_offset_norm_quantiles':np.quantile(np.sqrt(norm2),[0,.1,.5,.9,1]).tolist(),
                'shrink_quantiles':np.quantile(shrink,[0,.1,.5,.9,1]).tolist(),
                'sampled_target_correction_norm_quantiles':np.quantile(np.linalg.norm(correction,axis=1),[0,.1,.5,.9,1]).tolist(),
                'method':'Batch control mean minus pooled sampled-control mean; James-Stein-style scalar shrinkage subtracting sampling trace variance; target batch weights from shipped capped cells',
                'limitation':'Target batch proportions are sampled, not full-source counts. Correction has not yet been evaluated.'}
        (out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n');cells.file.close();print(json.dumps(result),flush=True)

if __name__=='__main__':main()
