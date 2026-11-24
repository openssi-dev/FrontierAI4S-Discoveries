"""Basal-only covariance transport of learned source response programs."""
import json,time
from pathlib import Path
import numpy as np
from scipy import sparse

def match_downstream_norm(base,corrected,target_index=None):
    """Retain the original direction at the corrected vector's downstream norm."""
    original=np.asarray(base,np.float64).copy();changed=np.asarray(corrected,np.float64).copy()
    direct=original[target_index] if target_index is not None else None
    if target_index is not None:original[target_index]=0.;changed[target_index]=0.
    old_norm=float(np.linalg.norm(original));new_norm=float(np.linalg.norm(changed))
    result=original*(new_norm/old_norm) if old_norm>0 else original
    if target_index is not None:result[target_index]=direct
    return np.asarray(result,np.float32),{'original_norm':old_norm,'matched_norm':new_norm,
        'zero_original_direction':bool(old_norm==0 and new_norm>0)}

class CovarianceTransport:
    def __init__(self,package,basal):
        start=time.time();package=Path(package)
        self.meta=json.loads((package/'covariance.json').read_text());self.active=False
        self.diagnostics={'active':False,'alpha':self.meta['alpha']}
        if not self.meta['alpha'] or basal is None:
            self.diagnostics['reason']='zero fitted coefficient or absent basal cells';return
        gi={str(g):i for i,g in enumerate(basal.var_names)}
        columns=[i for i,g in enumerate(self.meta['genes']) if g in gi]
        coverage=len(columns)/max(len(self.meta['genes']),1)
        if basal.n_obs<self.meta['minimum_basal_cells'] or len(columns)<self.meta['minimum_shared_genes']:
            self.diagnostics.update(reason='insufficient basal cells or response-basis gene coverage',gene_coverage=coverage);return
        self.query_columns=np.array([gi[self.meta['genes'][i]] for i in columns],int)
        basis=np.load(package/'covariance_basis.npy');selected=np.asarray(basis[columns],np.float64)
        eig,vec=np.linalg.eigh(selected.T@selected);keep=eig>max(eig.max()*1e-6,1e-12)
        if not keep.any():
            self.diagnostics.update(reason='empty response subspace on query panel',gene_coverage=coverage);return
        self.basis=selected@(vec[:,keep]/np.sqrt(eig[keep]))
        rng=np.random.default_rng(self.meta['seed'])
        rows=np.sort(rng.choice(basal.n_obs,min(basal.n_obs,self.meta['max_basal_cells']),replace=False))
        x=sparse.csr_matrix(basal.X[rows],dtype=np.float32);tot=np.asarray(x.sum(1)).ravel()
        y=(sparse.diags(1e4/np.maximum(tot,1))@x).tocsr();y.data=np.log1p(y.data)
        z=np.asarray(y[:,self.query_columns]@self.basis,np.float64)
        batches=basal.obs.batch.astype(str).to_numpy()[rows] if 'batch' in basal.obs else np.full(len(rows),'pooled')
        centered=np.zeros_like(z);degrees=0
        for batch in np.unique(batches):
            sel=batches==batch
            if sel.sum()>1:centered[sel]=z[sel]-z[sel].mean(0);degrees+=int(sel.sum()-1)
        if not degrees:centered=z-z.mean(0);degrees=max(len(z)-1,1)
        covariance=centered.T@centered/degrees;rank=len(covariance)
        ridge=self.meta['ridge_trace_fraction']*np.trace(covariance)/rank
        eig,vec=np.linalg.eigh(covariance+ridge*np.eye(rank))
        query_root=(vec*np.sqrt(np.maximum(eig,1e-10)))@vec.T
        self.sources={}
        for s in self.meta['sources']:
            factor=np.load(package/s['factor_file'])
            projection=np.asarray(factor['factor'][columns],np.float64).T@self.basis
            cov=projection.T@projection+self.basis.T@(factor['residual_variance'][columns,None]*self.basis)
            source_ridge=self.meta['ridge_trace_fraction']*np.trace(cov)/rank
            values,vectors=np.linalg.eigh(cov+source_ridge*np.eye(rank))
            inverse=(vectors/np.sqrt(np.maximum(values,1e-10)))@vectors.T
            self.sources[s['context']]={'operator':inverse@query_root-np.eye(rank)}
        self.active=True
        self.diagnostics.update(active=True,gene_coverage=coverage,basal_cells=len(rows),covariance_degrees=degrees,
            ridge=float(ridge),seconds=time.time()-start)

    def correction(self,context,source_response,source_query_columns,target_index=None):
        if not self.active:return None
        source=self.sources[context]
        positions=np.searchsorted(source_query_columns,self.query_columns)
        if not np.array_equal(source_query_columns[positions],self.query_columns):raise ValueError('Source response lacks a covariance-basis gene')
        downstream=source_response[positions].copy()
        if target_index is not None:downstream[self.query_columns==target_index]=0.
        shift=self.meta['alpha']*(downstream@self.basis@source['operator'])@self.basis.T
        if target_index is not None:shift[self.query_columns==target_index]=0.
        return self.query_columns,shift
