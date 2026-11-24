"""Exact current seen-target count transport for source-only calibration studies."""
import numpy as np
from scipy import sparse

def normalized(x):
    x=sparse.csr_matrix(x,dtype=np.float32);totals=np.asarray(x.sum(1)).ravel();totals[totals==0]=1;log=(sparse.diags(1e4/totals)@x).tocsr();log.data=np.log1p(log.data);return log,totals,np.asarray(log.mean(0)).ravel()

def transport(log,totals,mean,delta,rows,cfg):
    assert cfg['transport']=='hybrid_rare' and cfg['effect_scale']==1 and cfg['downstream_scale']==1
    assert not any(cfg.get(k,False) for k in ['molecule_transport','stochastic_zero_fill','rare_support','latent_decoder','gate'])
    cells=log[rows].toarray();ratio=np.clip(1+delta/np.maximum(mean,cfg.get('mean_floor',.02)),cfg.get('min_ratio',0.),cfg.get('max_ratio',4.));weight=np.clip(1-mean/cfg.get('rare_mean_threshold',.01),0,1);cells=(1-weight[None,:])*cells*ratio[None,:]+weight[None,:]*np.maximum(0,cells+delta[None,:]);counts=np.expm1(np.minimum(cells,20))*(totals[rows,None]/1e4);return sparse.csr_matrix(counts)
