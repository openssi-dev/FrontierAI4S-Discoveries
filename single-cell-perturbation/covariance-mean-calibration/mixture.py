"""Basal-dependent mixture of learned source-context responses."""
import json,time
from pathlib import Path
import numpy as np

def profile_distance(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    a=a-a.mean();b=b-b.mean()
    return float(np.clip(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),0,2))

def cosine_distance(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    return float(np.clip(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),0,2))

class SourceMixture:
    def __init__(self,package,genes,mean,basal=None,config=None):
        started=time.time()
        package=Path(package);self.meta=json.loads((package/'mixture.json').read_text())
        availability=json.loads((package/'gene_availability.json').read_text()) if (package/'gene_availability.json').exists() else None
        specific=json.loads((package/'gene_specific_availability.json').read_text()) if (package/'gene_specific_availability.json').exists() else None
        gene_exponents={}
        if specific and specific['active']:
            gene_exponents=dict(zip(specific['genes'],np.load(package/specific['beta_file'])))
        self.query_index={str(g):i for i,g in enumerate(genes)};self.mean=mean;self.sources=[]
        self.covariance=None
        self.covariance_norm_only=bool((config or {}).get('covariance_norm_only',False))
        se_query=None;use_se=self.meta.get('distance_method')=='se_basal_cosine'
        self.diagnostics={'distance_method':self.meta.get('distance_method','gene_profile_pearson')}
        if specific:self.diagnostics['gene_specific_availability']={'active':specific['active'],'trained_genes':len(gene_exponents)}
        self.global_amplitude=None
        if (package/'global_amplitude.json').exists():
            from global_amplitude import GlobalAmplitude
            self.global_amplitude=GlobalAmplitude(package,basal)
            self.diagnostics['global_amplitude']=self.global_amplitude.diagnostics
        if use_se and self.meta['beta'][0]!=0 and basal is not None and basal.n_obs>=16 and basal.n_vars>=2048:
            from se_encoder import encode_basal
            seed=(config or {}).get('seed',20261021);rng=np.random.default_rng(seed)
            rows=np.sort(rng.choice(basal.n_obs,min(basal.n_obs,2048),replace=False))
            z=encode_basal(basal[rows].copy(),seed=seed)
            if z is not None:
                se_query=np.asarray(z,np.float64).mean(0)
                self.diagnostics.update(basal_cells=len(rows),query_state_norm=float(np.linalg.norm(se_query)))
        self.diagnostics['se_active']=se_query is not None
        for s in self.meta['sources']:
            g={v:i for i,v in enumerate(s['genes'])};t={v:i for i,v in enumerate(s['targets'])}
            qi=np.array([i for i,v in enumerate(genes) if str(v) in g],dtype=int)
            si=np.array([g[str(genes[i])] for i in qi],dtype=int)
            mu=np.load(package/s['mean_file'])
            if use_se:
                # With unavailable SE coverage, equal state distances cancel in
                # the softmax; the target-expression feature remains usable.
                dist=cosine_distance(se_query,np.load(package/s['se_mean_file'])) if se_query is not None else 0.
            else:dist=profile_distance(mean[qi],mu[si]) if len(qi)>1 else 1.
            gene_factor=None
            if availability and (availability['beta']!=0 or gene_exponents):
                ratio=np.log((mean[qi]+availability['offset'])/(mu[si]+availability['offset']))
                exponent=np.array([gene_exponents.get(str(genes[i]),availability['beta']) for i in qi]) if gene_exponents else availability['beta']
                gene_factor=np.exp(exponent*np.clip(ratio,-availability['logratio_clip'],availability['logratio_clip']))
            self.sources.append({'meta':s,'genes':g,'targets':t,'query_columns':qi,'source_columns':si,
                'mu':mu,'delta':np.load(package/s['delta_file'],mmap_mode='r'),'distance':dist,'gene_factor':gene_factor})
        self.diagnostics.update(seconds=time.time()-started,source_distances={s['meta']['context']:s['distance'] for s in self.sources})
        if (package/'covariance.json').exists():
            from covariance import CovarianceTransport
            self.covariance=CovarianceTransport(package,basal)
            self.diagnostics['covariance']=self.covariance.diagnostics

    def predict(self,target,affinity_target=None):
        # A functionally related donor can supply the response while the
        # unknown requested target supplies the basal-affinity features.
        affinity_target=target if affinity_target is None else affinity_target
        sources=[s for s in self.sources if target in s['targets']]
        if not sources:return None,[]
        features=[]
        for s in sources:
            td=np.nan
            if affinity_target in self.query_index and affinity_target in s['genes']:
                td=float(np.clip(abs(np.log((self.mean[self.query_index[affinity_target]]+.05)/(s['mu'][s['genes'][affinity_target]]+.05))),0,3))
            features.append([s['distance'],td])
        f=np.array(features,np.float64);valid=np.isfinite(f[:,1]);f[~valid,1]=np.mean(f[valid,1]) if np.any(valid) else 0.
        f/=np.array(self.meta['feature_scales'])
        logits=-f@np.array(self.meta['beta']);w=np.exp(logits-logits.max());w/=w.sum()
        floor=self.meta['uniform_floor'];w=(1-floor)*w+floor/len(w)
        total=np.zeros(len(self.mean),np.float64);denom=total.copy();weights=[]
        original_total=total.copy() if self.covariance_norm_only else None
        for s,weight in zip(sources,w):
            qi=s['query_columns'];si=s['source_columns']
            source_delta=np.asarray(s['delta'][s['targets'][target],si],np.float64)
            if self.global_amplitude is not None:
                direct=source_delta[qi==self.query_index[target]].copy() if target in self.query_index else None
                source_delta*=self.global_amplitude.gains[s['meta']['context']]
                if direct is not None:source_delta[qi==self.query_index[target]]=direct
            if s['gene_factor'] is not None:
                factor=s['gene_factor'].copy()
                if target in self.query_index:factor[qi==self.query_index[target]]=1.
                source_delta=source_delta*factor
            if original_total is not None:original_total[qi]+=weight*source_delta
            if self.covariance is not None:
                change=self.covariance.correction(s['meta']['context'],source_delta,qi,self.query_index.get(target))
                if change is not None:
                    columns,shift=change;positions=np.searchsorted(qi,columns)
                    source_delta[positions]+=shift
            total[qi]+=weight*source_delta;denom[qi]+=weight
            weights.append({'source':s['meta']['context'],'weight':float(weight)})
        result=np.asarray(total/np.maximum(denom,1e-12),np.float32)
        if original_total is not None:
            from covariance import match_downstream_norm
            original=np.asarray(original_total/np.maximum(denom,1e-12),np.float32)
            result,diagnostic=match_downstream_norm(original,result,self.query_index.get(target))
            self.diagnostics.setdefault('norm_controls',{})[target]=diagnostic
        return result,weights
