"""Generic basal + target response inference. All learned state is package-local."""
import json,sys,time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

HERE=Path(__file__).resolve().parent

def blend_latent(base, latent_shift, alpha, direct_index=None, norm_only=False):
    """Separate the latent mixture's downstream magnitude from its direction."""
    mixed=(1-alpha)*base+alpha*latent_shift
    if direct_index is not None:mixed[direct_index]=base[direct_index]
    if not norm_only:return mixed, None
    keep=np.ones(len(base),bool)
    if direct_index is not None:keep[direct_index]=False
    original_norm=float(np.linalg.norm(base[keep]))
    mixed_norm=float(np.linalg.norm(mixed[keep]))
    result=base.copy()
    # With zero original response, a direction-preserving control cannot carry
    # a nonzero norm. Keep that edge case at zero and expose it in diagnostics.
    if original_norm>1e-12:result[keep]*=mixed_norm/original_norm
    info={'base_downstream_l2':original_norm,'mixture_downstream_l2':mixed_norm,
          'control_downstream_l2':float(np.linalg.norm(result[keep])),
          'zero_direction_fallback':original_norm<=1e-12 and mixed_norm>1e-12}
    return result, info

def main(input_root,output_root):
    start=time.time();inp=Path(input_root);out=Path(output_root)
    cfg=json.loads((HERE/'config.json').read_text())
    meta=json.loads((HERE/'table.json').read_text())
    table=np.load(HERE/'delta.npy',mmap_mode='r')
    ti={t:i for i,t in enumerate(meta['targets'])};gi={g:i for i,g in enumerate(meta['genes'])}
    rare_support=None;rare_support_meta=None
    if (HERE/'rare_support.json').exists():
        rare_support_meta=json.loads((HERE/'rare_support.json').read_text())
        assert rare_support_meta['genes']==meta['genes'] and rare_support_meta['targets']==meta['targets']
        rare_support=np.load(HERE/rare_support_meta['file'],mmap_mode='r')
    basal=ad.read_h5ad(inp/'basal.h5ad')
    mean_calibration=None;unseen_mean_calibration=None;mean_calibration_diagnostics=[]
    if (HERE/'mean_calibration.json').exists():
        from mean_calibration_model import MeanCalibration
        mean_calibration=MeanCalibration(HERE)
        unseen_mean_calibration=MeanCalibration(HERE,domain="unseen")
    requests=[json.loads(l) for l in (inp/'requests.jsonl').read_text().splitlines() if l.strip()]
    X=sparse.csr_matrix(basal.X,dtype=np.float32)
    totals=np.asarray(X.sum(axis=1)).ravel();totals[totals==0]=1
    logX=(sparse.diags(1e4/totals)@X).tocsr();logX.data=np.log1p(logX.data)
    mean=np.asarray(logX.mean(axis=0)).ravel()
    cols=np.array([gi.get(str(g),-1) for g in basal.var_names]);known=cols>=0
    mixture=None
    if (HERE/'mixture.json').exists():
        from mixture import SourceMixture
        mixture=SourceMixture(HERE,basal.var_names,mean,basal=basal,config=cfg)
    latent=None
    if (HERE/'latent.json').exists():
        from latent import BasalLatentDecoder
        latent=BasalLatentDecoder(HERE,basal,cfg)
    semantic=None
    if (HERE/'semantic.json').exists():
        from semantic import SemanticResponse
        semantic=SemanticResponse(HERE)
    semantic_ridge=None
    if (HERE/'semantic_ridge.json').exists():
        from semantic_ridge import SemanticRidgeResponse
        semantic_ridge=SemanticRidgeResponse(HERE)
    go_cfg=None
    go_gate=json.loads((HERE/'go_gate.json').read_text()) if (HERE/'go_gate.json').exists() else None
    gate=None
    if (HERE/'gate.json').exists():
        gate=json.loads((HERE/'gate.json').read_text())
        gate_source_mu=np.load(HERE/'gate_source_target_mu.npy')
    if (HERE/'go.json').exists():
        go_cfg=json.loads((HERE/'go.json').read_text());go_idx={g:i for i,g in enumerate(go_cfg['genes'])}
        go_x=sparse.load_npz(HERE/'go_features.npz').tocsr()
        go_train_targets=np.array([i for i,t in enumerate(meta['targets']) if t in go_idx])
        go_train=go_x[[go_idx[meta['targets'][i]] for i in go_train_targets]]
    blocks=[];ids=[];targets=[];diagnostics=[]
    for r in requests:
        rng=np.random.default_rng(int(r.get('seed',0)));n=int(r['n_cells']);target=r['perturbation']['target']
        idx=rng.choice(basal.n_obs,size=n,replace=basal.n_obs<n)
        transferred=None;transferred_query=None;neighbors=[];source_weights=[];unknown_method=None;latent_control=None;semantic_base=None;semantic_control=None
        if target not in ti and semantic:
            transferred=semantic.predict(target)
            if transferred is not None:unknown_method='semantic'
        if target not in ti and transferred is None and go_cfg and target in go_idx:
            sim=np.asarray((go_train@go_x[go_idx[target]].T).toarray()).ravel()
            best=np.argsort(-sim)[:go_cfg['neighbors']];best=best[sim[best]>=go_cfg['min_similarity']]
            if len(best):
                w=sim[best]**go_cfg['similarity_power'];w/=w.sum()
                neighbor_amplitude=go_cfg['neighbor_amplitude']
                if go_gate:
                    dep=go_gate['dependency_prior'];neighbor_names=[meta['targets'][go_train_targets[i]] for i in best]
                    valid=np.array([t in dep for t in neighbor_names]);difference=0.
                    if target in dep and valid.any():
                        nv=np.array([dep.get(t,0.) for t in neighbor_names]);difference=float(np.sum(w[valid]*nv[valid])/w[valid].sum()-dep[target])
                    b0,b1=go_gate['coefficients'];neighbor_amplitude=float(min(2,np.exp(b0+b1*np.clip(difference,-2,2))))
                donor_rows=go_train_targets[best]
                donor_deltas=table[donor_rows]
                if cfg.get('clean_go_donor_direct',False):
                    donor_deltas=donor_deltas.copy()
                    for j,row in enumerate(donor_rows):
                        donor=meta['targets'][row]
                        if donor in gi:donor_deltas[j,gi[donor]]=0.
                transferred=(w[:,None]*donor_deltas).sum(0)*neighbor_amplitude
                unknown_method='GO neighbors'
                neighbors=[{'target':meta['targets'][go_train_targets[i]],'similarity':float(sim[i])} for i in best]
                if cfg.get('go_source_mixture',False):
                    if mixture is None:raise ValueError('GO source weighting requires source response banks')
                    transferred_query=np.zeros(basal.n_vars,np.float64)
                    for j,weight in zip(best,w):
                        donor=meta['targets'][go_train_targets[j]]
                        donor_response,donor_weights=mixture.predict(donor,affinity_target=target)
                        if donor_response is None:raise ValueError('Missing source donor: '+donor)
                        if cfg.get('clean_go_donor_direct',False) and donor in basal.var_names:
                            donor_response[basal.var_names.get_loc(donor)]=0.
                        transferred_query+=weight*donor_response
                        source_weights.extend([{'donor':donor,'donor_weight':float(weight),**x} for x in donor_weights])
                    transferred_query=np.asarray(transferred_query*neighbor_amplitude,np.float32)
                    unknown_method='GO neighbors with query-target source affinity'
        if target not in ti and semantic_ridge:
            correction=semantic_ridge.predict(target)
            if correction is not None:
                if transferred_query is not None:raise ValueError('Semantic ridge requires its fitted fixed GO prior')
                anchor_fraction=semantic_ridge.meta.get('anchor_fraction',1.)
                if anchor_fraction!=1. and transferred is not None:transferred=transferred*anchor_fraction
                if cfg.get('semantic_ridge_norm_only',False):semantic_base=np.zeros(len(meta['genes']),np.float32) if transferred is None else transferred.copy()
                transferred=correction if transferred is None else transferred+correction
                unknown_method='GO neighbors plus semantic ridge residual' if neighbors else 'semantic ridge residual'
        if target not in ti and transferred is None and not (cfg.get('unknown_direct',False) and target in basal.var_names):
            counts=X[idx].copy()
            diagnostics.append({'target':target,'known':False})
        else:
            delta=np.zeros(basal.n_vars,np.float32)
            if target in ti:
                if mixture and not cfg.get('go_source_mixture_only',False):
                    delta,source_weights=mixture.predict(target)
                    if delta is None:raise ValueError('Source mixture missing a table target: '+target)
                    delta*=cfg.get('effect_scale',1.)
                else:delta[known]=table[ti[target],cols[known]]*cfg.get('effect_scale',1.)
            elif transferred_query is not None:delta=transferred_query*cfg.get('effect_scale',1.)
            elif transferred is not None:delta[known]=transferred[cols[known]]*cfg.get('effect_scale',1.)
            if semantic_base is not None:
                original=np.zeros(basal.n_vars,np.float32);original[known]=semantic_base[cols[known]]*cfg.get('effect_scale',1.)
                direct_index=basal.var_names.get_loc(target) if target in basal.var_names else None
                delta,semantic_control=blend_latent(original,delta,1.,direct_index,True)
            if cfg.get('downstream_scale',1.)!=1.:
                tc=basal.var_names.get_loc(target) if target in basal.var_names else None
                direct=delta[tc] if tc is not None else None
                delta*=cfg['downstream_scale']
                if tc is not None:delta[tc]=direct
            if latent and target in ti:
                latent_shift=latent.predict(target)
                if latent_shift is not None:
                    # Keep the observed direct target response; transfer downstream genes.
                    tc=basal.var_names.get_loc(target) if target in basal.var_names else None
                    alpha=cfg.get('latent_fraction',.25)
                    delta,latent_control=blend_latent(delta,latent_shift,alpha,tc,cfg.get('latent_norm_only',False))
            amplitude=1.
            if gate and target in ti:
                ratio=0.
                if target in basal.var_names and np.isfinite(gate_source_mu[ti[target]]):
                    ratio=float(np.clip(np.log((mean[basal.var_names.get_loc(target)]+.05)/(gate_source_mu[ti[target]]+.05)),-3,3))
                if cfg.get('gate_intercept_only',False):ratio=0.
                amplitude=float(np.clip(1+gate['beta'][0]+gate['beta'][1]*ratio,0,2))
                delta*=amplitude
            cells=logX[idx].toarray();rare_suppressed=0;rare_stochastic=0;suppress=None;suppressed_empty=None
            transport=cfg.get('unknown_transport') if target not in ti else None
            transport=transport or cfg['transport']
            if transport=='additive':
                cells=np.maximum(0,cells+delta[None,:])
            elif transport in ['multiplicative_log','hybrid_rare']:
                ratio=np.clip(1+delta/np.maximum(mean,cfg.get('mean_floor',0.02)),cfg.get('min_ratio',0.),cfg.get('max_ratio',4.))
                if transport=='hybrid_rare':
                    # A continuous basal-dependent mixture permits occupancy changes for
                    # genes near the detection floor while preserving common-gene zeros.
                    additive_weight=np.clip(1-mean/cfg.get('rare_mean_threshold',.01),0,1)
                    if rare_support is not None and target in ti:
                        bits=np.unpackbits(rare_support[ti[target]],count=len(meta['genes']),bitorder=rare_support_meta['bitorder']).astype(bool)
                        supported=np.zeros(basal.n_vars,bool);supported[known]=bits[cols[known]]
                        if target in basal.var_names:supported[basal.var_names.get_loc(target)]=True
                        suppress=(additive_weight>0)&(delta>0)&(~supported)
                        suppressed_empty=cells[:,suppress]==0
                        if cfg.get('rare_support_mode','zero')=='zero':rare_suppressed=int(suppress.sum())
                        else:rare_stochastic=int(suppress.sum())
                    cells=(1-additive_weight[None,:])*cells*ratio[None,:]+additive_weight[None,:]*np.maximum(0,cells+delta[None,:])
                    if suppress is not None and cfg.get('rare_support_mode','zero')=='zero':cells[:,suppress]=np.where(suppressed_empty,0.,cells[:,suppress])
                else:cells*=ratio[None,:]
            else: raise ValueError(transport)
            if target not in ti and cfg.get('unknown_direct',False) and target in basal.var_names:
                tc=basal.var_names.get_loc(target)
                cells[:,tc]=np.log1p(np.expm1(logX[idx,tc].toarray().ravel())*cfg.get('unknown_count_knockdown',0.2))
            desired_counts=np.expm1(np.minimum(cells,20))*(totals[idx,None]/1e4)
            selective_stochastic=suppress is not None and cfg.get('rare_support_mode','zero')=='stochastic'
            if cfg.get('stochastic_zero_fill',False) or selective_stochastic:
                # Deterministic fractional counts in every formerly empty cell
                # create DE certainty unsupported by the intended mean shift.
                # Randomize only newly occupied rare-gene entries, preserving
                # their expected log expression at the original library size.
                if selective_stochastic:
                    mask=np.zeros(desired_counts.shape,bool)
                    mask[:,suppress]=suppressed_empty
                    mask&=desired_counts>0
                else:
                    original=X[idx].toarray()
                    mask=(original==0)&(desired_counts>0)&(mean[None,:]<cfg.get('rare_mean_threshold',.01))
                rr,cc=np.nonzero(mask)
                values=desired_counts[rr,cc];lower=np.floor(values)
                scale=1e4/totals[idx[rr]]
                low_log=np.log1p(lower*scale);high_log=np.log1p((lower+1)*scale)
                probability=np.clip((cells[rr,cc]-low_log)/np.maximum(high_log-low_log,1e-12),0,1)
                desired_counts[rr,cc]=lower+rng.binomial(1,probability)
            if cfg.get('molecule_transport',False):
                basal_counts=X[idx].toarray()
                original=np.rint(basal_counts).astype(np.int64)
                keep=np.minimum(1,desired_counts/np.maximum(basal_counts,1e-8))
                # Thin lost molecules, add new molecules, and leave zero changes exact.
                retained=rng.binomial(original,keep)
                added=rng.poisson(np.maximum(desired_counts-basal_counts,0))
                desired_counts=(retained+added).astype(np.float32)
            counts=sparse.csr_matrix(desired_counts)
            if mean_calibration is not None and target in ti:
                direct_index=basal.var_names.get_loc(target) if target in basal.var_names else None
                counts,calibration_info=mean_calibration.adjust(counts,delta,mean,np.asarray(logX[idx].mean(axis=0)).ravel(),direct_index)
                mean_calibration_diagnostics.append({'request_id':r['request_id'],'target':target,'domain':'known',**calibration_info})
            elif unseen_mean_calibration is not None and (transferred is not None or transferred_query is not None):
                direct_index=basal.var_names.get_loc(target) if target in basal.var_names else None
                counts,calibration_info=unseen_mean_calibration.adjust(counts,delta,mean,np.asarray(logX[idx].mean(axis=0)).ravel(),direct_index)
                mean_calibration_diagnostics.append({'request_id':r['request_id'],'target':target,'domain':'unseen',**calibration_info})
            if cfg.get('diagnostics',True):
                norm=(sparse.diags(1e4/np.maximum(np.asarray(counts.sum(axis=1)).ravel(),1))@counts).tocsr()
                norm.data=np.log1p(norm.data)
                got=np.asarray(norm.mean(axis=0)).ravel()-np.asarray(logX[idx].mean(axis=0)).ravel()
                diagnostics.append({'target':target,'known':target in ti,'unknown_method':unknown_method,'neighbors':neighbors,'source_weights':source_weights,'amplitude':amplitude,'latent_norm_control':latent_control,'semantic_ridge_norm_control':semantic_control,'desired_l2':float(np.linalg.norm(delta)),
                                    'achieved_l2':float(np.linalg.norm(got)), 'transport_rmse':float(np.sqrt(np.mean((got-delta)**2))), 'rare_positive_additive_genes_suppressed':rare_suppressed,
                                    'rare_positive_additive_genes_stochastic':rare_stochastic,
                                    'transport_cosine':float(np.dot(got,delta)/(np.linalg.norm(got)*np.linalg.norm(delta)+1e-10))})
        blocks.append(counts);ids.extend([r['request_id']]*n);targets.extend([target]*n)
    pred=ad.AnnData(X=sparse.vstack(blocks,format='csr',dtype=np.float32),
                   obs=pd.DataFrame({'request_id':ids,'target_gene':targets},index=[f'p{i}' for i in range(len(ids))]),var=basal.var.copy())
    out.mkdir(parents=True,exist_ok=True);pred.write_h5ad(out/'predictions.h5ad')
    (out/'diagnostics.json').write_text(json.dumps(diagnostics)+'\n')
    if mean_calibration is not None:(out/'mean_calibration_diagnostics.json').write_text(json.dumps({'state':mean_calibration.diagnostics,'unseen_state':unseen_mean_calibration.diagnostics,'requests':mean_calibration_diagnostics},indent=2)+'\n')
    if latent:(out/'latent_diagnostics.json').write_text(json.dumps(latent.diagnostics,indent=2)+'\n')
    if mixture:(out/'mixture_state_diagnostics.json').write_text(json.dumps(mixture.diagnostics,indent=2)+'\n')
    print(json.dumps({'seconds':time.time()-start,'cells':pred.n_obs,'genes':pred.n_vars,'transport':cfg['transport']}),flush=True)

if __name__=='__main__': main(sys.argv[1],sys.argv[2])
