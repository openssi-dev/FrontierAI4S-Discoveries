"""Count calibration for source-held-target semantic predictions.

Four audit views inherit the existing global80 exclusions. The separate full
view is for possible deployment activation, not an audit test of those80.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import hashlib
import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path
import anndata as ad
import numpy as np
import torch
from scipy import sparse
from record import append,now,file_hash,clean_json
from calibration_transport import normalized
from count_mean_calibration_gpu import calibrate

R=Path(__file__).resolve().parent


def mean_log(counts):
    x=sparse.csr_matrix(counts,dtype=np.float64)
    total=np.asarray(x.sum(1)).ravel()
    log=(sparse.diags(1e4/np.maximum(total,1))@x).tocsr()
    log.data=np.log1p(log.data)
    return np.asarray(log.mean(0)).ravel()


def unknown_transport(log,total,mu,delta,index,cfg,direct):
    assert cfg['unknown_transport']=='hybrid_rare'
    cells=log[index].toarray()
    ratio=np.clip(1+delta/np.maximum(mu,cfg.get('mean_floor',.02)),cfg.get('min_ratio',0.),cfg.get('max_ratio',4.))
    weight=np.clip(1-mu/cfg.get('rare_mean_threshold',.01),0,1)
    cells=(1-weight[None,:])*cells*ratio[None,:]+weight[None,:]*np.maximum(0,cells+delta[None,:])
    if cfg.get('unknown_direct') and direct is not None:
        cells[:,direct]=np.log1p(np.expm1(log[index,direct].toarray().ravel())*cfg['unknown_count_knockdown'])
    return sparse.csr_matrix(np.expm1(np.minimum(cells,20))*(total[index,None]/1e4))


def wait_for_checkers():
    # Cooperatively yield the single GPU between short per-request solves.
    # A checker can start within a solve; overlap is bounded to that request.
    start=time.time()
    while True:
        text=subprocess.check_output(['ps','-eo','args='],text=True)
        active=False
        for line in text.splitlines():
            words=line.strip().split(None,2)
            if len(words)>=2 and Path(words[0]).name.startswith('python'):
                active |= words[1].startswith('/tmp/vcz-check-') and words[1].endswith('/package/predict.py')
        if not active:return time.time()-start
        time.sleep(2)


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    top=R/'unseen_mean_calibration_preparation';top.mkdir(exist_ok=False)
    files=['pilot_unseen_mean_calibration.py','count_mean_calibration_gpu.py','calibration_transport.py']
    excluded=set(json.loads((R/'matched_q3_targets.json').read_text()))
    spec={'utc_time':now(),'seed':20261021,'source_sha256':{n:file_hash(R/n) for n in files},
          'hypothesis':'Population mean calibration improves realized unseen-target count responses from the fixed GO plus semantic ridge prior, rather than benefiting only known-target transfer.',
          'data':'Four C56 source views, with the existing80audit targets excluded from all response banks, GO donors, bases and supervised fits. Select64hash-ranked targets from the semantic training-internal validation split, common to all allowed source banks. Reconstruct nested validation predictions from the target-excluded GO graph and validation-only ridge coefficients. A separate full4source C60 view uses its corresponding nested semantic validation; it is not a held80audit.',
          'model':'Use active dependency-weighted validation coefficients if the inherited source rule selected them; otherwise the original selected ridge. Original semantic validation targets remain excluded from GO donors and coefficient/basis fitting. Source-query truth is its frequency-adjusted source delta. Source-query baseline is2048archived basal controls with200seeded cells/request. Same fixed40step population and sampled-basal calibration controls, direct counts/zeros preserved. Unknown direct knockdown is unchanged; exclude direct coordinate from all response metrics.',
          'advance_rule':'For each variant independently, macro source-query cosine > original+.002 and relative vectorMSE <.99. Population-specific claim also requires >sampled+.001. No outer official candidate before source rules, generic implementation and relocated prototypes. If gate is later used for matched80, only its excluded80source view is allowed.',
          'replay':'Selected64 full-gene nested-validation response errors must reproduce the stored original/weighted errors within1e-4*max(1,error); the source target vocabularies and graph donor columns must exclude every audit/validation target as appropriate.',
          'limitations':'Adaptive reused source validation and model-selection coefficients. Inner-query context is represented in source semantic training on other targets; this tests target transfer and count realization, not strict context transfer. The outer context and80audit responses remain absent. Activation is a fixed diagnostic rule, not newly learned biological context gating.40step solvers need not converge.',
          'resources':'OneH100,oneCPUthread; cooperate with active relocated checkers before each request. No additional official scorer lane.'}
    sp=top/'specification.json';sp.write_text(json.dumps(spec,indent=2)+'\n')
    for n in files:shutil.copyfile(R/n,top/n)
    for c in ['k562','jurkat','hct116','hek293t','full_training']:
        start=time.time();out=top/c;out.mkdir()
        row={'candidate_id':'P-unseen-mean-calibration','parent_candidate_id':'C56-mixed-frequency-dependency' if c!='full_training' else 'C60-joint-angular-covariance',
             'kind':'source_count_mean_calibration','holdout_context':c,'status':'failed','score':None,'seed':20261021,'hypothesis':spec['hypothesis'],
             'source_snapshot_sha256':spec['source_sha256'][files[0]],'specification_sha256':file_hash(sp)}
        try:
            root=R/'candidates/C60-joint-angular-covariance' if c=='full_training' else R/'runs/C56-mixed-frequency-dependency'/c
            pkg=root/'package';training=root/'semantic_ridge_training';dep=root/'dependency_weight_training'
            meta=json.loads((pkg/'table.json').read_text());cfg=json.loads((pkg/'config.json').read_text())
            sources=json.loads((pkg/'mixture.json').read_text())['sources']
            view=np.load(training/'validation_views.npz');valid=view['validation'].astype(bool)
            targets=view['targets'].astype(str);table_rows=view['table_rows'];valid_rows=np.flatnonzero(valid)
            target_position={t:i for i,t in enumerate(targets)}
            valid_position={targets[i]:j for j,i in enumerate(valid_rows)}
            common=set.intersection(*(set(s['targets']) for s in sources))
            if c!='full_training':
                assert not excluded.intersection(meta['targets'])
                assert excluded==set(meta['excluded_targets'])
                assert all(not excluded.intersection(s['targets']) for s in sources)
            selected=sorted((t for t in targets[valid] if t in common),key=lambda t:hashlib.sha256(('unseen-mean-calibration:'+t).encode()).hexdigest())[:64]
            assert len(selected)==64
            vi=np.array([valid_position[t] for t in selected]);ti=np.array([target_position[t] for t in selected])
            graph=sparse.load_npz(training/'validation_GO_graph.npz').tocsr()
            forbidden=set(targets[valid])
            donor_columns=np.unique(graph.indices)
            assert not forbidden.intersection(meta['targets'][i] for i in donor_columns)
            bank=np.load(pkg/'delta.npy',mmap_mode='r')
            subset=graph[ti].astype(np.float32)
            donors=np.unique(subset.indices)
            go=np.asarray(subset[:,donors]@np.asarray(bank[donors],np.float32),np.float64)
            basis=np.load(training/'validation_basis.npy')
            stats=np.load(training/'validation_statistics.npz')
            smeta=json.loads((pkg/'semantic_ridge.json').read_text())
            dmeta=json.loads((pkg/'dependency_weighting.json').read_text())
            fit=np.load(dep/'validation_fit.npz')
            assert np.array_equal(fit['targets'].astype(str),targets[valid])
            if dmeta['active']:
                x=(view['features'][ti].astype(np.float64)-stats['feature_mean'])/stats['feature_scale']
                residual=(x*fit['feature_multiplier'])@fit['coefficients']+stats['label_mean']
                expected=fit['weighted'][vi]
            else:
                residual=view['residual_'+str(smeta['ridge'])][vi].astype(np.float64)
                expected=fit['original'][vi]
            predicted=go+residual@basis.astype(np.float64)
            truth_pooled=np.array(bank[table_rows[ti]],np.float64)
            gi={g:i for i,g in enumerate(meta['genes'])}
            for i,t in enumerate(selected):
                if t in gi:predicted[i,gi[t]]=0;truth_pooled[i,gi[t]]=0
            errors=np.sum((predicted-truth_pooled)**2,axis=1)
            replay_error=float(np.max(abs(errors-expected)/np.maximum(1,expected)))
            assert replay_error<1e-4,replay_error
            records=[];wait_seconds=0.;source_hashes={}
            for source in sources:
                context=source['context'];assert c=='full_training' or context!=c
                basal=ad.read_h5ad(R/'qc_covariance_preparation/control_cache'/f'{context}.h5ad')
                log,total,mu=normalized(basal.X)
                cols=np.array([gi.get(str(g),-1) for g in basal.var_names]);known=cols>=0
                sgi={g:i for i,g in enumerate(source['genes'])};sti={t:i for i,t in enumerate(source['targets'])}
                qc=np.array([i for i,g in enumerate(basal.var_names) if g in sgi]);sc=np.array([sgi[basal.var_names[i]] for i in qc])
                truthbank=np.load(pkg/source['delta_file'],mmap_mode='r');source_hashes[context]=file_hash(pkg/source['delta_file'])
                for i,t in enumerate(selected):
                    wait_seconds+=wait_for_checkers()
                    delta=np.zeros(basal.n_vars,np.float32);delta[known]=predicted[i,cols[known]].astype(np.float32)
                    direct=basal.var_names.get_loc(t) if t in basal.var_names else None
                    seed=int(hashlib.sha256(('unseen-mean-cells:'+context+':'+t).encode()).hexdigest()[:8],16)
                    index=np.random.default_rng(seed).choice(basal.n_obs,200,replace=basal.n_obs<200)
                    counts=unknown_transport(log,total,mu,delta,index,cfg,direct)
                    sample_mu=np.asarray(log[index].mean(0)).ravel()
                    methods={'old':counts};diagnostics={}
                    for name,anchor in [('population',mu),('sampled',sample_mu)]:
                        methods[name],diagnostics[name]=calibrate(counts,np.maximum(anchor+delta,0),direct)
                    keep=qc!=direct if direct is not None else np.ones(len(qc),bool)
                    truth=np.array(truthbank[sti[t],sc],np.float64)[keep]
                    tn=float(np.linalg.norm(truth))
                    result={'source_query':context,'target':t,'seed':seed,'diagnostics':diagnostics,'truth_squared_norm':tn*tn}
                    for name,x in methods.items():
                        assert np.array_equal(x.indptr,counts.indptr) and np.array_equal(x.indices,counts.indices)
                        if direct is not None:assert (x[:,direct]-counts[:,direct]).nnz==0
                        response=(mean_log(x)-mu)[qc][keep]
                        result[name]={'squared_error':float(np.sum((response-truth)**2)),
                                      'cosine':float(np.dot(response,truth)/max(np.linalg.norm(response)*tn,1e-12)),
                                      'predicted_squared_norm':float(np.sum(response**2))}
                    records.append(result)
                    if (i+1)%16==0:print(c,context,i+1,'of64',flush=True)
                del basal,log,truthbank
            groups=[]
            for source in sources:
                rows=[d for d in records if d['source_query']==source['context']]
                den=sum(d['old']['squared_error'] for d in rows)
                groups.append({'query':source['context'],'metrics':{m:{'cosine':float(np.mean([d[m]['cosine'] for d in rows])),
                               'relative_MSE':sum(d[m]['squared_error'] for d in rows)/max(den,1e-12)} for m in ['old','population','sampled']}})
            metrics={m:{'validation_cosine':float(np.mean([g['metrics'][m]['cosine'] for g in groups])),
                        'validation_relative_MSE':float(np.mean([g['metrics'][m]['relative_MSE'] for g in groups]))} for m in ['old','population','sampled']}
            passes={m:metrics[m]['validation_cosine']>metrics['old']['validation_cosine']+.002 and metrics[m]['validation_relative_MSE']<.99 for m in ['population','sampled']}
            summary={'source_contexts':[s['context'] for s in sources],'targets':selected,'metrics':metrics,'groups':groups,'passes_rule':passes,
                     'population_exceeds_sampled_margin':metrics['population']['validation_cosine']>metrics['sampled']['validation_cosine']+.001,
                     'audit_excluded_targets':len(excluded) if c!='full_training' else 0,
                     'nested_validation_error_max_relative_replay':replay_error,'dependency_extension_active':dmeta['active'],
                     'source_delta_sha256':source_hashes,'iterations':{'total':len(records)*2,'converged':sum(d['diagnostics'][m].get('success',False) for d in records for m in ['population','sampled'])},
                     'seconds':time.time()-start,'waiting_for_GPU_checkers_seconds':wait_seconds}
            (out/'per_target.json').write_text(json.dumps(clean_json(records))+'\n')
            (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            row.update(status='ok',summary=summary,validation_metrics=metrics,decision='requires generic composition' if any(passes.values()) else 'do not advance')
            print(c,json.dumps(metrics),'passes',passes,flush=True)
        except Exception as exc:
            (out/'failure.log').write_text(traceback.format_exc());row['failure_reason']=str(exc)
            print(c,'failed',str(exc),flush=True)
        row.update(utc_time=now(),runtime_seconds=time.time()-start,log_path=str(out/'summary.json'))
        append(row);(out/'recorded.json').write_text(json.dumps(clean_json(row),indent=2)+'\n')


if __name__=='__main__':main()
