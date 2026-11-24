"""Source-only accuracy of population and sampled-basal mean calibration."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import json,hashlib,shutil,time,traceback,sys,importlib.util
from pathlib import Path
import anndata as ad,numpy as np,torch
from scipy import sparse
from record import now,file_hash,append,clean_json
from count_mean_calibration_gpu import calibrate
from calibration_transport import normalized,transport
R=Path(__file__).resolve().parent

def mean_log(counts):
    x=sparse.csr_matrix(counts,dtype=np.float64);tot=np.asarray(x.sum(1)).ravel();y=(sparse.diags(1e4/np.maximum(tot,1))@x).tocsr();y.data=np.log1p(y.data);return np.asarray(y.mean(0)).ravel()

def main():
    top=R/'count_mean_calibration_preparation';top.mkdir(exist_ok=False);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    names=['pilot_count_mean_calibration.py','count_mean_calibration_gpu.py','calibration_transport.py'];spec={'created_utc':now(),'seed':20261021,'source_sha256':{n:file_hash(R/n) for n in names},
          'hypothesis':'Calibrating actual normalized count means to the fixed response model improves source-query accuracy by reducing transport distortion and finite-basal-cell sampling noise.',
          'data':'Allowed3source C60 packages in each outer view, plus separately labeled full4source. All outer perturbations and basal inputs excluded from these views. Per innerquery remove that source from SourceMixture before predictions. Source-fitted shared basis/alpha/beta/affinity retain original training-target fits; original covariance validation targets were not fitted. Select64common validation targets by sha256(mean-calibration-pilot:target), without labels. Query uses archived2048basal controls and200seeded requested cells. Source query truth is its frequency-adjusted full-source delta, direct coordinate excluded.',
          'methods':'Original hybrid counts; population calibration targets max(0,basal_population_mean+predicted_delta); sampled-basal control targets max(0,sampled_basal_mean+predicted_delta). Same fixed bounded40step GPUfloat64 solver, ridge.001, multiplier[.25,4], directcounts andzeros fixed. No new fitted parameters. This control separates population-mean alignment from correction of transport/normalization.',
          'advance_rule':'For each variant independently: macro source-query mean cosine > original by.002 and vectorMSE < .99original. Additional population-specific claim requires cosine > sampled-basal control by.001. Passing still requires generic inference composition/prototypes and all4officialfolds; no automatic candidate.',
          'limitations':'Adaptive reused source/target validation and small64target view, not independent context confirmation. Shared coefficients/basis include inner-query training targets, so this is target-disjoint source validation, not strict inner-query exclusion of all fitted state. Counts have200cells; accuracy proxy uses full source pseudobulks, not official cell-eval. All40step solvers may hititerationlimit; report finite-step objective improvements without claiming convergence.'}
    sp=top/'specification.json';sp.write_text(json.dumps(spec,indent=2)+'\n')
    for n in names:shutil.copyfile(R/n,top/n)
    while not (R/'calibration_gpu_probe/summary.json').exists():
        assert not (R/'calibration_gpu_probe/failure.log').exists();time.sleep(3)
    for c in ['k562','jurkat','hct116','hek293t','full_training']:
        start=time.time();out=top/c;out.mkdir();row={'candidate_id':'P-count-mean-calibration','parent_candidate_id':'C60-joint-angular-covariance','kind':'source_count_mean_calibration','holdout_context':c,'status':'failed','score':None,'seed':20261021,'hypothesis':spec['hypothesis'],'source_snapshot_sha256':spec['source_sha256']['pilot_count_mean_calibration.py'],'specification_sha256':file_hash(sp)}
        try:
            pkg=R/'candidates/C60-joint-angular-covariance/package' if c=='full_training' else R/'runs/C60-joint-angular-covariance'/c/'package';cfg=json.loads((pkg/'config.json').read_text());sources=json.loads((pkg/'mixture.json').read_text())['sources'];targets=sorted(set.intersection(*(set(s['targets']) for s in sources)));valid=[t for t in targets if int(hashlib.sha256(('covariance:'+t).encode()).hexdigest()[:8],16)%5==0];selected=sorted(valid,key=lambda t:hashlib.sha256(('mean-calibration-pilot:'+t).encode()).hexdigest())[:64];assert len(selected)==64;sys.path.insert(0,str(pkg));ms=importlib.util.spec_from_file_location('source_mean_calibration_'+c,pkg/'mixture.py');module=importlib.util.module_from_spec(ms);ms.loader.exec_module(module);records=[];source_hashes={}
            for s in sources:
                context=s['context'];assert c=='full_training' or context!=c;basal=ad.read_h5ad(R/'qc_covariance_preparation/control_cache'/f'{context}.h5ad');log,tot,mu=normalized(basal.X);model=module.SourceMixture(pkg,basal.var_names,mu,basal=basal,config=cfg);model.sources=[x for x in model.sources if x['meta']['context']!=context];assert len(model.sources)==len(sources)-1;ti={t:i for i,t in enumerate(s['targets'])};sg={g:i for i,g in enumerate(s['genes'])};qcols=np.array([i for i,g in enumerate(basal.var_names) if g in sg]);scols=np.array([sg[basal.var_names[i]] for i in qcols]);truthbank=np.load(pkg/s['delta_file'],mmap_mode='r');source_hashes[context]=file_hash(pkg/s['delta_file'])
                for k,t in enumerate(selected):
                    delta,weights=model.predict(t);assert all(w['source']!=context for w in weights);seed=int(hashlib.sha256(('mean-calibration-cells:'+context+':'+t).encode()).hexdigest()[:8],16);rng=np.random.default_rng(seed);indices=rng.choice(basal.n_obs,200,replace=basal.n_obs<200);counts=transport(log,tot,mu,delta,indices,cfg);sample_mu=np.asarray(log[indices].mean(0)).ravel();direct=basal.var_names.get_loc(t) if t in basal.var_names else None;truth=np.array(truthbank[ti[t],scols],np.float64);keep=qcols!=direct if direct is not None else np.ones(len(qcols),bool);truth=truth[keep];truth_norm=float(np.linalg.norm(truth));methods={'old':counts};diagnostics={}
                    for name,anchor in [('population',mu),('sampled',sample_mu)]:methods[name],diagnostics[name]=calibrate(counts,np.maximum(anchor+delta,0),direct)
                    result={'source_query':context,'target':t,'seed':seed,'donors':[w['source'] for w in weights],'diagnostics':diagnostics,'truth_squared_norm':truth_norm**2}
                    for name,x in methods.items():
                        assert np.array_equal(x.indptr,counts.indptr) and np.array_equal(x.indices,counts.indices)
                        if direct is not None:assert (x[:,direct]-counts[:,direct]).nnz==0
                        response=(mean_log(x)-mu)[qcols][keep];result[name]={'squared_error':float(np.sum((response-truth)**2)),'cosine':float(np.dot(response,truth)/max(np.linalg.norm(response)*truth_norm,1e-12)),'predicted_squared_norm':float(np.sum(response**2))}
                    records.append(result)
                    if (k+1)%16==0:print(c,context,k+1,'of64',flush=True)
                del model,basal,log,truthbank
            metrics={};groups=[]
            for context in [s['context'] for s in sources]:
                rows=[d for d in records if d['source_query']==context];den=sum(d['old']['squared_error'] for d in rows);groups.append({'query':context,'metrics':{m:{'cosine':float(np.mean([d[m]['cosine'] for d in rows])),'relative_MSE':sum(d[m]['squared_error'] for d in rows)/max(den,1e-12)} for m in ['old','population','sampled']}})
            for m in ['old','population','sampled']:metrics[m]={'validation_cosine':float(np.mean([g['metrics'][m]['cosine'] for g in groups])),'validation_relative_MSE':float(np.mean([g['metrics'][m]['relative_MSE'] for g in groups]))}
            passes={m:metrics[m]['validation_cosine']>metrics['old']['validation_cosine']+.002 and metrics[m]['validation_relative_MSE']<.99 for m in ['population','sampled']};summary={'source_contexts':[s['context'] for s in sources],'targets':selected,'metrics':metrics,'groups':groups,'passes_rule':passes,'population_exceeds_sampled_margin':metrics['population']['validation_cosine']>metrics['sampled']['validation_cosine']+.001,'source_delta_sha256':source_hashes,'iterations':{'total':len(records)*2,'converged':sum(d['diagnostics'][m].get('success',False) for d in records for m in ['population','sampled'])},'seconds':time.time()-start};(out/'per_target.json').write_text(json.dumps(clean_json(records))+'\n');(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');row.update(status='ok',summary=summary,validation_metrics=metrics,decision='requires generic composition' if any(passes.values()) else 'do not advance');print(c,metrics,'passes',passes,flush=True)
        except Exception as exc:(out/'failure.log').write_text(traceback.format_exc());row.update(failure_reason=str(exc));print(c,'failed',str(exc),flush=True)
        row.update(utc_time=now(),runtime_seconds=time.time()-start,log_path=str(out/'summary.json'));append(row);(out/'recorded.json').write_text(json.dumps(clean_json(row),indent=2)+'\n')

if __name__=='__main__':main()
