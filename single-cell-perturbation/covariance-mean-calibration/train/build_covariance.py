"""Fit a source-only response-program covariance transport and package its weights."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
from covariance_fit import fit,power

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True)
    ap.add_argument('--reuse-pilot',type=Path);a=ap.parse_args();started=time.time()
    training=a.package.parent/'covariance_training'
    if a.reuse_pilot:
        # Preparation only: verify source banks before reusing an exact fit.
        from covariance_fit import file_hash
        result=json.loads((a.reuse_pilot/'pilot.json').read_text())
        meta=json.loads((a.package/'mixture.json').read_text())
        assert [s['context'] for s in meta['sources']]==result['source_contexts']
        assert all(file_hash(a.package/s['delta_file'])==result['source_delta_sha256'][s['context']] for s in meta['sources'])
        assert all((a.reuse_pilot/f"basal_factor_{s['context']}.npz").exists() for s in meta['sources'])
        shutil.copytree(a.reuse_pilot,training)
    else:result=fit(a.package,training)
    method=result['methods']['full_covariance']
    alternative=min(result['methods'][m]['validation_relative_mse'] for m in ['diagonal_variance','isotropic_variance'])
    accepted=method['validation_relative_mse']<min(.999,alternative-.001)
    alpha=method['alpha'] if accepted else 0.
    basis=np.load(training/'basis.npy');genes=result['genes'];rank=basis.shape[1]
    np.save(a.package/'covariance_basis.npy',basis)
    meta=json.loads((a.package/'mixture.json').read_text());sources=[]
    for i,s in enumerate(meta['sources']):
        factor_file=f'covariance_source_{i}_factor.npz'
        shutil.copyfile(training/f"basal_factor_{s['context']}.npz",a.package/factor_file)
        sources.append({'context':s['context'],'factor_file':factor_file})
    output={'alpha':alpha,'accepted':accepted,'rank':rank,'genes':genes,'sources':sources,'seed':20261021,
        'ridge_trace_fraction':.1,'max_basal_cells':2048,'minimum_basal_cells':16,'minimum_shared_genes':128,
        'basis_uses_inner_training_targets_only':True,'source_only_training_mse':method['training_relative_mse'],
        'source_only_validation_mse':method['validation_relative_mse'],'best_variance_control_validation_mse':alternative,
        'acceptance_rule':'Full covariance validation MSE must beat no correction and both variance controls by at least 0.001.',
        'method':'Downstream response coordinates whitened by source covariance and recolored by within-batch query basal covariance; direct target preserved; unprojected response residual retained.',
        'limitations':'The response basis is restricted and orthonormalized on shared query genes. Source covariance uses learned rank-256 gene factors plus residual diagonal variance; approximation error and finite-cell technical variability need not represent causal regulation.',
        'seconds':time.time()-started}
    (a.package/'covariance.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ['genes','sources']}),flush=True)

if __name__=='__main__':main()
