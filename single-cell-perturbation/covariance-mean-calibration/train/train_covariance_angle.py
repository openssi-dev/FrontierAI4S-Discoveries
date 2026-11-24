"""Source-validated target-balanced covariance calibration with shuffled controls."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,json,hashlib,shutil,time
from pathlib import Path
import numpy as np,torch
from scipy.optimize import minimize_scalar
from covariance_angle_controls import prepare_moments

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True);a=ap.parse_args();pkg=a.package;root=pkg.parent;out=root/'covariance_angle_training';out.mkdir(exist_ok=True);start=time.time();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.reset_peak_memory_stats()
    old_meta=json.loads((pkg/'covariance.json').read_text());assert 'angular_objective' not in old_meta
    selection=json.loads((root/'joint_context_selection.json').read_text());old=selection['alpha'];beta=selection['beta'];before=digest(pkg/'covariance.json');shutil.copyfile(pkg/'covariance.json',out/'original_covariance.json');shutil.copyfile(root/'joint_context_selection.json',out/'original_joint_context_selection.json')
    moments,valid,targets,perms,prior,check=prepare_moments(pkg,root/'covariance_training',beta,old);z=np.load(root/'joint_context_training/sufficient_statistics.npz');ix=np.flatnonzero(z['beta']==0.);assert len(ix)==1 and np.array_equal(valid,z['validation']);den=z['views'][ix[0],:,:,0]
    methods={};saved={'targets':np.array(targets),'validation':valid,'baseline':den,**perms};optimizers={}
    for name,m in moments.items():
        b2,ba,a2,by,ay,y2=[m[:,:,i] for i in range(6)]
        def cosine(alpha,mask):
            g=alpha-old;n=np.maximum(b2+2*g*ba+g*g*a2,0);return float(np.mean(((by+g*ay)/np.maximum(np.sqrt(n*np.maximum(y2,0)),1e-12))[:,mask]))
        def mse(alpha,mask):
            g=alpha-old;return float(np.mean((b2+2*g*ba+g*g*a2-2*by-2*g*ay+y2)[:,mask].sum(1)/den[:,mask].sum(1)))
        def objective(alpha):return -cosine(alpha,~valid)+.001*(alpha-old)**2
        grid=np.linspace(0,1,41);i=int(np.argmin([objective(v) for v in grid]));opt=minimize_scalar(objective,bounds=(grid[max(0,i-1)],grid[min(40,i+1)]),method='bounded',options={'xatol':1e-8});alpha=min([old,0.,1.,float(grid[i]),float(opt.x)],key=objective)
        methods[name]={'alpha':alpha,'training_cosine':cosine(alpha,~valid),'validation_cosine':cosine(alpha,valid),'training_relative_MSE':mse(alpha,~valid),'validation_relative_MSE':mse(alpha,valid)}
        saved[name+'_moments']=m;saved[name+'_training_curve']=np.array([objective(v) for v in grid]);optimizers[name]={k:float(v) if isinstance(v,(float,np.floating)) else int(v) if isinstance(v,(int,np.integer)) else str(v) for k,v in dict(opt).items()}
        if name=='full':old_cos=cosine(old,valid);old_mse=mse(old,valid)
    full=methods['full'];best=max(v['validation_cosine'] for k,v in methods.items() if k!='full');active=bool(old_meta['accepted'] and full['validation_cosine']>old_cos+.002 and full['validation_relative_MSE']<1.05*old_mse and full['validation_cosine']>best+.001)
    report={'active':active,'old_alpha':old,'new_alpha':full['alpha'] if active else old,'proposed_alpha':full['alpha'],'beta_unchanged':beta,'old_validation_cosine':old_cos,'old_validation_relative_MSE':old_mse,'methods':methods,'source_contexts':prior['source_contexts'],'source_delta_sha256':prior['source_delta_sha256'],'seed':20261021,
        'acceptance_rule':'Existing covariance-versus-variance test must pass; full validation downstream cosine improves original by>.002, exceeds each refitted matched-target shuffle by>.001, and response-vector relativeMSE remains below1.05 times original. Otherwise exact original covariance metadata is retained.',
        'objective':'Mean source-query and training-target downstream cosine minus.001*(alpha-original_alpha)^2; alpha in[0,1], availability beta and response basis fixed. Three seeded target permutations match split, gene availability, basal expression and original predicted strength.',
        'limitations':'Adaptive source validation, not independent context evidence. Inner source query training targets calibrate one coefficient; outer context excluded in LOCO. Boundary selections and weak-response noise require outer verification.',
        'analytic_error_max_relative':check,'old_covariance_metadata_sha256':before,'seconds':time.time()-start,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
    if active:
        meta=dict(old_meta);meta.update(alpha=full['alpha'],angular_objective=report['objective'],angular_acceptance_rule=report['acceptance_rule'],original_joint_alpha=old,source_only_training_mse=full['training_relative_MSE'],source_only_validation_mse=full['validation_relative_MSE'],source_only_validation_cosine=full['validation_cosine'])
        (pkg/'covariance.json').write_text(json.dumps(meta,indent=2)+'\n')
        selection.update(selected_mechanism='joint-angular',alpha=full['alpha'],original_joint_alpha=old,validation_relative_mse=full['validation_relative_MSE'],validation_cosine=full['validation_cosine']);(root/'joint_context_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    else:assert digest(pkg/'covariance.json')==before
    np.savez_compressed(out/'moments_and_curves.npz',**saved);(out/'optimizers.json').write_text(json.dumps(optimizers,indent=2)+'\n');(pkg/'covariance_angle.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
