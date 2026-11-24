"""Build an unpublished gap controller with a shared calibrated shape allowance."""
import json,shutil,subprocess,time
from pathlib import Path
import numpy as np

r=Path('/workspace/research');base=r/'candidates/r097-shape-bounded-gap';out=r/'candidates/r111-shape-aware-gap'
assert not out.exists();fit=json.loads((r/'train-r111-robust-shape-margin/report.json').read_text());assert fit['eligible_for_runtime_candidate']
shutil.copytree(base,out,ignore=shutil.ignore_patterns('__pycache__'));shutil.copy2(r/'train-r111-robust-shape-margin/shape-margin.npz',out/'shape-margin.npz')
src=(out/'native_control.py').read_text()
src=src.replace('self.low,self.high,np.zeros(12)))','self.low,self.high,np.zeros(44)))')
old="        self.native_target=np.empty(38)"
new="""        margin=np.load(Path(__file__).with_name('shape-margin.npz'))
        self.gap_integral_params += [float(margin[k]) for k in ['uncertainty_m','tolerance_m']]
"""+old
assert old in src;src=src.replace(old,new).replace('self.native_gains=np.empty(18)','self.native_gains=np.empty(20)')
old='            for mask in range(4):'
new="""            tangent=np.roll(self.points,-1,axis=0)-np.roll(self.points,1,axis=0)
            normal=np.c_[-tangent[:,1],tangent[:,0]]
            normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
            direction=(self.points-np.array([.95,0.]))/self.r_t[:,None]
            self.shape_cosine=np.abs(np.sum(direction*normal,axis=1))
            self.native_cfg[190:222]=self.shape_cosine
"""+old
assert old in src;src=src.replace(old,new)
src=src.replace('                Q=D.T@D/32','                D=self.shape_cosine[:,None]*D\n                Q=D.T@D/32')
(out/'native_control.py').write_text(src)
src=(out/'control_kernel.c').read_text()
old='''    if(boundary2>p[17]*p[17]) {
        double scale=p[17]/sqrt(boundary2);'''
new='''    double normal_error2=0.;
    for(int i=0;i<32;i++) {
        double normal_error=(target[i]-y[i])*cfg[190+i];
        normal_error2+=normal_error*normal_error;
    }
    /* One fitted allowance for every case. This surrogate margin reduces the
       integral as observed shape approaches tolerance; it is not a guarantee. */
    double budget=fmin(p[17],fmax(0.,p[19]-p[18]-sqrt(normal_error2/32.)));
    if(boundary2>budget*budget) {
        double scale=budget/sqrt(boundary2);'''
assert old in src;src=src.replace(old,new).replace('boundary_gram[4][3].','boundary_gram[4][3],normal_projection[32].')
(out/'control_kernel.c').write_text(src)
subprocess.run(['cc','-O3','-ffp-contract=off','-march=x86-64','-shared','-fPIC',str(out/'control_kernel.c'),'-lm','-o',str(out/'control_kernel.so')],check=True)
count=sum(np.load(p)[k].size for p in out.glob('*.npz') for k in np.load(p).files);assert count<=1_000_000
provenance=json.loads((out/'provenance.json').read_text());provenance.update(experiment=out.name,base=str(base),shape_margin_training=str(r/'train-r111-robust-shape-margin'),shape_uncertainty_m=fit['uncertainty_m'],shape_margin_fitted_parameters=1,shape_margin_source_archived_steps=fit['source_archived_steps'],shape_margin_fit_wall_s=fit['wall_s'],stored_numeric_values=count,new_simulator_steps=0,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),publication_status='Unpublished: exact numerical audit, nonlinear pilot and all-case evaluation required')
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
(out/'README.md').write_text(f'''# Shared shape-aware gap controller candidate

One fixed parameter set serves all seven cases. It retains the r065 magnetic field correction, fast centroid loop and corrected current governor, plus the r078 gap rows and solenoid reserve. Two bounded gap integrators use the r097 common gain and cap.

The integral's permitted normal-boundary displacement is capped at the smaller of 2 mm and the remaining estimated 1 cm shape tolerance. A common {fit['uncertainty_m']*1000:.6f} mm observer allowance is fitted as the worst training-seed 95th percentile, using 69,046 archived steps with whole-seed validation. Target contour normals are computed from observed target points; there is no case or seed dispatcher and no online learning. Empirical coverage and local model constraints do not guarantee nonlinear tolerance compliance.

{count} stored numeric array entries. NumPy and bundled C inference; no PyTorch or compiler needed at runtime. This package is unpublished pending validation. Full provenance is in provenance.json.
''')
print(json.dumps(dict(package=str(out),numeric_values=count,uncertainty_m=fit['uncertainty_m'])))
