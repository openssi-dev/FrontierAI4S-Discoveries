"""Add explicit gap feedback to the shared governor/field controller."""
import argparse,json,shutil,subprocess,time
from pathlib import Path
import numpy as np

r=Path('/workspace/research')
ap=argparse.ArgumentParser();ap.add_argument('--base',default=str(r/'candidates/r047-governor-decouple'))
ap.add_argument('--out',default=str(r/'candidates/r069-explicit-gaps'));args=ap.parse_args()
base=Path(args.base);out=Path(args.out)
training=r/'gap-observer-analysis';report=json.loads((training/'report.json').read_text());assert not out.exists()
shutil.copytree(base,out,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(training/'gap-targets.npz',out/'gap-targets.npz')
shutil.copy2(Path(__file__).with_name('gap_runtime.py'),out/'gap_runtime.py')
shutil.copy2(Path(__file__).with_name('gap_compact_flux.py'),out/'native_compact_flux.py')
for name in ['compact_kernel.c','compact_kernel.so']:
    shutil.copy2(r/'candidates/r059-ray-roots'/name,out/name)
src=(out/'flux_runtime.py').read_text().replace('from pathlib import Path','from pathlib import Path\nfrom gap_runtime import GapDescriptor,GapObserver')
src=src.replace('        self.reset()',"        self.gap_observer=GapObserver(self.basis,self.pm,GapDescriptor(Path(path).with_name('gap-targets.npz')))\n        self.reset()",1)
src=src.replace('    def reset(self):','    def reset(self):\n        self.gap_observer.reset()')
src=src.replace('result=np.empty(37);result[:36]=geometry;result[36]=coeff[-1]',
    'result=np.empty(39);result[:36]=geometry;result[38]=coeff[-1]\n        result[36:38]=self.gap_observer(coeff[:-1],points,decoded,self.geometry.last_level)')
(out/'flux_runtime.py').write_text(src)
src=(out/'policy.py').read_text()
src=src.replace(' or p.get("w_gap", 0.0) != 0.0','').replace('filt = filt_z = 1 and w_gap = 0','filt = filt_z = 1')
src=src.replace('np.vstack([Jk, J[NA:NA + 4]])','np.vstack([Jk, J[NA:NA + 4], J[NA+4:NA+6]])')
src=src.replace('        self.A_all =','        self.gap_t=self.est.gap_observer.descriptor(self.points)[:2]\n        self.A_all =')
src=src.replace('np.full(2, p["w_x"] / 32 if oku else 0.0)])','np.full(2, p["w_x"] / 32 if oku else 0.0), np.full(2,p["w_gap"]/32)])')
(out/'policy.py').write_text(src)
src=(out/'native_control.py').read_text().replace('np.empty(36)','np.empty(38)').replace('(4,11,36)','(4,11,38)')
src=src.replace('self.native_target[32:]=self.xt','self.native_target[32:36]=self.xt\n            self.native_target[36:38]=self.gap_t')
(out/'native_control.py').write_text(src)
src=(out/'control_kernel.c').read_text().replace('b[36]','b[38]').replace('mask*11*36','mask*11*38').replace('j<36','j<38').replace('K[i*36+j]','K[i*38+j]').replace('y[36]','y[38]')
src=src.replace('    const double *K=allk+', '    for(int i=36;i<38;i++) b[i]=clip(target[i]-y[i],-p[10],p[10]);\n    const double *K=allk+')
(out/'control_kernel.c').write_text(src)
subprocess.run(['cc','-O3','-march=x86-64','-shared','-fPIC',str(out/'control_kernel.c'),'-lm','-o',str(out/'control_kernel.so')],check=True)
params=json.loads((out/'params.json').read_text());params['w_gap']=4.;(out/'params.json').write_text(json.dumps(params,indent=2))
count=sum(np.load(f)[k].size for f in out.glob('*.npz') for k in np.load(f).files);assert count<1_000_000
prov=json.loads((out/'provenance.json').read_text());prov.update(experiment=out.name,base=str(base),gap_training=str(training),
 gap_source_steps=report['source_control_steps'],gap_fit_wall_s=report['wall_s'],gap_validation=report['bycase'],
 gap_target_map_rank=report['target_map_rank'],gap_target_map_validation_max_error=report['target_map_validation_max_error'],
 gap_weight=4.,new_simulator_steps=0,stored_numeric_values=count,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
 publication_status='candidate; numeric geometry/control/reset audit and nonlinear replay required')
(out/'provenance.json').write_text(json.dumps(prov,indent=2))
with (out/'README.md').open('a') as f:
 f.write(f'\nTwo explicit inner/outer separatrix gap errors join the common virtual-circuit solve, each with weight4/32. A single jointly fitted map from64target boundary coordinates to two gap radii and the magnetic-axis measurement height serves every case, without case IDs or timing. It was fitted on56,100archived nonlinear steps with whole-plant validation16/20/24; the maximum held-out target-descriptor error is{report["target_map_validation_max_error"]:.3g}m. Gap measurements use the reconstructed flux line at the nearest grid height and the same critical-point boundary level. The Gaussian field/centroid model and governor remain shared; no simulator field enters inference. Stored numeric entries{count:,}. Offline fit/audit wall{report["wall_s"]:.2f}s, zero new controlled steps.\n')
print(out,count)
