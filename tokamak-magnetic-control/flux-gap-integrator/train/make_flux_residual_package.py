"""Export the jointly trained nonlinear field correction on the fast flux controller."""
import argparse,json,shutil
from pathlib import Path
import numpy as np

r=Path('/workspace/research');p=argparse.ArgumentParser();p.add_argument('--out',default=str(r/'candidates/r044-flux-residual'))
p.add_argument('--training',default=str(r/'train-r044-flux-residual'));a=p.parse_args()
base=r/'candidates/r040-native-protocol';out=Path(a.out)
training=Path(a.training);report=json.loads((training/'report.json').read_text())
if report['selected_update']==0:raise ValueError('Validation selected no correction')
if out.exists():raise ValueError('Use a fresh candidate path')
shutil.copytree(base,out,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(training/'flux-residual.npz',out/'flux-residual.npz')
shutil.copy2(Path(__file__).with_name('flux_residual_runtime.py'),out/'flux_residual_runtime.py')
src=(out/'flux_runtime.py').read_text().replace('from pathlib import Path','from pathlib import Path\nfrom flux_residual_runtime import FluxResidual')
src=src.replace('        self.reset()',"        self.residual=FluxResidual(Path(path).with_name('flux-residual.npz'))\n        self.reset()",1)
src=src.replace('    def reset(self):','    def reset(self):\n        self.residual.reset()')
src=src.replace('        coeff=self.native_coeff',
'''        coeff=self.native_coeff.copy()
        coeff[:-1]+=self.residual(self.native_coeff,points)
        self.corrected_coeff=coeff''')
(out/'flux_runtime.py').write_text(src)
count=sum(np.load(f)[k].size for f in out.glob('*.npz') for k in np.load(f).files)
assert count<1_000_000
prov=json.loads((out/'provenance.json').read_text());prov.update(experiment=out.name,base_implementation=str(base),
    residual_training=str(training),residual_source_control_steps=report['source_control_steps'],
    residual_updates=report['updates'],residual_selected_update=report['selected_update'],
    residual_training_wall_s=report['wall_s'],residual_validation=report['bycase'],stored_numeric_values=count,
    residual_critical_point_loss=report.get('critical_loss',False),
    publication_status='candidate; filtered observer/export audit and nonlinear replay pending')
(out/'provenance.json').write_text(json.dumps(prov,indent=2))
with (out/'README.md').open('a') as f:
    f.write(f'\nA single 134–64–64–128 tanh network corrects the field coefficients, conditioned on the same magnetic representation and target geometry. It is trained jointly on {report["source_control_steps"]:,} nonlinear source steps from all seven cases plus eight feasible static anchors, with diagnostic corruption and whole-plant-seed validation. Its bounded correction is filtered over 20 ms at full 2 kHz; the fast centroid is exactly inherited. Stored numeric values: {count}. No scoring-time learning. Fit: {report["updates"]} updates, selected {report["selected_update"]}, {report["wall_s"]:.2f} s. Closed-loop evidence is pending.\n')
print(out,count)
