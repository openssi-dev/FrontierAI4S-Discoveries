"""Apply the jointly selected solenoid reference reserve to the tested governor correction."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
root=Path('/workspace/research')
ap=argparse.ArgumentParser();ap.add_argument('--base',default=str(root/'candidates/r047-governor-decouple'))
ap.add_argument('--out',default=str(root/'candidates/r056-solenoid-authority'));a=ap.parse_args();base=Path(a.base);out=Path(a.out)
training=root/'train-r056-solenoid-reserve';report=json.loads((training/'report.json').read_text())
if out.exists():raise ValueError('Use a fresh package path')
shutil.copytree(base,out,ignore=shutil.ignore_patterns('__pycache__'));shutil.copy2(training/'solenoid-reserve.npz',out/'solenoid-reserve.npz')
p=out/'policy.py';src=p.read_text();marker='        self.Lc = self.L[:N_CTRL, :N_CTRL]'
replacement="""        reserve=float(np.load(HERE / 'solenoid-reserve.npz')['reserve_a'])
        self.lo[0]=self.lim[0,0]+reserve
        self.hi[0]=self.lim[0,1]-reserve
"""+marker
assert marker in src;src=src.replace(marker,replacement);p.write_text(src)
count=sum(np.load(f)[k].size for f in out.glob('*.npz') for k in np.load(f).files)
provenance=json.loads((out/'provenance.json').read_text());provenance.update(experiment=out.name,base=str(base),
    solenoid_reserve_training=str(training),solenoid_reserve_a=report['reserve_a'],
    solenoid_reserve_source_control_steps=report['source_control_steps'],solenoid_reserve_fit_wall_s=report['fit_wall_s'],
    stored_numeric_values=count,new_controlled_training_steps=0,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
    publication_status='candidate; nonlinear current-authority and coil-limit validation required')
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
with (out/'README.md').open('a') as f:f.write(f'\nThe shared solenoid reference reserve is {report["reserve_a"]:.0f} A, fitted and calibrated from {report["source_control_steps"]:,} archived nonlinear steps across all seven cases. Its internal reference range is ±{55000-report["reserve_a"]:.0f} A; physical coil-current limits remain ±55,000 A. Other coil reference reserves and every voltage limit are unchanged. Training/calibration tail statistics and the fixed engineering allowance rule are recorded in research. This parameter is fixed during episodes; no plant identification or scoring-time learning occurs. Total stored numeric values: {count}. Nonlinear validation pending.\n')
print(out,count,report['reserve_a'])
