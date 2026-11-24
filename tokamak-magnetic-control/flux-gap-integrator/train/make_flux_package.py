"""Package one learned flux observer with the shared virtual-circuit controller."""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--training',required=True);p.add_argument('--out',required=True)
    p.add_argument('--compact',action='store_true')
    a=p.parse_args();out=Path(a.out);training=Path(a.training)
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    base=Path('/workspace/research/candidates/r001');lab=Path(__file__).parent
    for name in ['infer.sh','model.npz','params.json']:
        shutil.copy2(base/name,out/name)
    for name in ['flux_runtime.py','flux_geometry.py']:
        shutil.copy2(lab/name,out/name)
    if a.compact:
        shutil.copy2(lab/'compact_flux.py',out/'compact_flux.py')
        rt=(out/'flux_runtime.py').read_text()
        rt=rt.replace('from flux_geometry import FastGeometry','from compact_flux import CompactGeometry')
        rt=rt.replace('self.geometry=FastGeometry()','self.geometry=CompactGeometry(self.basis,self.pm)')
        rt=rt.replace('        psi=(self.pm+coeff[:-1].astype(np.float32)@self.basis).reshape(65,65)\n','')
        rt=rt.replace('self.geometry(psi,points,xpoints)','self.geometry(coeff[:-1],points,xpoints)')
        (out/'flux_runtime.py').write_text(rt)
    shutil.copy2(training/'flux-model.npz',out/'flux-model.npz')
    src=(base/'policy.py').read_text()
    start=src.index('class Estimator:');end=src.index('class Controller:')
    src=src[:start]+'from flux_runtime import FluxEstimator\n\n\n'+src[end:]
    src=src.replace('self.est = Estimator(HERE / "estimator.npz")','self.est = FluxEstimator(HERE / "flux-model.npz")')
    start=src.index('        est = self.est\n');end=src.index('        th, r_t = polar(pts)',start)
    src=src[:start]+'        self.points = pts.copy()\n        self.xpoints = xp.copy()\n'+src[end:]
    start=src.index('        mu_y = g["mu_y"]');end=src.index('        J = self.ref["J"]',start)
    src=src[:start]+src[end:]
    start=src.index('        xs = (obs[self.keep_idx]');end=src.index('        e = np.clip',start)
    src=src[:start]+'        y = self.est.predict(obs, self.points, self.xpoints)\n'+src[end:]
    (out/'policy.py').write_text(src)
    report=json.loads((training/'report.json').read_text())
    count=sum(np.load(f)[k].size for f in out.glob('*.npz') for k in np.load(f).files)
    if count>1_000_000:raise ValueError(f'Parameter/storage budget exceeded: {count}')
    prov=dict(experiment=out.name,training=str(training),source_control_steps=report['source_control_steps'],
              field_frames=report['train'],validation_frames=report['validation'],
              validation_seeds=report['validation_seeds'],selected=report['selected'],
              augmentation=report['augmentation'],training_wall_s=report['wall_s'],
              stored_numeric_values=count,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              publication_status='candidate; nonlinear replay pending',compact_projection_decoder=a.compact)
    (out/'provenance.json').write_text(json.dumps(prov,indent=2))
    (out/'README.md').write_text(
        '# Shared physical flux observer and magnetic controller\n\n'
        'A single fixed Gaussian linear model reconstructs Ip-normalized magnetic flux and plasma '
        'current centroid from raw magnetics and coil currents. Its PCA representation and regression '
        'are fitted jointly on all seven tasks, with whole plant seeds held out. Exact vacuum-field '
        'superposition augmentation constrains coil/passive responses. A NumPy finite-difference '
        'decoder extracts the boundary and X-points. The inherited shared virtual-circuit, current '
        'and vertical feedback laws command the twelve coil voltages.\n\n'
        f'Stored numeric values, including physical matrices: {count}. No PyTorch, case ID, seed input '
        'or learning at inference. Dead-channel covariance conditioning and controller integrators '
        'are episode-local state, reset each episode. Nonlinear validation pending.\n')
    print(json.dumps(prov))


if __name__=='__main__':main()
