"""Known machine Green functions for exact magnetic-field superposition augmentation."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/workspace')
from tokagym import TokamakMagneticEnv

env=TokamakMagneticEnv('mastu_diverted_hold',randomization='none',solver='nonlinear')
eq=env.reference_eq;pr=env.tokamak.probes
probe=np.vstack([pr.greens_psi_coils_floops.T,pr.greens_B_coils_oriented.T])
names=list(env.tokamak.coil_names)
greens=np.asarray(eq._vgreen)
np.savez('/workspace/research/vacuum.npz',probe=probe,psi=greens,coil_names=np.array(names),
         R=np.asarray(eq.R),Z=np.asarray(eq.Z))
print('vacuum operators',probe.shape,greens.shape)
