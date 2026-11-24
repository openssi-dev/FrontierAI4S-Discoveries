"""Formula-free public spectrum features and deterministic molecular descriptors."""
import hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
MAX_PEAKS=64
FP_SIZE=6144
ION_MASS={'[M+H]+':1.007276466621,'[M+Na]+':22.989218}
MORGAN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096)
RDK=rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)

def molecule_features(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: return np.zeros(FP_SIZE//8,np.uint8),0.0
    fp=np.concatenate([MORGAN.GetFingerprintAsNumPy(mol),RDK.GetFingerprintAsNumPy(mol)])
    return np.packbits(fp),float(rdMolDescriptors.CalcExactMolWt(mol))

def spectrum_features(row,max_peaks=MAX_PEAKS):
    mz=np.asarray(row['mzs'],np.float32); inten=np.asarray(row['intensities'],np.float32)
    valid=(mz>0)&(inten>0)&np.isfinite(mz)&np.isfinite(inten)
    mz,inten=mz[valid],inten[valid]
    if len(mz)>max_peaks:
        ix=np.argsort(-inten,kind='stable')[:max_peaks]; mz,inten=mz[ix],inten[ix]
    ix=np.argsort(mz,kind='stable'); mz,inten=mz[ix],inten[ix]
    peaks=np.zeros((max_peaks+1,2),np.float32)
    peaks[0]=[row['precursor_mz'],2.0]
    if len(mz): peaks[1:len(mz)+1]=np.stack([mz,inten/max(float(inten.max()),1e-12)],axis=1)
    energy=row.get('collision_energy')
    meta=np.array([row['precursor_mz'],int(row['adduct']=='[M+Na]+'),{'Orbitrap':0,'QTOF':1}.get(row.get('instrument_type'),2),0 if energy is None else energy,int(energy is None)],np.float32)
    return peaks,meta

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
