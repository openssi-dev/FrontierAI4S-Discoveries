"""Candidate graph-fragment match summaries; no query formula or learned constants."""
import time
import numpy as np
from rdkit import Chem
from ms_pred.magma.fragmentation import FragmentEngine
ION={'[M+H]+':1.007276466621,'[M+Na]+':22.989218}
CHANNELS=[(depth,shift,score) for depth in [1,2] for shift in [0,1,6] for score in [2,4,100]]
def generate(smiles):
 start=time.monotonic();mol=Chem.MolFromSmiles(smiles)
 if mol is None or not 3<=mol.GetNumHeavyAtoms()<=90:return None,dict(seconds=time.monotonic()-start,available=False)
 engine=FragmentEngine(smiles,max_tree_depth=2,max_broken_bonds=6);engine.generate_fragments();ids,_,shifts,masses,scores=engine.get_frag_masses();depth=np.array([engine.frag_to_entry[k]['tree_depth'] for k in ids]);shifts=np.abs(shifts-6)
 values=[np.unique(masses[(depth>0)&(depth<=d)&(shifts<=h)&(scores<=s)].astype(np.float64)) for d,h,s in CHANNELS]
 return values,dict(seconds=time.monotonic()-start,available=True,atoms=engine.natoms,nodes=len(engine.frag_to_entry)-1,full_unique_masses=len(values[-1]))
def encode(query,channels):
 mz=np.asarray(query['mzs'],np.float64);intensity=np.asarray(query['intensities'],np.float64);keep=(intensity>0)&(mz>0)&(mz<query['precursor_mz']-1);mz=mz[keep];intensity=intensity[keep];names=[];features=[]
 # Use at most64strongest observed peaks, stable original m/z order in ties.
 if len(mz)>64:
  ix=np.argsort(-intensity,kind='stable')[:64];mz=mz[ix];intensity=intensity[ix]
 if not len(mz) or channels is None:return np.zeros(90,np.float32),False,None
 weights=[np.ones(len(mz)),np.sqrt(intensity),intensity];weights=[v/v.sum() for v in weights];tolerance=np.maximum(.005,mz*1e-5);all_match=None
 for channel,values in zip(CHANNELS,channels):
  ions=values+ION[query['adduct']]
  if len(ions):
   positions=np.searchsorted(ions,mz);error=np.minimum(np.abs(mz-ions[np.maximum(positions-1,0)]),np.abs(mz-ions[np.minimum(positions,len(ions)-1)]));match=error<=tolerance
  else:match=np.zeros(len(mz),bool)
  for wn,w in zip(['uniform','sqrt','intensity'],weights):features.append(float(w[match].sum()));names.append(str(channel)+'/'+wn)
  features.append(float(np.log1p(len(values))/8));names.append(str(channel)+'/log_theoretical_masses')
  all_match=match
 ratio=mz/float(query['precursor_mz'])
 for lo,hi in [(0,.33),(.33,.67),(.67,100)]:
  region=(ratio>=lo)&(ratio<hi)
  for wn,w in zip(['uniform','sqrt','intensity'],weights):features.append(float(w[region&all_match].sum()));names.append(f'full_match_region{lo}/{wn}')
 energy=query.get('collision_energy');inst=query.get('instrument_type')
 context=[np.log1p(len(mz))/5,float(query['precursor_mz'])/1000,float(query['adduct']=='[M+Na]+'),float(inst=='Orbitrap'),float(inst=='QTOF'),float(inst not in ['Orbitrap','QTOF']),0 if energy is None else float(energy)/100,float(energy is None),float(np.max(weights[2]))]
 features.extend(context);names.extend(['log_peak_count','precursor_mass','sodium','orbitrap','qtof','unknown_instrument','collision_energy','energy_missing','largest_intensity_fraction'])
 x=np.asarray(features,np.float32);assert x.shape==(90,) and np.isfinite(x).all();return x,True,names
