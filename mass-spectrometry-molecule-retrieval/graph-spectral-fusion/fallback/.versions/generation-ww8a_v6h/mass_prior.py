"""Candidate precursor agreement under a fixed train-fitted error distribution."""
import numpy as np

def mass_penalties(queries,masses,parameters):
 out=[];masses=np.asarray(masses,np.float32).astype(np.float64)
 for q in queries:
  adduct=int(q['adduct']=='[M+Na]+');instrument={'Orbitrap':0,'QTOF':1}.get(q.get('instrument_type'),2)
  key='%d:%d:%d'%(adduct,instrument,int(q.get('collision_energy') is None));p=parameters.get(key,parameters['global'])
  parent=masses+(22.989218 if adduct else 1.007276466621)
  error=(float(np.float32(q['precursor_mz']))-parent)/parent*1e6;d=error-p['center']
  scales=np.asarray(p['scales'],np.float64);weights=np.asarray(p['weights'],np.float64)
  pdf=np.sum(weights/(np.pi*scales*(1+(d[:,None]/scales)**2)),axis=1);v=-np.log(pdf+1e-30)
  out.append(v-v.min())
 return np.asarray(out,np.float32)
