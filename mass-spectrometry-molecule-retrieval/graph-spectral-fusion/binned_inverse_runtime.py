"""Portable CNN fingerprint cosine within supplied physical top-eight positions."""
from pathlib import Path
import hashlib,time
import numpy as np
import torch
from binned_inverse_model import BinnedInverse,configure_numerics,normalized_fp
from binned_inverse_features import molecule_features,spectrum_features
def outside(row):
    return not(row.get('adduct')=='[M+H]+' and row.get('instrument_type') in ['Orbitrap','QTOF'] and row.get('collision_energy') is not None)
def score(queries,pools,positions,configuration,root):
    start=time.monotonic();root=Path(root);cfg=configuration;assert cfg['k']==8 and cfg['coefficient']==.03125 and cfg['domain']=='outside' and cfg['batch_size']==256;assert positions.shape==(len(queries),8)
    def asset(key):
        item=cfg[key];path=root/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'];return path
    checkpoint=asset('asset');idf_path=asset('idf_asset');scores=np.zeros(positions.shape,np.float32);active=np.array([i for i,q in enumerate(queries) if outside(q) and np.any(positions[i]>=0)],np.int64)
    if len(active)==0:return scores,dict(queries=len(queries),active_queries=0,pairs=0,unique_structures=0,elapsed_seconds=time.monotonic()-start)
    rows=[];columns=[];smiles=[]
    for i in active:
        cs=pools[queries[i]['candidate_pool_id']]
        for column,j in enumerate(positions[i]):
            if j>=0:assert j<len(cs);rows.append(i);columns.append(column);smiles.append(cs[int(j)]['smiles'])
    unique=sorted(set(smiles));lookup={s:i for i,s in enumerate(unique)};packed=np.stack([molecule_features(s)[0] for s in unique]);molecules=np.array([lookup[s] for s in smiles],np.int64);del smiles,lookup;rows=np.array(rows,np.int64);columns=np.array(columns,np.int64);query_lookup=np.full(len(queries),-1,np.int64);query_lookup[active]=np.arange(len(active));spectra=[spectrum_features(queries[int(i)]) for i in active];peaks=torch.from_numpy(np.stack([v[0] for v in spectra])).cuda();meta=torch.from_numpy(np.stack([v[1] for v in spectra])).cuda();del spectra;configure_numerics();torch.set_num_threads(2);state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert set(state)=={'state_dict','model_config','training_checkpoint_sha256'};model=BinnedInverse(**state['model_config']).cuda().eval();model.load_state_dict(state['state_dict'],strict=True);del state;idf=torch.from_numpy(np.load(idf_path)).cuda();query_fp=torch.empty((len(active),6144),dtype=torch.float32,device='cuda');batch=cfg['batch_size']
    with torch.inference_mode():
        for b in range(0,len(active),batch):
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(peaks[b:b+batch],meta[b:b+batch])
            query_fp[b:b+batch]=normalized_fp(logits.float().sigmoid()*idf)
        for b in range(0,len(rows),batch):
            end=min(b+batch,len(rows));bits=torch.from_numpy(np.unpackbits(packed[molecules[b:end]],axis=1)).cuda().float();candidate=normalized_fp(bits*idf);qi=torch.from_numpy(query_lookup[rows[b:end]]).cuda();values=(query_fp[qi]*candidate).sum(-1);scores[rows[b:end],columns[b:end]]=values.cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.000001;report=dict(queries=len(queries),active_queries=len(active),pairs=len(rows),unique_structures=len(unique),elapsed_seconds=time.monotonic()-start,checkpoint_sha256=cfg['asset']['sha256'],idf_sha256=cfg['idf_asset']['sha256'],features='Fresh query top64 absolute/loss bins and supplied-SMILES Morgan4096/RDK2048; no data cache. FP32 IDF weighted block-normalized cosine.');del model,peaks,meta,idf,query_fp;torch.cuda.empty_cache();return scores,report
