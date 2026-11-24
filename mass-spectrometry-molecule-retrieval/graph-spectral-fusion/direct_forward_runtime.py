"""Portable condition-aware direct spectrum scoring for supplied top-eight structures."""
from pathlib import Path
import hashlib,time
import numpy as np
import torch
from direct_forward_model import DirectForward,fingerprint_vector,spectrum_target
from direct_forward_features import molecule_features,spectrum_features

def outside(row):
    return not(row.get('adduct')=='[M+H]+' and row.get('instrument_type') in ['Orbitrap','QTOF'] and row.get('collision_energy') is not None)

def score(queries,pools,positions,configuration,root):
    start=time.monotonic();root=Path(root);cfg=configuration
    assert cfg['coefficient']==.03125 and cfg['domain']=='outside' and cfg['k']==8 and cfg['batch_size']==256
    assert positions.shape==(len(queries),8)
    def asset(key):
        item=cfg[key];path=root/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'];return path
    checkpoint=asset('asset');idf_path=asset('idf_asset')
    rows=[];columns=[];smiles=[]
    for i,q in enumerate(queries):
        if not outside(q):continue
        cs=pools[q['candidate_pool_id']]
        for column,j in enumerate(positions[i]):
            if j>=0:assert j<len(cs);rows.append(i);columns.append(column);smiles.append(cs[int(j)]['smiles'])
    scores=np.zeros(positions.shape,np.float32)
    if not rows:return scores,dict(queries=len(queries),active_queries=0,pairs=0,unique_structures=0,elapsed_seconds=time.monotonic()-start)
    unique=sorted(set(smiles));lookup={s:i for i,s in enumerate(unique)}
    # Serial fresh RDKit extraction avoids new worker copies of the graph-stage parent.
    molecular=[molecule_features(s) for s in unique];packed=np.stack([x[0] for x in molecular]);mass=np.array([x[1] for x in molecular],np.float32);molecules=np.array([lookup[s] for s in smiles],np.int64);del molecular,smiles,lookup
    rows=np.asarray(rows,np.int64);columns=np.asarray(columns,np.int64);active=np.unique(rows);query_lookup=np.full(len(queries),-1,np.int64);query_lookup[active]=np.arange(len(active));spectra=[spectrum_features(queries[int(i)]) for i in active];peaks=torch.from_numpy(np.stack([v[0] for v in spectra])).cuda();meta=torch.from_numpy(np.stack([v[1] for v in spectra])).cuda();del spectra
    torch.set_float32_matmul_precision('high');torch.set_num_threads(2)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert set(state)=={'state_dict','model_config','training_checkpoint_sha256'};model=DirectForward(**state['model_config']).cuda().eval();model.load_state_dict(state['state_dict'],strict=True);del state
    idf=torch.from_numpy(np.load(idf_path)).cuda();batch=cfg['batch_size']
    with torch.inference_mode():
        target,valid=spectrum_target(peaks,meta,model.bins,model.bin_width)
        for b in range(0,len(rows),batch):
            end=min(b+batch,len(rows));mi=molecules[b:end];qi=torch.from_numpy(query_lookup[rows[b:end]]).cuda();bits=torch.from_numpy(np.unpackbits(packed[mi],axis=1)).cuda();fp=fingerprint_vector(bits,idf);masses=torch.from_numpy(mass[mi]).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(fp,masses,meta[qi])
            values=(prediction.float()*target[qi]).sum(-1)*valid[qi]
            scores[rows[b:end],columns[b:end]]=values.cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.000001
    report=dict(queries=len(queries),active_queries=len(active),pairs=len(rows),unique_structures=len(unique),empty_target_queries=int((~valid).sum()),elapsed_seconds=time.monotonic()-start,checkpoint_sha256=cfg['asset']['sha256'],idf_sha256=cfg['idf_asset']['sha256'],features='Fresh supplied-SMILES Morgan4096/RDK2048 and RDKit exact mass; supplied spectrum top64; no data cache.')
    del model,idf,peaks,meta,target,valid
    torch.cuda.empty_cache()
    return scores,report
