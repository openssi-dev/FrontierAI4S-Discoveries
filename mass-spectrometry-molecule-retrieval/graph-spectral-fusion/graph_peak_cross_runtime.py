"""Portable peak/atom compatibility using only supplied spectra and molecular graphs."""
from pathlib import Path
import hashlib,time
import numpy as np
import torch
from graph_peak_cross_model import GraphPeakCrossEncoder
from molecular_graph_features import molecule_graph,collate_graphs
from direct_forward_features import spectrum_features

def outside(row):return not(row.get('adduct')=='[M+H]+' and row.get('instrument_type') in ['Orbitrap','QTOF'] and row.get('collision_energy') is not None)

def encoder_batches(graphs,smiles):
    order=sorted(range(len(graphs)),key=lambda i:(len(graphs[i][0]),smiles[i]));batch=[];maximum=1
    for index in order:
        n=max(1,len(graphs[index][0]));proposed=max(maximum,n)
        if batch and (len(batch)>=128 or proposed*(len(batch)+1)>8192):yield batch;batch=[];maximum=1
        batch.append(index);maximum=max(maximum,n)
    if batch:yield batch

def score(queries,pools,positions,configuration,root):
    start=time.monotonic();root=Path(root);cfg=configuration;k=cfg['k'];assert cfg['architecture']=='graph_peak_cross/v1' and k in [8,16];assert cfg['coefficient']==.03125 and cfg['domain']=='outside';assert cfg['query_batch_size']==256 and cfg['pair_batch_size']==128 and cfg['encoder_max_graphs']==128 and cfg['encoder_max_padded_nodes']==8192;assert positions.shape==(len(queries),k);scores=np.zeros(positions.shape,np.float32);item=cfg['asset'];checkpoint=root/item['path'];assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==item['sha256'];rows=[];columns=[];smiles=[]
    for i,q in enumerate(queries):
        if not outside(q):continue
        cs=pools[q['candidate_pool_id']]
        for j,index in enumerate(positions[i]):
            if index>=0:assert index<len(cs);rows.append(i);columns.append(j);smiles.append(cs[int(index)]['smiles'])
    if not rows:return scores,dict(queries=len(queries),active_queries=0,pairs=0,unique_structures=0,elapsed_seconds=time.monotonic()-start)
    unique=sorted(set(smiles));lookup={s:i for i,s in enumerate(unique)};molecules=np.array([lookup[s] for s in smiles],np.int64);graphs=[molecule_graph(s) for s in unique];counts=np.array([len(g[0]) for g in graphs],np.int64);offsets=np.concatenate([np.array([1],np.int64),1+np.cumsum(counts)])[:-1];total_atoms=int(counts.sum());mass=torch.tensor([g[3] for g in graphs],dtype=torch.float32,device='cuda');molecular_valid=torch.tensor([g[4] for g in graphs],dtype=torch.bool,device='cuda');del smiles,lookup;rows=np.array(rows,np.int64);columns=np.array(columns,np.int64);active=np.unique(rows);query_lookup=np.full(len(queries),-1,np.int64);query_lookup[active]=np.arange(len(active));features=[spectrum_features(queries[int(i)]) for i in active];peaks=torch.from_numpy(np.stack([v[0] for v in features])).cuda();meta=torch.from_numpy(np.stack([v[1] for v in features])).cuda();del features;torch.set_num_threads(2);torch.set_float32_matmul_precision('high');state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert set(state)=={'state_dict','model_config','training_checkpoint_sha256','frozen_graph_training_checkpoint_sha256'};model=GraphPeakCrossEncoder(**state['model_config']).cuda().eval();model.load_state_dict(state['state_dict'],strict=True);del state;nodebank=torch.zeros((total_atoms+1,model.config['width']),dtype=torch.float32,device='cuda');device_counts=torch.from_numpy(counts).cuda();device_offsets=torch.from_numpy(offsets).cuda();maximum_atoms=max(1,int(counts.max()));axis=torch.arange(maximum_atoms,device='cuda');encoder_calls=0;max_padded=0
    with torch.inference_mode():
        for indices in encoder_batches(graphs,unique):
            dense=collate_graphs([graphs[i] for i in indices]);batch={key:torch.from_numpy(value).cuda() for key,value in dense.items()};mi=torch.tensor(indices,device='cuda');n=batch['node_mask'].shape[1];max_padded=max(max_padded,len(indices)*n)
            with torch.autocast('cuda',dtype=torch.bfloat16):nodes=model.graph(**batch)
            bank_indices=device_offsets[mi,None]+torch.arange(n,device='cuda')[None,:];mask=batch['node_mask'];nodebank[bank_indices[mask]]=nodes[mask].float();encoder_calls+=1
        del graphs,dense,batch,nodes,bank_indices,mask;query_tokens=torch.empty((len(active),peaks.shape[1],model.config['width']),dtype=torch.float32,device='cuda');query_valid=torch.empty(peaks.shape[:2],dtype=torch.bool,device='cuda');query_weight=torch.empty(peaks.shape[:2],dtype=torch.float32,device='cuda')
        for b in range(0,len(active),256):
            with torch.autocast('cuda',dtype=torch.bfloat16):tokens,valid,weight=model.encode_spectrum(peaks[b:b+256],meta[b:b+256])
            query_tokens[b:b+256]=tokens.float();query_valid[b:b+256]=valid;query_weight[b:b+256]=weight.float()
        for b in range(0,len(rows),128):
            end=min(b+128,len(rows));mi=torch.from_numpy(molecules[b:end]).cuda();qi=torch.from_numpy(query_lookup[rows[b:end]]).cuda();n=max(1,int(device_counts[mi].max()));valid=axis[:n][None,:]<device_counts[mi,None];indices=(device_offsets[mi,None]+axis[:n][None,:]).masked_fill(~valid,0);nodes=nodebank[indices]
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model.compatibility(query_tokens[qi],query_valid[qi],query_weight[qi],nodes,valid,mass[mi],meta[qi])
            values=logits.float().sigmoid()*molecular_valid[mi];scores[rows[b:end],columns[b:end]]=values.cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1;report=dict(queries=len(queries),active_queries=len(active),pairs=len(rows),unique_structures=len(unique),invalid_structures=int((~molecular_valid).sum()),graph_encoder_calls=encoder_calls,maximum_padded_nodes=max_padded,maximum_atoms=maximum_atoms,total_cached_atoms=total_atoms,checkpoint_sha256=cfg['asset']['sha256'],elapsed_seconds=time.monotonic()-start,features='Fresh supplied canonical molecular graphs and observed peak/condition features. Owned frozen TRAIN node encoder and trained peak/cross-attention scalar head. Only per-invocation graph/query reuse; no training cache, fingerprint, query formula or answer table.');del model,nodebank,query_tokens,query_valid,query_weight,mass,molecular_valid,peaks,meta;torch.cuda.empty_cache();return scores,report
