"""Global candidate cosine scores from owned independent graph and spectrum encoders."""
from pathlib import Path
import hashlib,time
import numpy as np
import torch
from graph_peak_dual_model import GraphPeakDualEncoder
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

def score(queries,pools,configuration,root):
    start=time.monotonic();root=Path(root);cfg=configuration;assert cfg['architecture']=='graph_peak_dual_known/v1' and cfg['coefficient']==.125 and cfg['domain']=='known' and cfg['scope']=='all';assert cfg['query_batch_size']==256 and cfg['score_batch_size']==128 and cfg['encoder_max_graphs']==128 and cfg['encoder_max_padded_nodes']==8192;maximum_candidates=256;assert all(1<=len(pools[q['candidate_pool_id']])<=maximum_candidates for q in queries);scores=np.zeros((len(queries),maximum_candidates),np.float32);checkpoint=root/cfg['asset']['path'];assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==cfg['asset']['sha256'];active=[i for i,q in enumerate(queries) if not outside(q)]
    if not active:return scores,dict(queries=len(queries),active_queries=0,pairs=0,unique_structures=0,elapsed_seconds=time.monotonic()-start)
    pool_ids=sorted({queries[i]['candidate_pool_id'] for i in active});unique=sorted({c['smiles'] for p in pool_ids for c in pools[p]});lookup={s:i for i,s in enumerate(unique)};pool_indices={p:np.array([lookup[c['smiles']] for c in pools[p]],np.int64) for p in pool_ids};del lookup;graphs=[molecule_graph(s) for s in unique];valid=np.array([g[4] for g in graphs],bool);torch.set_num_threads(2);torch.set_float32_matmul_precision('high');state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert set(state)=={'state_dict','model_config','training_checkpoint_sha256','initialization_checkpoint_sha256'};model=GraphPeakDualEncoder(**state['model_config']).cuda().eval();model.load_state_dict(state['state_dict'],strict=True);assert model.config['embedding_dim']==256;del state;bank=np.zeros((len(unique),256),np.float32);encoder_calls=max_padded=0;total_atoms=sum(len(g[0]) for g in graphs);features=[spectrum_features(queries[i]) for i in active];peaks=torch.from_numpy(np.stack([v[0] for v in features])).cuda();meta=torch.from_numpy(np.stack([v[1] for v in features])).cuda();del features;query_bank=torch.empty((len(active),256),device='cuda',dtype=torch.float32)
    with torch.inference_mode():
        for indices in encoder_batches(graphs,unique):
            dense=collate_graphs([graphs[i] for i in indices]);batch={k:torch.from_numpy(v).cuda() for k,v in dense.items()};mass=torch.tensor([graphs[i][3] for i in indices],dtype=torch.float32,device='cuda');max_padded=max(max_padded,len(indices)*batch['node_mask'].shape[1])
            with torch.autocast('cuda',dtype=torch.bfloat16):embedding=model.encode_molecule(batch,mass)
            bank[indices]=embedding.cpu().numpy();encoder_calls+=1
        del graphs,dense,batch,mass,embedding
        for b in range(0,len(active),256):
            with torch.autocast('cuda',dtype=torch.bfloat16):query_bank[b:b+256]=model.encode_query(peaks[b:b+256],meta[b:b+256])
        for b in range(0,len(active),128):
            rows=active[b:b+128];indices=np.zeros((len(rows),maximum_candidates),np.int64);mask=np.zeros_like(indices,dtype=bool)
            for row,i in enumerate(rows):ix=pool_indices[queries[i]['candidate_pool_id']];indices[row,:len(ix)]=ix;mask[row,:len(ix)]=valid[ix]
            candidates=torch.from_numpy(bank[indices]).cuda();values=(query_bank[b:b+len(rows),None,:]*candidates).sum(-1).clamp(-1,1);values*=torch.from_numpy(mask).cuda();scores[rows]=values.cpu().numpy()
    assert np.isfinite(scores).all() and np.abs(scores).max()<=1;report=dict(queries=len(queries),active_queries=len(active),pairs=sum(len(pool_indices[queries[i]['candidate_pool_id']]) for i in active),unique_structures=len(unique),invalid_structures=int((~valid).sum()),graph_encoder_calls=encoder_calls,maximum_padded_nodes=max_padded,total_atoms_processed=total_atoms,cached_embedding_bytes=int(bank.nbytes),query_embedding_bytes=int(query_bank.numel()*query_bank.element_size()),checkpoint_sha256=cfg['asset']['sha256'],elapsed_seconds=time.monotonic()-start,features='Fresh supplied molecular graphs and observed peak/metadata features. Independent jointly trained256dim towers; all supplied candidates receive FP32 cosine scores. Only256dim molecular embeddings are retained per invocation; no nodebank, training cache, true query formula, fitting or answer table.');del model,bank,query_bank,peaks,meta;torch.cuda.empty_cache();return scores,report
