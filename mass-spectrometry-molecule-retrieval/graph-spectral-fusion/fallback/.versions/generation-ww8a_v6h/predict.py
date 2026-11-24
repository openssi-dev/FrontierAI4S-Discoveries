#!/usr/bin/env python3
"""Portable ranking for arbitrary conforming spectra and candidate pools."""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from features import molecule_features,spectrum_features,sha256
from model import PeakFingerprint,normalized_fp
from relative_model import PeakFingerprint as RelativePeakFingerprint
from scoring import rank_scores
from mass_prior import mass_penalties
from composition import CompositionHead,candidate_chemistry

@lru_cache(maxsize=8192)
def cached_features(smiles): return candidate_chemistry(smiles)
def encode_pool(item):
    pool_id,candidates=item
    features=[cached_features(c['smiles']) for c in candidates]
    return pool_id,np.stack([x[0] for x in features]),np.asarray([x[1] for x in features],np.float32),np.stack([x[2] for x in features]),np.asarray([x[3] for x in features],bool)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('input_root',type=Path); ap.add_argument('output_root',type=Path); ap.add_argument('--internal-scores',type=Path); args=ap.parse_args()
    root=Path(__file__).resolve().parent; manifest=json.loads((root/'model_manifest.json').read_text()); config=json.loads((root/manifest['model_config']).read_text())
    checkpoint=root/manifest['checkpoint']['path']
    if sha256(checkpoint)!=manifest['checkpoint']['sha256']: raise ValueError('checkpoint checksum mismatch')
    queries=[json.loads(l) for l in (args.input_root/'queries.jsonl').open() if l.strip()]
    pools={r['candidate_pool_id']:r['candidates'] for r in (json.loads(l) for l in (args.input_root/'candidate_pools.jsonl').open() if l.strip())}
    all_scores=np.full((len(queries),256),-np.inf,np.float32) if args.internal_scores else None
    by_pool={}
    for i,q in enumerate(queries): by_pool.setdefault(q['candidate_pool_id'],[]).append(i)
    torch.set_num_threads(4); torch.set_float32_matmul_precision('high'); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rule=config.get('scoring_rule','cosine')
    if rule!='idf_cosine':raise ValueError('This optimized ensemble requires fixed IDF cosine scoring')
    idf=None
    asset=config['mass_prior_asset']; mass_file=root/asset['path']
    if sha256(mass_file)!=asset['sha256']:raise ValueError('Mass-prior checksum mismatch')
    mass_parameters=json.loads(mass_file.read_text())['parameters']
    if rule=='idf_cosine':
        asset=config['idf_asset']; path=root/asset['path']
        if sha256(path)!=asset['sha256']:raise ValueError('IDF checksum mismatch')
        idf=torch.from_numpy(np.load(path)).to(device)
    def query_predictions(path,capture_embedding=False):
        state=torch.load(path,map_location='cpu',weights_only=False);model_class=RelativePeakFingerprint if state['model_config'].get('relative_mass_bias',False) else PeakFingerprint;model=model_class(**state['model_config']).to(device).eval();model.load_state_dict(state['state_dict']);predictions=torch.empty((len(queries),6144),dtype=torch.float32)
        captured=[];embedding_output=torch.empty((len(queries),state['model_config']['width']*2),dtype=torch.float32) if capture_embedding else None
        handle=model.decoder.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach())) if capture_embedding else None
        for start in range(0,len(queries),256):
            features=[spectrum_features(r,max_peaks=state['model_config']['max_peaks']) for r in queries[start:start+256]]
            peaks=torch.from_numpy(np.stack([f[0] for f in features])).to(device);meta=torch.from_numpy(np.stack([f[1] for f in features])).to(device)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):pred=model(peaks,meta).float().sigmoid()
            predictions[start:start+len(features)]=pred.cpu()
            if capture_embedding:embedding_output[start:start+len(features)]=captured.pop().cpu()
        if handle is not None:handle.remove()
        if neighbor_kernel is not None:
            predictions=torch.from_numpy(pool_probabilities(predictions.numpy(),neighbor_kernel,neighbor_alpha))
        return (predictions,embedding_output) if capture_embedding else predictions
    released=np.asarray([q['adduct']=='[M+H]+' and q['instrument_type'] in {'Orbitrap','QTOF'} and q['collision_energy'] is not None for q in queries])
    neighbor_kernel=None
    if 'spectral_neighbor_pooling' in config and (~released).any():
        from spectral_neighbor_pooling import make_kernel,pool_probabilities
        neighbor_features=[spectrum_features(q,max_peaks=64) for q in queries]
        neighbor_peaks=np.stack([x[0] for x in neighbor_features]);neighbor_meta=np.stack([x[1] for x in neighbor_features])
        neighbor_kernel,neighbor_alpha,neighbor_best,neighbor_report=make_kernel(neighbor_peaks,neighbor_meta,released,config['spectral_neighbor_pooling'])
        del neighbor_features,neighbor_peaks,neighbor_meta,neighbor_best
        print(json.dumps(dict(event='fixed_spectral_neighbor_pooling',**neighbor_report)),flush=True)
    outside_weight=float(config.get('outside_checkpoint_weight',1.));use_base=released.any() or outside_weight<1.
    predictions,composition_embeddings=query_predictions(checkpoint,capture_embedding=True)
    asset=config['ensemble_asset'];other=root/asset['path']
    if sha256(other)!=asset['sha256']:raise ValueError('Ensemble checkpoint checksum mismatch')
    other_predictions=query_predictions(other) if use_base else None
    asset=config['outside_inverse_asset'];outside=root/asset['path']
    if sha256(outside)!=asset['sha256']:raise ValueError('Outside-domain checkpoint checksum mismatch')
    outside_predictions=query_predictions(outside) if (~released).any() else None
    asset=config['outside_ensemble_asset'];outside_ensemble=root/asset['path']
    if sha256(outside_ensemble)!=asset['sha256']:raise ValueError('Outside ensemble checkpoint checksum mismatch')
    outside_ensemble_predictions=query_predictions(outside_ensemble) if (~released).any() else None
    asset=config['outside_replica_asset'];replica=root/asset['path']
    if sha256(replica)!=asset['sha256']:raise ValueError('Sparse replica checksum mismatch')
    replica_predictions=query_predictions(replica) if (~released).any() else None
    asset=config['outside_capacity_asset'];capacity_checkpoint=root/asset['path']
    if sha256(capacity_checkpoint)!=asset['sha256']:raise ValueError('Capacity checkpoint checksum mismatch')
    capacity_predictions=query_predictions(capacity_checkpoint) if (~released).any() else None
    asset=config['outside_capacity_replica_asset'];capacity_replica_checkpoint=root/asset['path']
    if sha256(capacity_replica_checkpoint)!=asset['sha256']:raise ValueError('Outside capacity replica checksum mismatch')
    capacity_replica_predictions=query_predictions(capacity_replica_checkpoint) if (~released).any() else None
    asset=config['known_inverse_asset'];known_checkpoint=root/asset['path']
    if sha256(known_checkpoint)!=asset['sha256']:raise ValueError('Known-condition checkpoint checksum mismatch')
    known_predictions=query_predictions(known_checkpoint) if released.any() else None
    asset=config['known_capacity_asset'];known_capacity_checkpoint=root/asset['path']
    if sha256(known_capacity_checkpoint)!=asset['sha256']:raise ValueError('Known capacity checkpoint checksum mismatch')
    known_capacity_predictions=query_predictions(known_capacity_checkpoint) if released.any() else None
    asset=config['known_capacity_replica_asset'];known_capacity_replica_checkpoint=root/asset['path']
    if sha256(known_capacity_replica_checkpoint)!=asset['sha256']:raise ValueError('Known capacity replica checksum mismatch')
    known_capacity_replica_predictions=query_predictions(known_capacity_replica_checkpoint) if released.any() else None
    asset=config['outside_relative_asset'];relative_checkpoint=root/asset['path']
    if sha256(relative_checkpoint)!=asset['sha256']:raise ValueError('Relative-mass checkpoint checksum mismatch')
    relative_predictions=query_predictions(relative_checkpoint) if (~released).any() else None
    asset=config['outside_energy_mask_asset'];energy_mask_checkpoint=root/asset['path']
    if sha256(energy_mask_checkpoint)!=asset['sha256']:raise ValueError('Energy-mask checkpoint checksum mismatch')
    energy_mask_predictions=query_predictions(energy_mask_checkpoint) if (~released).any() else None
    # Fixed, globally shared inverse replacements.
    old_predictions_by_asset={'ensemble_asset':other_predictions,'outside_capacity_asset':capacity_predictions,'outside_capacity_replica_asset':capacity_replica_predictions,'known_capacity_asset':known_capacity_predictions,'known_capacity_replica_asset':known_capacity_replica_predictions,'outside_ensemble_asset':outside_ensemble_predictions}
    replacement_predictions=[]
    for replacement in config.get('fixed_inverse_replacements',[]):
        old_asset=config[replacement['old_asset_key']]
        if old_asset['sha256']!=replacement['old_checkpoint_sha256']:raise ValueError('Replacement source mismatch')
        active=released.any() if replacement['domain']=='known' else (~released).any()
        if not active:continue
        asset=replacement['asset'];path=root/asset['path']
        if sha256(path)!=asset['sha256']:raise ValueError('Replacement checkpoint mismatch')
        replacement_predictions.append((replacement,query_predictions(path),old_predictions_by_asset[replacement['old_asset_key']]))
    asset=config['composition_asset'];composition_path=root/asset['path']
    if sha256(composition_path)!=asset['sha256']:raise ValueError('Composition head checksum mismatch')
    composition_state=torch.load(composition_path,map_location='cpu',weights_only=False)
    if composition_state['encoder_sha256']!=manifest['checkpoint']['sha256']:raise ValueError('Composition encoder identity mismatch')
    recipe=composition_state['config'];composition_head=CompositionHead(input_width=config['model']['width']*2,hidden_width=recipe['head_width'],dropout=recipe['dropout'],recurrent_width=recipe['recurrent_width'],count_embedding_width=recipe['count_embedding_width']).to(device).eval();composition_head.load_state_dict(composition_state['state_dict'])
    args.output_root.mkdir(parents=True,exist_ok=True); temp=args.output_root/'rankings.jsonl.tmp'; started=time.monotonic()
    # Fork workers never execute CUDA; they only parse candidate SMILES and pack bits.
    with ProcessPoolExecutor(max_workers=min(config.get('feature_workers',8),os.cpu_count() or 1)) as ex, temp.open('w') as f:
        for count,(pid,packed,masses,composition_counts,composition_valid) in enumerate(ex.map(encode_pool,((p,pools[p]) for p in by_pool),chunksize=1),1):
            fp=torch.from_numpy(np.unpackbits(packed,axis=1).astype(np.float32)).to(device)
            fp=normalized_fp(fp[None,:,:]*idf).bfloat16().float()
            counts_tensor=torch.from_numpy(composition_counts).to(device);composition_mask=torch.from_numpy(composition_valid).to(device)
            qix=by_pool[pid]; embeddings=composition_embeddings[qix].to(device); pred=predictions[qix].to(device) if predictions is not None else None;other_pred=other_predictions[qix].to(device) if other_predictions is not None else None
            outside_pred=outside_predictions[qix].to(device) if outside_predictions is not None else None
            outside_ensemble_pred=outside_ensemble_predictions[qix].to(device) if outside_ensemble_predictions is not None else None
            replica_pred=replica_predictions[qix].to(device) if replica_predictions is not None else None
            known_pred=known_predictions[qix].to(device) if known_predictions is not None else None
            known_capacity_pred=known_capacity_predictions[qix].to(device) if known_capacity_predictions is not None else None
            capacity_replica_pred=capacity_replica_predictions[qix].to(device) if capacity_replica_predictions is not None else None
            known_capacity_replica_pred=known_capacity_replica_predictions[qix].to(device) if known_capacity_replica_predictions is not None else None
            capacity_pred=capacity_predictions[qix].to(device) if capacity_predictions is not None else None
            relative_pred=relative_predictions[qix].to(device) if relative_predictions is not None else None
            energy_mask_pred=energy_mask_predictions[qix].to(device) if energy_mask_predictions is not None else None
            replacement_pool_predictions=[(r,new[qix].to(device),old[qix].to(device)) for r,new,old in replacement_predictions]
            # Match validation's bfloat16 feature rounding with float32 reduction.
            scores=[]
            for offset in range(0,len(qix),64):
                use=released[np.asarray(qix[offset:offset+64])]
                value=torch.zeros((len(use),fp.shape[1]),device=device)
                if use.any() or outside_weight<1.:
                    first=normalized_fp(pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    second=normalized_fp(other_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    value=(((first+second)*.5)*fp).sum(-1)
                if (~use).any():
                    third=normalized_fp(outside_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    replica_value=normalized_fp(replica_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    replica_share=float(config['outside_replica_share'])
                    alternative=(1-replica_share)*(third*fp).sum(-1)+replica_share*(replica_value*fp).sum(-1)
                    fifth=normalized_fp(outside_ensemble_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    share=float(config['outside_ensemble_share'])
                    alternative=(1-share)*alternative+share*(fifth*fp).sum(-1)
                    value=torch.where(torch.as_tensor(use[:,None],device=device),value,outside_weight*alternative+(1-outside_weight)*value)
                    capacity_value=normalized_fp(capacity_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    capacity_delta=float(config['outside_capacity_weight'])*((capacity_value*fp).sum(-1)-(second*fp).sum(-1))
                    value=torch.where(torch.as_tensor(use[:,None],device=device),value,value+capacity_delta)
                    capacity_replica_value=normalized_fp(capacity_replica_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    replica_delta=float(config['outside_capacity_replica_weight'])*((capacity_replica_value*fp).sum(-1)-(capacity_value*fp).sum(-1))
                    value=torch.where(torch.as_tensor(use[:,None],device=device),value,value+replica_delta)
                    relative_value=normalized_fp(relative_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    relative_delta=float(config['outside_relative_weight'])*((relative_value*fp).sum(-1)-(second*fp).sum(-1))
                    value=torch.where(torch.as_tensor(use[:,None],device=device),value,value+relative_delta)
                    energy_mask_value=normalized_fp(energy_mask_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    energy_mask_delta=float(config['outside_energy_mask_weight'])*((energy_mask_value*fp).sum(-1)-(third*fp).sum(-1))
                    value=torch.where(torch.as_tensor(use[:,None],device=device),value,value+energy_mask_delta)
                if use.any():
                    fourth=normalized_fp(known_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    known_value=(((first+fourth)*.5)*fp).sum(-1)
                    extra=normalized_fp(known_capacity_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    extra_weight=float(config['known_capacity_weight'])
                    known_value=(1-extra_weight)*known_value+extra_weight*(extra*fp).sum(-1)
                    known_capacity_replica_value=normalized_fp(known_capacity_replica_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    known_value+=float(config['known_capacity_replica_weight'])*((known_capacity_replica_value*fp).sum(-1)-(extra*fp).sum(-1))
                    value=torch.where(torch.as_tensor(use[:,None],device=device),known_value,value)
                for replacement,new_pred,old_pred in replacement_pool_predictions:
                    new_value=normalized_fp(new_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    old_value=normalized_fp(old_pred[offset:offset+64,None,:]*idf).bfloat16().float()
                    replacement_delta=float(replacement['weight'])*((new_value*fp).sum(-1)-(old_value*fp).sum(-1))
                    replacement_mask=use if replacement['domain']=='known' else ~use
                    value=value+torch.where(torch.as_tensor(replacement_mask[:,None],device=device),replacement_delta,torch.zeros_like(replacement_delta))
                if (~use).any():
                    outside_indices=torch.as_tensor(np.flatnonzero(~use),device=device)
                    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                        chemical=composition_head.score(embeddings[offset:offset+64][outside_indices],counts_tensor[None].expand(len(outside_indices),-1,-1))
                    chemical=chemical.masked_fill(~composition_mask[None],0.)
                    value[outside_indices]+=float(config['composition_weight'])*chemical
                scores.append(value.cpu().numpy())
            scores=np.concatenate(scores)
            evidence=mass_penalties([queries[i] for i in qix],masses,mass_parameters)
            if config.get('mass_prior_domain','all')=='released':
                use=np.array([queries[i]['adduct']=='[M+H]+' and queries[i]['instrument_type'] in {'Orbitrap','QTOF'} and queries[i]['collision_energy'] is not None for i in qix])
                weights=np.where(use,float(config['mass_prior_weight']),float(config.get('outside_mass_prior_weight',0.)))
                scores-=weights[:,None]*evidence
            else:
                scores-=float(config['mass_prior_weight'])*evidence
            scores=np.nan_to_num(scores,nan=-np.inf,posinf=-np.inf,neginf=-np.inf); ids=[c['candidate_id'] for c in pools[pid]]
            for i,s in zip(qix,scores):
                if all_scores is not None:all_scores[i,:len(s)]=s
                order=sorted(range(len(ids)),key=lambda j:(-float(s[j]),ids[j]))
                f.write(json.dumps({'query_id':queries[i]['query_id'],'ranking':[ids[j] for j in order]},separators=(',',':'))+'\n')
            if count%500==0: print(json.dumps({'pools_ranked':count,'total_pools':len(by_pool),'ranking_seconds':time.monotonic()-started}),flush=True)
    os.replace(temp,args.output_root/'rankings.jsonl')
    if args.internal_scores:
        args.internal_scores.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.internal_scores,scores=all_scores,query_ids=np.asarray([q['query_id'] for q in queries]))
if __name__=='__main__': main()
