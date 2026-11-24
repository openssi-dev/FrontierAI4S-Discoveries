"""Stream candidate simulations directly into entropy ranking, without a spectrum database."""
import argparse, hashlib, json, math, os, subprocess, sys, tempfile, time
from collections import OrderedDict,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from tolerance import entropy_tolerant,TOLERANCES
from torch.utils.data import Dataset,DataLoader
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def supported_pool(item):
    from ms_pred.common.chem_utils import VALID_ATOM_NUM
    pid,candidates=item; out=[]
    for i,c in enumerate(candidates):
        m=Chem.MolFromSmiles(c['smiles'])
        if m is None: continue
        if any(a.GetAtomicNum() not in VALID_ATOM_NUM for a in m.GetAtoms()):continue
        try:m=Chem.RemoveHs(m)
        except Exception:continue
        n=m.GetNumAtoms()
        if n>100 or n<3:continue
        out.append((Chem.MolToSmiles(m),i,n))
    return pid,out

def observed(row,num_bins=150000):
    mz=np.asarray(row['mzs'],np.float32); v=np.asarray(row['intensities'],np.float32)
    keep=(mz<=row['precursor_mz']+1)&(v>0); mz,v=mz[keep],v[keep]
    if not len(v):return np.zeros(50,np.int64),np.zeros(50,np.float32),np.zeros(50,np.float32)
    v=np.sqrt(v/v.max()); strongest=np.argsort(v)[::-1][:50]; mz,v=mz[strongest],v[strongest]
    keep=v>.001; mz,v=mz[keep],v[keep]
    idx=np.floor(mz*((num_bins-1)/1500)).astype(np.int64)+1
    keep=(idx>=0)&(idx<num_bins);idx,v,mz=idx[keep],v[keep],mz[keep]
    unique=np.unique(idx); values=np.array([v[idx==j].max() for j in unique],np.float32)
    representatives=np.array([mz[idx==j][np.argmax(v[idx==j])] for j in unique],np.float32)
    bins=np.zeros(50,np.int64);probs=np.zeros(50,np.float32);mzs=np.zeros(50,np.float32);mzs[:len(unique)]=representatives
    bins[:len(unique)]=unique
    if values.sum()>0:probs[:len(unique)]=values/values.sum()
    return bins,probs,mzs


def entropy_overlap(masses,intens,counts,obs_bins,obs_probs,assignment_rows,assignment_queries,num_bins=150000):
    """1 - normalized Jensen-Shannon distance, matching the native sparse scorer."""
    b,k=masses.shape; indices=torch.floor(masses*((num_bins-1)/1500)).long()+1
    valid=(torch.arange(k,device=masses.device)[None,:]<counts[:,None])&(indices>=0)&(indices<num_bins)&(intens>0)
    values=torch.where(valid,intens,torch.zeros_like(intens)).float()
    dense=torch.zeros((b,num_bins),device=masses.device,dtype=torch.float32)
    dense.scatter_add_(1,indices.clamp(0,num_bins-1),values)
    total=values.sum(-1).clamp(min=1e-22)
    p=dense[assignment_rows[:,None],obs_bins[assignment_queries]]/total[assignment_rows,None]
    q=obs_probs[assignment_queries]
    mix=p+q
    score=(mix*torch.log(mix+1e-22)-p*torch.log(p+1e-22)-q*torch.log(q+1e-22)).sum(-1)/math.log(4)
    return score


class CandidateDataset(Dataset):
    def __init__(self,entries,processor,cache_size=128):self.entries=entries;self.processor=processor;self.cache=OrderedDict();self.cache_size=cache_size
    def __len__(self):return len(self.entries)
    def __getitem__(self,index):
        from ms_pred import common
        smi,group,candidate,atoms,adduct,instrument,energy,expert=self.entries[index]
        key=(smi,adduct);feat=self.cache.get(key)
        if feat is None:
            try:
                feat=self.processor.featurize_tree({'root_canonical_smiles':smi,'adduct':adduct,'collision_energy':energy},include_inten_targs=False,include_frag_targs=False)
            except (ValueError, KeyError, IndexError, RuntimeError) as error:
                return {'_index':index,'_feature_error':type(error).__name__,'_expert':expert}
            self.cache[key]=feat
            if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        else:self.cache.move_to_end(key)
        item=dict(feat,collision_energy=energy,name=str(index),adduct=common.ion2onehot_pos[adduct],instrument=common.instrument2onehot_pos[instrument],precursor=0.,_index=index,_expert=expert)
        return item

def collate(batch):
    from ms_pred.glacier.dataset import IntenDataset
    errors=[b['_index'] for b in batch if '_feature_error' in b]; valid=[b for b in batch if '_feature_error' not in b]
    out=IntenDataset.collate_fn(valid) if valid else {}
    if len({b['_expert'] for b in batch})!=1:raise ValueError('Mixed expert batch')
    out['_expert']=batch[0]['_expert']
    out['_indices']=[b['_index'] for b in valid];out['_errors']=errors;return out

def to_device(batch,device):
    for k,v in batch.items():
        if torch.is_tensor(v):batch[k]=v.to(device)
        elif k=='graphormer_input' and v is not None:batch[k]={a:b.to(device) for a,b in v.items()}
    return batch

@torch.inference_mode()
def predict_sparse(model,batch,k=100):
    out=model.forward(batch['graphormer_input'],batch['num_atoms'],batch['adducts'],batch['collision_engs'],root_form_vecs=batch['root_form_vecs'],masses=batch['masses'],adduct_mass_shifts=batch['adduct_mass_shifts'],atom_form_vecs=batch['atom_form_vecs'],adj_matrices=batch['adj_matrices'],atom_hs=batch['atom_hs'],total_hs=batch['total_hs'],instruments=batch['instruments'] if model.embed_instrument else None)
    spec=out['inten_pred_end_to_end']['output'];frags=out['frags_pred']['fragment_count']
    rows=frags*batch['adduct_mass_shifts'].shape[1]*model.output_size
    valid=torch.arange(spec.shape[1],device=spec.device)[None,:]<rows[:,None]
    vals,ix=torch.topk(spec[:,:,1].masked_fill(~valid,float('-inf')),min(k,spec.shape[1]),dim=1)
    return spec[:,:,0].gather(1,ix),torch.where(torch.isfinite(vals),vals,0.),rows.clamp(max=ix.shape[1])


def domain(row,mode):
    if mode=='all':return True
    return row['adduct']=='[M+H]+' and row['instrument_type'] in {'Orbitrap','QTOF'} and row['collision_energy'] is not None

def write_input(root,queries,pools):
    root.mkdir();needed={q['candidate_pool_id'] for q in queries}
    (root/'queries.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in queries))
    (root/'candidate_pools.jsonl').write_text(''.join(json.dumps({'candidate_pool_id':p,'candidates':pools[p]})+'\n' for p in needed))
    m={'schema':'massspecgym-retrieval-input/v1','source':'public-input runtime partition','counts':{'queries':len(queries),'candidate_pools':len(needed)},'files':{n:sha256(root/n) for n in ['queries.jsonl','candidate_pools.jsonl']}}
    (root/'manifest.json').write_text(json.dumps(m)+'\n')

@torch.inference_mode()
def run(args):
    started=time.monotonic(); config=json.loads((ROOT/'model_config.json').read_text());manifest=json.loads((ROOT/'model_manifest.json').read_text())
    checkpoint=ROOT/manifest['checkpoint']['path']
    if sha256(checkpoint)!=manifest['checkpoint']['sha256']:raise ValueError('checkpoint checksum mismatch')
    queries=[json.loads(l) for l in (args.input_root/'queries.jsonl').open() if l.strip()]
    pools={p['candidate_pool_id']:p['candidates'] for p in (json.loads(l) for l in (args.input_root/'candidate_pools.jsonl').open() if l.strip())}
    obs=[observed(q) for q in queries]
    eligible=[domain(q,config['domain']) and obs[i][1].sum()>0 for i,q in enumerate(queries)]
    poolids={q['candidate_pool_id'] for i,q in enumerate(queries) if eligible[i]}
    workers=config.get('workers',8)
    # CPU chemistry and loader workers are started before any CUDA initialization.
    pool_items=((pid,pools[pid]) for pid in sorted(poolids))
    if workers:
        with ProcessPoolExecutor(max_workers=workers) as ex:supported=dict(ex.map(supported_pool,pool_items,chunksize=1))
    else:supported=dict(map(supported_pool,pool_items))
    for i,q in enumerate(queries):eligible[i]=eligible[i] and bool(supported.get(q['candidate_pool_id']))
    groups={};group_queries=[];entries=[];remaining=[]
    for i,q in enumerate(queries):
        if not eligible[i]:continue
        ce=q['collision_energy'];instrument=q['instrument_type'] if q['instrument_type'] in {'Orbitrap','QTOF'} else 'Unknown'
        key=(q['candidate_pool_id'],q['adduct'],instrument,ce)
        if key not in groups:
            gi=len(groups);groups[key]=gi;group_queries.append([]);remaining.append(len(supported[q['candidate_pool_id']]))
            energy=float('nan') if ce is None else float(ce)
            expert=int(domain(q,'released'))
            entries.extend((smi,gi,cidx,n,q['adduct'],instrument,energy,expert) for smi,cidx,n in supported[q['candidate_pool_id']])
        group_queries[groups[key]].append(i)
    entries.sort(key=lambda e:(e[7],e[3],e[0],e[4],e[1]))
    print(json.dumps({'event':'prepared','queries':len(queries),'simulator_queries':int(sum(eligible)),'unique_conditions':len(groups),'candidate_simulations':len(entries),'seconds':time.monotonic()-started}),flush=True)
    scores=np.full((len(queries),256),-1.,np.float32)
    original_scores=np.full_like(scores,-1.) if args.research_scores is not None else None
    energy_grid=config.get('missing_energy_grid',[])
    energy_adducts=config.get('missing_energy_adducts', ['[M+H]+','[M+Na]+'])
    if not isinstance(energy_adducts,list) or not energy_adducts or not set(energy_adducts)<=set(['[M+H]+','[M+Na]+']):raise ValueError('Invalid energy-marginalization adducts')
    original_weight=float(config.get('missing_energy_original_weight',.5))
    if not 0<=original_weight<=1:raise ValueError('Invalid missing-energy original weight')
    if energy_grid and (len(energy_grid)!=3 or not all(math.isfinite(float(e)) for e in energy_grid)):raise ValueError('Invalid fixed missing-energy grid')
    forward_evaluations=0
    mode=config.get("native_similarity","grid")
    if mode not in ["grid",*TOLERANCES]:raise ValueError("Unknown native similarity mode")
    alternatives={key:np.full_like(scores,-1.) for key in ["grid",*TOLERANCES]} if args.research_scores is not None else {}
    fallback_rows=queries; fallback={};inverse_scores=np.full(scores.shape,-np.inf,np.float32)
    if fallback_rows:
        with tempfile.TemporaryDirectory(prefix='massspec-fallback-') as tmp:
            tmp=Path(tmp);write_input(tmp/'input',fallback_rows,pools)
            subprocess.run(['bash',str(ROOT/'fallback/infer.sh'),str(tmp/'input'),str(tmp/'output'),'--internal-scores',str(tmp/'scores.npz')],check=True)
            with np.load(tmp/'scores.npz',allow_pickle=False) as exported:
                if exported['query_ids'].tolist()!=[q['query_id'] for q in queries] or exported['scores'].shape!=scores.shape:raise ValueError('Internal score alignment mismatch')
                inverse_scores=exported['scores'].copy()
            fallback={r['query_id']:r['ranking'] for r in (json.loads(l) for l in (tmp/'output/rankings.jsonl').open())}
    if entries:
        from ms_pred.glacier.joint_model import JointModel
        from ms_pred.glacier.dataset import TreeProcessor
        torch.set_num_threads(2);torch.set_float32_matmul_precision(config.get('matmul_precision','high'));torch.manual_seed(42)
        model=JointModel.load_from_checkpoint(checkpoint,map_location='cpu',weights_only=False);model.eval();model.freeze()
        asset=config['released_domain_asset'];other_checkpoint=ROOT/asset['path']
        if sha256(other_checkpoint)!=asset['sha256']:raise ValueError('Released expert checksum mismatch')
        other=JointModel.load_from_checkpoint(other_checkpoint,map_location='cpu',weights_only=False);other.eval();other.freeze()
        for attr in ['pe_embed_k','embed_elem_group','multi_hop_max_dist']:
            if getattr(model,attr)!=getattr(other,attr):raise ValueError('Expert feature configuration mismatch')
        models={0:model,1:other}
        processor=TreeProcessor(pe_embed_k=model.pe_embed_k,root_encode='graphormer',embed_elem_group=model.embed_elem_group,multi_hop_max_dist=model.multi_hop_max_dist)
        dataset=CandidateDataset(entries,processor,cache_size=config.get('feature_cache_per_worker',128))
        size=config.get('batch_size',64);batches=[];begin=0
        while begin<len(entries):
            end=begin+1
            while end<len(entries) and entries[end][7]==entries[begin][7]:end+=1
            batches.extend(range(i,min(i+size,end)) for i in range(begin,end,size));begin=end
        loader=DataLoader(dataset,batch_sampler=batches,num_workers=workers,collate_fn=collate,multiprocessing_context='fork' if workers else None,prefetch_factor=1 if workers else None)
        iterator=iter(loader);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        for network in models.values():network.to(device)
        obs_bins=torch.from_numpy(np.stack([x[0] for x in obs])).to(device);obs_probs=torch.from_numpy(np.stack([x[1] for x in obs])).to(device);obs_masses=torch.from_numpy(np.stack([x[2] for x in obs])).to(device)
        completed=0;next_progress=4096;deadline_reached=False
        for batch in iterator:
            if time.monotonic()-started>=config.get('simulation_deadline_seconds',16000):
                deadline_reached=True
                print(json.dumps({'event':'simulation_deadline','completed':completed,'total':len(entries),'seconds':time.monotonic()-started}),flush=True)
                break
            indices=batch['_indices']; completed+=len(batch['_errors'])
            for index in batch['_errors']:remaining[entries[index][1]]-=1
            if batch['_errors']:print(json.dumps({'event':'unsupported_feature_entries','count':len(batch['_errors'])}),flush=True)
            if not indices:continue
            batch=to_device(batch,device);m,v,c=predict_sparse(models[batch['_expert']],batch,config.get('sparse_k',100))
            forward_evaluations+=len(indices)
            assignments=[(b,q,entries[index][2]) for b,index in enumerate(indices) for q in group_queries[entries[index][1]]]
            a=np.asarray(assignments,np.int64);ar=torch.from_numpy(a[:,0]).to(device);aq=torch.from_numpy(a[:,1]).to(device)
            computed={}
            if mode=='grid' or alternatives:computed['grid']=entropy_overlap(m,v,c,obs_bins,obs_probs,ar,aq)
            tolerance_modes=list(TOLERANCES) if alternatives else ([mode] if mode!='grid' else [])
            if tolerance_modes:computed.update(entropy_tolerant(m,v,c,obs_masses,obs_probs,ar,aq,tolerance_modes))
            if original_scores is not None:
                original_scores[a[:,1],a[:,2]]=np.nan_to_num(computed[mode].cpu().numpy(),nan=-1.,posinf=-1.,neginf=-1.)
            adduct_selected=torch.tensor([entries[index][4] in energy_adducts for index in indices],device=device,dtype=torch.bool)
            missing=torch.isnan(batch['collision_engs'])
            apply_energy_blend=missing & adduct_selected
            if energy_grid and bool(missing.any()):
                average={key:torch.zeros_like(value) for key,value in computed.items()}
                for energy in energy_grid:
                    alternative_batch=dict(batch)
                    alternative_batch['collision_engs']=torch.where(missing,torch.full_like(batch['collision_engs'],float(energy)),batch['collision_engs'])
                    am,av,ac=predict_sparse(models[batch['_expert']],alternative_batch,config.get('sparse_k',100));forward_evaluations+=len(indices)
                    alternative={}
                    if mode=='grid' or alternatives:alternative['grid']=entropy_overlap(am,av,ac,obs_bins,obs_probs,ar,aq)
                    if tolerance_modes:alternative.update(entropy_tolerant(am,av,ac,obs_masses,obs_probs,ar,aq,tolerance_modes))
                    for key,value in alternative.items():average[key]+=value/len(energy_grid)
                # Preserve the original forward pass for every observed-energy query.
                computed={key:torch.where(apply_energy_blend[ar],original_weight*value+(1-original_weight)*average[key],value) for key,value in computed.items()}
            for key,value in computed.items():
                value=np.nan_to_num(value.cpu().numpy(),nan=-1.,posinf=-1.,neginf=-1.)
                if key==mode:scores[a[:,1],a[:,2]]=value
                if key in alternatives:alternatives[key][a[:,1],a[:,2]]=value
            for index in indices:remaining[entries[index][1]]-=1
            completed+=len(indices)
            if completed>=next_progress:
                print(json.dumps({'event':'simulated','candidates':completed,'total':len(entries),'seconds':time.monotonic()-started}),flush=True)
                next_progress=(completed//4096+1)*4096
        if hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
        del iterator,loader,model,other,models,network
        if completed!=len(entries) and not deadline_reached:raise RuntimeError('Incomplete simulation')
    incomplete={q for g,n in enumerate(remaining) if n for q in group_queries[g]}
    failed=[q for i,q in enumerate(queries) if eligible[i] and (i in incomplete or scores[i].max()<0)]
    missing_failed=[q for q in failed if q['query_id'] not in fallback]
    if missing_failed:
        with tempfile.TemporaryDirectory(prefix='massspec-unsupported-') as tmp:
            tmp=Path(tmp);write_input(tmp/'input',missing_failed,pools)
            subprocess.run(['bash',str(ROOT/'fallback/infer.sh'),str(tmp/'input'),str(tmp/'output')],check=True)
            fallback.update({r['query_id']:r['ranking'] for r in (json.loads(l) for l in (tmp/'output/rankings.jsonl').open())})
    failed_ids={q['query_id'] for q in failed}
    for i,q in enumerate(queries):
        if q['query_id'] in failed_ids:eligible[i]=False
    # All native and inverse forward calls are complete before this CPU-only gate.
    # Keep simulation calls, their ordering and RNG consumption unchanged.
    from fusion_gate_model import applies
    from candidate_fusion_gate_model import CandidateFusionGate
    from candidate_fusion_runtime import compute_weights
    gate_asset=config['fusion_gate_asset'];gate_path=ROOT/gate_asset['path']
    if sha256(gate_path)!=gate_asset['sha256']:raise ValueError('Fusion gate checksum mismatch')
    gate_state=torch.load(gate_path,map_location='cpu',weights_only=False)
    if gate_state['architecture']!='bounded-spectrum-candidate-aromatic-native-weight-v1':raise ValueError('Unknown candidate fusion gate')
    gate=CandidateFusionGate(gate_state['state_dict']['mean'],gate_state['state_dict']['scale'])
    gate.load_state_dict(gate_state['state_dict'],strict=True);gate.eval()
    fusion_weights=compute_weights(queries,pools,gate)
    if not np.isfinite(fusion_weights).all() or not ((fusion_weights>=.25)&(fusion_weights<=.75)).all():raise ValueError('Invalid fusion weights')
    # Preserve baseline scores and rankings before the separate graph stage.
    baseline_final_scores=np.full_like(inverse_scores,-np.inf);baseline_rankings=[]
    if True:
        for i,q in enumerate(queries):
            cs=pools[q['candidate_pool_id']];ids=[c['candidate_id'] for c in cs]
            if eligible[i]:
                native_weight=1. if domain(q,'released') else float(config.get('outside_native_weight',1.))
                if applies(q):native_weight=fusion_weights[i,:len(ids)]
                fused=native_weight*np.maximum(scores[i,:len(ids)],0.)+float(config['inverse_score_weight'])*np.where(np.isfinite(inverse_scores[i,:len(ids)]),inverse_scores[i,:len(ids)],0.)
                ranking=[ids[j] for j in sorted(range(len(ids)),key=lambda j:(-float(fused[j]),ids[j]))]
            else:ranking=fallback[q['query_id']]
            if len(ranking)!=len(ids) or set(ranking)!=set(ids):raise ValueError('Invalid ranking')
            baseline_final_scores[i,:len(ids)]=fused if eligible[i] else inverse_scores[i,:len(ids)]
            baseline_rankings.append(ranking)
    from graph_fragment_runtime import rerank
    final_rankings,graph_details=rerank(queries,pools,baseline_final_scores,baseline_rankings,config['graph_reranker'],ROOT)
    args.output_root.mkdir(parents=True,exist_ok=True);tmp=args.output_root/'rankings.jsonl.tmp'
    with tmp.open('w') as f:
        for q,ranking in zip(queries,final_rankings):
            ids=[c['candidate_id'] for c in pools[q['candidate_pool_id']]]
            if len(ranking)!=len(ids) or set(ranking)!=set(ids):raise ValueError('Invalid graph ranking')
            f.write(json.dumps({'query_id':q['query_id'],'ranking':ranking},separators=(',',':'))+'\n')
    os.replace(tmp,args.output_root/'rankings.jsonl')
    if args.research_scores is not None:
        args.research_scores.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.research_scores,scores=scores,inverse_scores=inverse_scores,eligible=np.asarray(eligible,dtype=bool),query_ids=np.asarray([q['query_id'] for q in queries]),native_original=original_scores,fusion_weights=fusion_weights,baseline_final_scores=baseline_final_scores,graph_positions=graph_details['positions'],graph_scores=graph_details['scores'],graph_usable=graph_details['usable'],**{'native_'+key:value for key,value in alternatives.items()})
    print(json.dumps({'event':'complete','elapsed_seconds':time.monotonic()-started,'queries':len(queries),'candidate_simulations':len(entries),'candidate_forward_evaluations':forward_evaluations,'missing_energy_grid':energy_grid,'missing_energy_adducts':energy_adducts}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input_root',type=Path);p.add_argument('output_root',type=Path);p.add_argument('--research-scores',type=Path,help='Development-only optional diagnostic outside the contracted output directory');run(p.parse_args())
