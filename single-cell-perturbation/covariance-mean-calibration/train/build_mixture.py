"""Fit two source-affinity coefficients on inner context-holdout prediction tasks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,itertools,json,sys,time
from pathlib import Path
import h5py,numpy as np,torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True)
    p.add_argument('--batch-profiles',type=Path)
    p.add_argument('--se-controls',type=Path)
    p.add_argument('--data',type=Path,default=Path('/workspace/data'));a=p.parse_args();start=time.time()
    sys.path.insert(0,str(a.package));from mixture import profile_distance,cosine_distance
    meta=json.loads((a.package/'table.json').read_text());excluded=set(meta.get('excluded_targets',[]))
    if meta.get('batch_corrected',False) and not a.batch_profiles:raise ValueError('Corrected source table requires matching batch profiles')
    sources=[];banks=[]
    for k,c in enumerate(meta['contexts']):
        with h5py.File(a.data/'train'/c/'pseudobulk.h5ad') as f:
            genes=list(f['var/symbol'].asstr()[:]);all_t=list(f['obs/target_gene'].asstr()[:]);n=f['obs/n_cells'][:]
            rows=np.flatnonzero((n>=20)&~f['obs/is_control'][:]&np.array([t not in excluded for t in all_t]))
            targets=[all_t[i] for i in rows];mu=f['var/control_mean_log1p_cp10k'][:]
            delta_file=f'source_{k}_delta.npy';mean_file=f'source_{k}_basal.npy'
            delta=f['layers/delta_log1p_cp10k'][rows]
            if a.batch_profiles:
                profile=np.load(a.batch_profiles/c/'profiles.npz',allow_pickle=False)
                bg={g:i for i,g in enumerate(profile['genes'])};bt={t:i for i,t in enumerate(profile['targets'])}
                centered=profile['centered'][:,[bg[g] for g in genes]];delta=delta.astype(np.float64)
                for begin in range(0,len(rows),512):
                    rr=np.array([j for j in range(begin,min(begin+512,len(rows))) if targets[j] in bt])
                    if len(rr):delta[rr]-=profile['target_batch_weights'][[bt[targets[j]] for j in rr]]@centered
            np.save(a.package/delta_file,delta);np.save(a.package/mean_file,mu)
            s={'context':c,'genes':genes,'targets':targets,'delta_file':delta_file,'mean_file':mean_file}
            if a.se_controls:
                s['se_mean_file']=f'source_{k}_se_basal.npy'
                np.save(a.package/s['se_mean_file'],np.load(a.se_controls/c/'control_mean.npy')[:2048])
            sources.append(s);banks.append({'g':{v:i for i,v in enumerate(genes)},'t':{v:i for i,v in enumerate(targets)},
                'mu':mu,'n':n[rows],'delta':np.load(a.package/delta_file,mmap_mode='r')})
        print('source bank',c,flush=True)
    distances={}
    for i,j in itertools.combinations(range(len(banks)),2):
        b,c=banks[i],banks[j];gs=sorted(set(b['g'])&set(c['g']))
        if a.se_controls:d=cosine_distance(np.load(a.package/sources[i]['se_mean_file']),np.load(a.package/sources[j]['se_mean_file']))
        else:d=profile_distance(b['mu'][[b['g'][g] for g in gs]],c['mu'][[c['g'][g] for g in gs]])
        distances[i,j]=distances[j,i]=d
    features=[];grams=[];weights=[];groups=[]
    for triple in itertools.combinations(range(len(banks)),3):
        selected=[banks[i] for i in triple]
        genes=sorted(set.intersection(*(set(b['g']) for b in selected)))
        targets=sorted(set.intersection(*(set(b['t']) for b in selected)))
        ds=[];expr=[];ns=[]
        for b in selected:
            rr=[b['t'][t] for t in targets];cc=[b['g'][g] for g in genes]
            ds.append(np.asarray(b['delta'][np.ix_(rr,cc)]));ns.append(b['n'][rr])
            expr.append(np.array([b['mu'][b['g'][t]] if t in b['g'] else np.nan for t in targets]))
        gram=np.empty((3,3,len(targets)),np.float64)
        for i in range(3):
            for j in range(i,3):gram[i,j]=gram[j,i]=np.einsum('ij,ij->i',ds[i],ds[j],dtype=np.float64)
        expr=np.array(expr)
        for q in range(3):
            s=[j for j in range(3) if j!=q];f=np.zeros((len(targets),2,2),np.float64)
            for j,src in enumerate(s):
                f[:,j,0]=distances[triple[q],triple[src]]
                f[:,j,1]=np.clip(np.abs(np.log((expr[q]+.05)/(expr[src]+.05))),0,3)
            valid=np.isfinite(f[:,:,1]);v=np.where(valid,f[:,:,1],0).sum(1)/np.maximum(valid.sum(1),1)
            for j in range(2):f[~valid[:,j],j,1]=v[~valid[:,j]]
            g=np.stack([gram[s[0],s[0]],gram[s[1],s[1]],gram[s[0],s[1]],gram[q,s[0]],gram[q,s[1]],gram[q,q]],axis=1)
            reliability=ns[q]/(ns[q]+100)
            base=.25*g[:,0]+.25*g[:,1]+.5*g[:,2]-g[:,3]-g[:,4]+g[:,5]
            normalizer=max(float(np.sum(base*reliability)),1e-12)
            features.append(f);grams.append(g);weights.append(reliability/normalizer)
            groups.append({'triple':[meta['contexts'][i] for i in triple],'query':meta['contexts'][triple[q]],'targets':len(targets),
                'genes':len(genes),'baseline_mse_per_gene':float(np.sum(base*reliability)/reliability.sum()/len(genes))})
    features=np.concatenate(features);gram=np.concatenate(grams);weight=np.concatenate(weights)/len(groups)
    scales=np.maximum(np.median(features.reshape(-1,2),axis=0),[1e-3,.1]);features/=scales
    np.savez_compressed(a.package.parent/'mixture_training_view.npz',features=features,gram=gram,weight=weight,scales=scales)
    torch.set_num_threads(1);torch.manual_seed(20261021)
    F=torch.tensor(features,dtype=torch.float64);G=torch.tensor(gram,dtype=torch.float64);W=torch.tensor(weight,dtype=torch.float64)
    parameter=torch.nn.Parameter(torch.full((2,),-2.,dtype=torch.float64));opt=torch.optim.Adam([parameter],lr=.05)
    curve=[];floor=.2
    for step in range(301):
        beta=torch.nn.functional.softplus(parameter);prob=torch.softmax(-(F*beta).sum(-1),dim=1)*(1-floor)+floor/2
        x,y=prob[:,0],prob[:,1]
        errors=x*x*G[:,0]+y*y*G[:,1]+2*x*y*G[:,2]-2*x*G[:,3]-2*y*G[:,4]+G[:,5]
        mse=(W*errors).sum();loss=mse+.01*(beta*beta).sum()
        if step%10==0:curve.append({'step':step,'relative_mse':float(mse.detach()),'objective':float(loss.detach()),'beta':beta.detach().tolist()})
        if step<300:opt.zero_grad();loss.backward();opt.step()
    coeff=beta.detach().numpy();fallback=float(mse.detach())>=.999
    torch.save({'parameter':parameter.detach().cpu(),'optimizer':opt.state_dict(),'step':300,
                'rng_state':torch.get_rng_state(),'seed':20261021},a.package.parent/'mixture_optimizer.pt')
    if fallback:coeff[:]=0
    output={'sources':sources,'beta':coeff.tolist(),'feature_scales':scales.tolist(),'uniform_floor':floor,
        'features':['basal profile Pearson distance on shared genes','absolute basal target log-expression ratio, offset .05, clipped at 3'],
        'seed':20261021,'fallback_to_uniform':fallback,'inner_relative_mse':float(mse.detach()),'penalty':.01,
        'training_groups':groups,'seconds':time.time()-start,'steps':300,'learning_rate':.05}
    output['batch_corrected']=a.batch_profiles is not None
    output['distance_method']='se_basal_cosine' if a.se_controls else 'gene_profile_pearson'
    if a.se_controls:output['features'][0]='cosine distance between means of frozen SE biological embeddings (first 2048 dimensions)'
    (a.package/'mixture.json').write_text(json.dumps(output)+'\n')
    (a.package.parent/'mixture_curve.json').write_text(json.dumps(curve,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ['sources','training_groups']}),flush=True)

if __name__=='__main__':main()
