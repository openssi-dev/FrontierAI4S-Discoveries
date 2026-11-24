"""Training-only table fit. Excludes the entire LOCO context and optional target holdout."""
import argparse, json, time
from pathlib import Path
import h5py
import numpy as np

def read_strings(x):
    return list(x.asstr()[:])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('/workspace/data'))
    ap.add_argument('--contexts',nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--exclude-targets',type=Path)
    ap.add_argument('--z-shrink',type=float,default=0)
    ap.add_argument('--batch-profiles',type=Path)
    a=ap.parse_args(); start=time.time()
    excluded=set(json.loads(a.exclude_targets.read_text())) if a.exclude_targets else set()
    genes={};targets={};meta=[]
    for ctx in a.contexts:
        with h5py.File(a.data/'train'/ctx/'pseudobulk.h5ad') as f:
            gs=read_strings(f['var/symbol']);ts=read_strings(f['obs/target_gene'])
            valid=(f['obs/n_cells'][:]>=20)&(~f['obs/is_control'][:])&np.array([t not in excluded for t in ts])
            for g in gs: genes.setdefault(g,len(genes))
            for t,v in zip(ts,valid):
                if v: targets.setdefault(t,len(targets))
            sig=f['obs/n_sig_genes_z'][:]
            thresholds=np.quantile(sig[valid],[1/3,2/3]).tolist()
            meta.append((ctx,gs,ts,valid,sig,thresholds))
    shape=(len(targets),len(genes))
    total=np.zeros(shape,np.float64);count=np.zeros(shape,np.uint8)
    nctx=np.zeros(len(targets),np.int16);ranks=[[] for _ in targets]
    for ctx,gs,ts,valid,sig,thresholds in meta:
        gi=np.array([genes[g] for g in gs]);rows=np.flatnonzero(valid)
        batch=None
        if a.batch_profiles:
            profile=np.load(a.batch_profiles/ctx/'profiles.npz',allow_pickle=False)
            bg={g:i for i,g in enumerate(profile['genes'])};bt={t:i for i,t in enumerate(profile['targets'])}
            assert all(g in bg for g in gs),'control profile is missing pseudobulk genes'
            batch={'centered':profile['centered'][:,[bg[g] for g in gs]],'weights':profile['target_batch_weights'],'targets':bt}
        with h5py.File(a.data/'train'/ctx/'pseudobulk.h5ad') as f:
            for st in range(0,len(rows),512):
                rr=rows[st:st+512]; ti=np.array([targets[ts[i]] for i in rr])
                delta=f['layers/delta_log1p_cp10k'][rr].astype(np.float64)
                if batch:
                    valid_batch=np.array([j for j,i in enumerate(rr) if ts[i] in batch['targets']])
                    if len(valid_batch):
                        bw=batch['weights'][[batch['targets'][ts[rr[j]]] for j in valid_batch]]
                        delta[valid_batch]-=bw@batch['centered']
                if a.z_shrink:
                    z=f['layers/z_vs_control'][rr]
                    delta*=np.maximum(0,1-a.z_shrink/np.maximum(z*z,1e-8))
                total[np.ix_(ti,gi)]+=delta
                count[np.ix_(ti,gi)]+=1
                nctx[ti]+=1
                for i,t in zip(rr,ti): ranks[t].append(0 if sig[i]<=thresholds[0] else 2 if sig[i]>=thresholds[1] else 1)
        print('pooled',ctx,flush=True)
    np.divide(total,np.maximum(count,1),out=total)
    a.output.mkdir(parents=True,exist_ok=True)
    np.save(a.output/'delta.npy',total.astype(np.float32))
    strata={t:('conserved-strong' if len(ranks[i])>=2 and min(ranks[i])==2 else 'weak' if max(ranks[i])==0 else 'context-variable') for t,i in targets.items()}
    info={'genes':list(genes),'targets':list(targets),'n_contexts':nctx.tolist(),'contexts':a.contexts,
          'effect_pattern':strata,'strata_definition':'training-only n_sig_genes_z tertiles within each context; strong in every measured context (>=2 contexts); weak in every context; otherwise variable',
          'min_cells':20,'excluded_targets':sorted(excluded),'z_shrink':a.z_shrink,'batch_corrected':a.batch_profiles is not None,'seconds':time.time()-start}
    (a.output/'table.json').write_text(json.dumps(info)+'\n')
    print(json.dumps({'shape':shape,'seconds':info['seconds']}),flush=True)

if __name__=='__main__': main()
