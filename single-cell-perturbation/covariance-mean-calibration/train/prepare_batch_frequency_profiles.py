"""Build source-specific frequency-shrunken batch corrections from mounted metadata."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:22])
import argparse,hashlib,json,time
from pathlib import Path
import h5py,numpy as np
R=Path(__file__).resolve().parent

def strings(node):
    if isinstance(node,h5py.Group):return node['categories'].asstr()[:][node['codes'][:]]
    return node.asstr()[:]

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def build(context,source,out):
    start=time.time();original=np.load(source/context/'profiles.npz');targets=original['targets'];centered=np.asarray(original['centered'],np.float64)
    with h5py.File(Path('/workspace/data/train')/context/'cells.h5ad') as f:
        target=strings(f['obs/target_gene']);batch=strings(f['obs/batch'])
    names,bc=np.unique(batch.astype(str),return_inverse=True);ts,tc=np.unique(target.astype(str),return_inverse=True)
    assert np.array_equal(ts,targets) and len(names)==len(centered)
    counts=np.bincount(tc*len(names)+bc,minlength=len(targets)*len(names)).reshape(len(targets),len(names));n=counts.sum(1)
    weight=counts/np.maximum(n[:,None],1)
    assert np.max(abs(weight-original['target_batch_weights']))<1e-7
    with h5py.File(Path('/workspace/data/train')/context/'pseudobulk.h5ad') as f:ns=dict(zip(f['obs/target_gene'].asstr()[:],f['obs/n_cells'][:]))
    n_full=np.array([ns.get(t,v) for t,v in zip(targets,n)]);assert np.all(n_full>=n)
    # A batch Gram matrix gives exactly the same trace quantities without
    # materializing a target-by-gene correction matrix.
    gram=centered@centered.T;norm2=np.maximum(np.sum((weight@gram)*weight,axis=1),0)
    spread=np.maximum(weight@np.diag(gram)-norm2,0)
    noise=spread/np.maximum(n-1,1)*np.maximum(1-n/np.maximum(n_full,1),0)
    factor=np.clip(1-noise/np.maximum(norm2,1e-20),0,1)
    pilot=R/'batch_frequency_preparation'/context/'sufficient_statistics.npz'
    parity=None
    if pilot.exists():
        old=np.load(pilot);assert np.array_equal(old['targets'],targets)
        parity=float(np.max(abs(factor-old['frequency_shrink'])));assert parity<1e-9
    arrays={k:original[k] for k in original.files};arrays['target_batch_weights']=arrays['target_batch_weights']*factor[:,None].astype(np.float32)
    arrays.update(frequency_shrink=factor.astype(np.float32),n_sampled=n,n_fullsource=n_full)
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'profiles.npz',**arrays)
    result={'context':context,'seconds':time.time()-start,'original_profile_sha256':file_hash(source/context/'profiles.npz'),
        'output_profile_sha256':file_hash(out/'profiles.npz'),'max_factor_error_vs_full_gene_pilot':parity,
        'definition':'Target correction weights are multiplied by a trace-noise shrinkage factor from sampled batch proportions and a finite-population correction. They are effective correction weights and intentionally are not renormalized to sum to one. Control offsets and their original shrinkage are unchanged.',
        'uses_perturbed_expression':False,'factor_quantiles':np.quantile(factor,[0,.1,.5,.9,1]).tolist()}
    (out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--contexts',nargs='+',default=['k562','jurkat','hct116','hek293t']);p.add_argument('--source',type=Path,default=R/'batch_profiles');p.add_argument('--output',type=Path,default=R/'batch_profiles_frequency');a=p.parse_args()
    for c in a.contexts:build(c,a.source,a.output/c)

if __name__=='__main__':main()
