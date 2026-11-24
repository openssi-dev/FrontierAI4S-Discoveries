"""Package a fixed GO kernel and conservative neighbor transfer for unseen targets."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True)
    ap.add_argument('--annotations',type=Path,default=Path('/workspace/data/priors/go_annotations.tsv.gz'))
    a=ap.parse_args();meta=json.loads((a.package/'table.json').read_text())
    df=pd.read_csv(a.annotations,sep='\t').drop_duplicates(['symbol','go_id'])
    # Broad terms carry little specificity; retain complexes and biological processes.
    df=df[df.aspect.isin(['P','C'])]
    counts=df.groupby('go_id').symbol.nunique();terms=set(counts[(counts>=3)&(counts<=500)].index)
    df=df[df.go_id.isin(terms)]
    genes=sorted(set(df.symbol));terms=sorted(terms);gi={g:i for i,g in enumerate(genes)};ti={t:i for i,t in enumerate(terms)}
    rr=df.symbol.map(gi).to_numpy();cc=df.go_id.map(ti).to_numpy()
    w=np.sqrt(np.log1p(len(genes)/counts.loc[df.go_id].to_numpy())).astype(np.float32)
    x=sparse.csr_matrix((w,(rr,cc)),shape=(len(genes),len(terms)))
    norm=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel());x=sparse.diags(1/np.maximum(norm,1e-8))@x
    x=x.tocsr();sparse.save_npz(a.package/'go_features.npz',x)
    config={'genes':genes,'terms':terms,'aspects':['P','C'],'min_genes_per_term':3,'max_genes_per_term':500,
            'weight':'sqrt(log(1+N/term_gene_count)), l2 row normalized','neighbors':8,'min_similarity':0.2,
            'similarity_power':4.,'neighbor_amplitude':0.5,'unknown_count_knockdown':0.2}
    (a.package/'go.json').write_text(json.dumps(config)+'\n')
    print(json.dumps({'genes':len(genes),'terms':len(terms),'nnz':x.nnz,'known_coverage':sum(t in gi for t in meta['targets'])}),flush=True)

if __name__=='__main__':main()
