"""A fixed semantic residual around GO transfer for unseen perturbation targets."""
import json
from pathlib import Path
import numpy as np

class SemanticRidgeResponse:
    def __init__(self,package):
        p=Path(package);self.meta=json.loads((p/'semantic_ridge.json').read_text())
        self.active=self.meta['active'];self.lookup={g:i for i,g in enumerate(self.meta['feature_genes'])}
        self.output_index={g:i for i,g in enumerate(self.meta['output_genes'])}
        if self.active:
            self.features=np.load(p/'semantic_ridge_features.npy',mmap_mode='r')
            self.basis=np.load(p/'semantic_ridge_basis.npy',mmap_mode='r')
            weights=np.load(p/'semantic_ridge_weights.npz')
            self.mean=weights['feature_mean'];self.scale=weights['feature_scale']
            self.coefficients=weights['coefficients'];self.intercept=weights['label_mean']

    def predict(self,target):
        if not self.active or target not in self.lookup:return None
        x=(np.asarray(self.features[self.lookup[target]],np.float64)-self.mean)/self.scale
        coordinates=x@self.coefficients+self.intercept
        residual=np.asarray(coordinates@self.basis,np.float32)
        if target in self.output_index:residual[self.output_index[target]]=0.
        return residual
