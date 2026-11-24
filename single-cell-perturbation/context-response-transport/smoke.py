"""Exercise the submitted trainer and predictor on a synthetic single-cell fixture."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def fixture(root):
    data = root / 'data' / 'train' / 'synthetic'
    data.mkdir(parents=True)
    genes = [f'DEMO{i:02}' for i in range(32)]
    targets = genes[:8]
    variables = pd.DataFrame({
        'ensembl_id': [f'ENS-SMOKE-{i}' for i in range(len(genes))],
        'control_mean_log1p_cp10k': np.linspace(2, 8, len(genes)),
        'control_sd_log1p_cp10k': np.ones(len(genes)),
        'control_mean_counts': np.arange(1, len(genes) + 1),
    }, index=genes)
    observations = pd.DataFrame({
        'is_control': [True] + [False] * len(targets),
        'n_cells': [80] + [24] * len(targets),
        'n_sig_genes_z': [0] + [4] * len(targets),
        'effect_l2_delta': [0.] + [.5] * len(targets),
        'target_ensembl': [''] + variables['ensembl_id'].iloc[:len(targets)].tolist(),
        'knockdown_frac': [0.] + [.4] * len(targets),
    }, index=['controls', *targets])
    rng = np.random.default_rng(12)
    pseudobulk = ad.AnnData(np.zeros((len(observations), len(genes))), obs=observations, var=variables)
    pseudobulk.layers['delta_log1p_cp10k'] = rng.normal(0, .2, size=pseudobulk.shape)
    pseudobulk.uns['n_control_cells'] = 80
    pseudobulk.write_h5ad(data / 'pseudobulk.h5ad')

    requests = root / 'input'
    requests.mkdir()
    counts = sparse.csr_matrix(rng.poisson(np.arange(1, len(genes) + 1), size=(20, len(genes))))
    ad.AnnData(counts, var=variables).write_h5ad(requests / 'basal.h5ad')
    request = {'request_id': 'r1', 'n_cells': 6, 'seed': 11, 'perturbation': {'target': targets[0]}}
    (requests / 'requests.jsonl').write_text(json.dumps(request) + '\n')


def main():
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='context-transport-smoke-') as directory:
        root = Path(directory)
        fixture(root)
        package = root / 'package'
        package.mkdir()
        for name in ('train.py', 'predict.py', 'config.json'):
            shutil.copy2(source / name, package / name)
        shutil.copytree(source / 'vcz', package / 'vcz')
        subprocess.run([sys.executable, str(package / 'train.py'), '--data', str(root / 'data'),
                        '--contexts', 'synthetic', '--out', str(package / 'model')], check=True)
        subprocess.run([sys.executable, str(package / 'predict.py'), str(root / 'input'),
                        str(root / 'output')], check=True)
        prediction = ad.read_h5ad(root / 'output' / 'predictions.h5ad')
        basal = ad.read_h5ad(root / 'input' / 'basal.h5ad')
        if prediction.shape != (6, 32) or not prediction.var_names.equals(basal.var_names):
            raise ValueError(f'Unexpected prediction shape or panel: {prediction.shape}')
        if set(prediction.obs['request_id']) != {'r1'}:
            raise ValueError('Missing prediction request identifier')
        if not np.isfinite(prediction.X.data).all() or (prediction.X.data < 0).any():
            raise ValueError('Prediction contains invalid counts')
    print('Synthetic fit, prediction and output checks passed.')


if __name__ == '__main__':
    main()
