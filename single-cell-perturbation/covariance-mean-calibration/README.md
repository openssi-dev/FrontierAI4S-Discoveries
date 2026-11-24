# Covariance and mean calibration

GPT-6 Astra transfers observed responses through the query's basal covariance and calibrates the count matrix it emits. This is the Astra comparison submission requested for this track. [Method walkthrough](research_summary.md) · [Archived measurement](results.json) · [Original submission description](submission/README.md)

## Predict with the submitted checkpoint

From the repository root, set `INPUT` to a benchmark single-cell request directory. The [task environment](https://openssi.dev/ssi-index/environments/single-cell-perturbation-prediction/) provides PyTorch, NumPy, SciPy, pandas, and anndata. The archived response banks account for most of the 7.78 GB package.

```sh
METHOD=single-cell-perturbation/covariance-mean-calibration
python3 scripts/materialize.py "$METHOD" .artifacts/covariance-release
bash .artifacts/covariance-release/infer.sh "$INPUT" .artifacts/covariance-predictions
bash scripts/test-single-cell.sh .artifacts/covariance-release "$INPUT"
```

[Model files with checksums](assets.json)

## Refit the response model

The recovered builders expect the original Linux/CUDA task data layout under `/workspace/data`. Prepare the batch-frequency profiles and semantic features with the scripts in [train](train/). Set `BATCH_PROFILES` to the directory containing per-context `profiles.npz` files and `SEMANTIC_FEATURES` to the directory containing `features.npy` and `features.json`:

```sh
bash "$METHOD/train.sh" "$BATCH_PROFILES" "$SEMANTIC_FEATURES" .artifacts/covariance-refit
bash scripts/test-single-cell.sh .artifacts/covariance-refit "$INPUT"
```

The refit driver rebuilds the source banks, GO prior, covariance fit, and semantic ridge. It reuses C72's archived calibration configuration. The source-validation experiments that originally selected this configuration use additional research-fold packages and control caches from the run. [Training source notes](train/SOURCE.md)
