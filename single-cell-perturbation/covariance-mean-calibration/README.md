# Covariance and mean calibration

GPT-6 Astra built this comparison submission for the single-cell CRISPRi benchmark. Given basal cells and requested gene knockdowns, it estimates a target-specific expression shift and then adjusts the emitted cells so that their aggregate expression better matches that shift.

## Method architecture

![Covariance and mean calibration overview](architecture.svg)

*Conceptual overview of the prediction and calibration stages.*

## How the agent built it

1. **Adapt measured responses to the new cells.** For a target present in training, the method weights responses from different source contexts using their affinity to the new basal profile, including expression and gene coverage. It also uses the difference between source and query basal covariance to correct the downstream response while preserving the target's own knockdown. See [source weighting and correction](mixture.py#L67-L108) and [covariance transport](covariance.py#L18).
2. **Estimate responses for unseen targets.** The predictor looks up similar genes by Gene Ontology (GO) annotations and borrows their measured responses. A fitted semantic ridge model adds a correction using packaged protein embeddings, GO and dependency features. Requests without a usable response can fall back to direct knockdown or sampled basal cells. See [the GO and ridge branches](predict.py#L83-L133) and [the semantic response model](semantic_ridge.py#L6).
3. **Calibrate the realized count matrix.** The predictor applies the shift in normalized expression space and converts the sampled cells back to counts. A bounded optimization then rescales gene counts to move the realized population means toward the target means. It preserves zero entries and excludes the directly perturbed gene from this correction. See [expression-to-count conversion](predict.py#L168-L194), [the calibration target and CPU/GPU selection](mean_calibration_model.py#L16-L23) and [the sparse solver](count_mean_calibration_cpu.py#L9).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the submitted checkpoint

From the repository root, set `INPUT` to a benchmark single-cell request directory. The [task environment](https://openssi.dev/ssi-index/environments/single-cell-perturbation-prediction/) provides PyTorch, NumPy, SciPy, pandas, and anndata. The archived response banks account for most of the 7.78 GB package.

```sh
METHOD=single-cell-perturbation/covariance-mean-calibration
python3 "$METHOD/.archive/restore.py" .artifacts/covariance-release
bash .artifacts/covariance-release/infer.sh "$INPUT" .artifacts/covariance-predictions
bash "$METHOD/test.sh" .artifacts/covariance-release "$INPUT"
```

[Original package folder](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/single-cell-perturbation-prediction/single-cell-perturbation-prediction-astra-xhigh-1h100-48h-20261020b/finalization/submission) · [Direct model file links and checksums](.archive/assets.json)

## Refit the response model

The recovered builders expect the original Linux/CUDA task data layout under `/workspace/data`. Prepare the batch-frequency profiles and semantic features with the scripts in [train](train/). Set `BATCH_PROFILES` to the directory containing per-context `profiles.npz` files and `SEMANTIC_FEATURES` to the directory containing `features.npy` and `features.json`:

```sh
bash "$METHOD/train.sh" "$BATCH_PROFILES" "$SEMANTIC_FEATURES" .artifacts/covariance-refit
bash "$METHOD/test.sh" .artifacts/covariance-refit "$INPUT"
```

The refit driver rebuilds the source banks, GO prior, covariance fit, and semantic ridge. It reuses C72's archived calibration configuration. The source-validation experiments that originally selected this configuration use additional research-fold packages and control caches from the run. [Training source notes](train/SOURCE.md)

## How it works

Astra fits source-context response banks and uses basal expression similarity to select their mixture. It rescales downstream changes using basal gene availability. In a rank-64 response space it then whitens source responses and recolors them with the query's baseline covariance. This changes the direction of selected coordinated responses while preserving the direct target component. [Source mixture](mixture.py) · [Covariance transport](covariance.py)

For unseen targets, the model averages response vectors from Gene Ontology neighbors and adds a rank-128 ridge residual over protein, ontology, and dependency features. The generator shifts sampled basal cells in log-normalized space with a mixture of additive and multiplicative changes. [Semantic residual](semantic_ridge.py) · [Inference path](predict.py)

The final C72 iteration extends bounded count calibration from known targets to unseen targets that have a transferable response. It jointly adjusts per-gene count multipliers so the normalized population mean moves towards the predicted response. Multipliers preserve zero entries and the direct target's count. The underlying response arrays carried over from the earlier calibration package. [Calibration](count_mean_calibration_gpu.py) · [Agent notes](.archive/agent-readme.md)
