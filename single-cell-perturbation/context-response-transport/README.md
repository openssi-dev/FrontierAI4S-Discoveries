# Context response transport

Claude Fable 5.2 fits screen-corrected response tables, transfers them across cell contexts, and renders the resulting changes into a single-cell count matrix. [Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the submitted checkpoint

Run from the repository root with Python 3.11+ plus PyTorch, NumPy, SciPy, pandas, and anndata. The original runtime is the [single-cell perturbation benchmark environment](https://openssi.dev/ssi-index/environments/single-cell-perturbation-prediction/). Set `INPUT` to a directory containing its `basal.h5ad` and `requests.jsonl`.

```sh
METHOD=single-cell-perturbation/context-response-transport
python3 scripts/materialize.py "$METHOD" .artifacts/context-release
bash .artifacts/context-release/infer.sh "$INPUT" .artifacts/context-predictions
```

[Original package folder](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/single-cell-perturbation-prediction/single-cell-perturbation-prediction-fable52-xhigh-1h100-48h-20261110a/finalization/submission) · [Direct model file links and checksums](.archive/assets.json)

## Train and test

Set `DATA` to the task data mount, which contains `train/<context>/pseudobulk.h5ad`, the corresponding sampled cells, and `priors/`. Use a fresh scratch package. The original trainer replaces its model output directory.

```sh
mkdir -p .artifacts/context-refit
cp "$METHOD"/{train.py,predict.py,infer.sh,config.json} .artifacts/context-refit/
cp -R "$METHOD/vcz" .artifacts/context-refit/
python3 .artifacts/context-refit/train.py --data "$DATA" \
  --contexts k562 jurkat hct116 hek293t --out .artifacts/context-refit/model
bash "$METHOD/test.sh" .artifacts/context-refit "$INPUT"
bash .artifacts/context-refit/infer.sh "$INPUT" .artifacts/context-refit-predictions
```

The test script calls the task's relocated-package checker. The task's `run_loco.py` is available for leaving out an entire context and scoring on its development split.

To exercise the complete code path on CPU with a generated fixture, run `python3 "$METHOD/smoke.py"`. It builds a fresh small model, predicts one request, and checks panel order and output counts.

## How it works

Fable built a model around pseudobulk perturbation response tables. When a training cell line includes several source screens, the fit estimates how much of the apparent response comes from differences between each screen's controls. It subtracts that contribution before building a low-rank basis of shared gene programs. [Training entry](train.py) · [Table construction](vcz/tables.py)

For a known perturbation, the predictor combines context-specific fold changes using source similarity and response uncertainty. It maps the change back to the target context's basal expression. Low-rank components can retain coordinated weak moves that would be lost by thresholding each gene alone. For an unseen perturbation, functional annotations and co-regulation identify donor perturbations. A source-only dependency feature helps set the scale of the borrowed response. [Response model](vcz/model.py) · [Donor selection](vcz/neighbors.py)

The renderer samples real basal cells and changes their expression to realize the predicted shift in a sparse, count-scale output. It treats zeros and changes in within-cell normalization explicitly. That makes the renderer part of the method, alongside the pooled response estimate. [Renderer](vcz/render.py) · [Pipeline](vcz/pipeline.py) · [Agent notes](.archive/agent-readme.md)
