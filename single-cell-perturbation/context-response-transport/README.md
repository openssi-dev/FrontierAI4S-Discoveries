# Context response transport

Claude Fable 5.2 built a two-stage predictor for the single-cell CRISPRi benchmark. Given unperturbed cells from a new context and a list of requested gene knockdowns, it first predicts the average expression shift for each target, then turns that shift into a matrix of predicted individual cells.

## Method architecture

![Context response transport overview](architecture.svg)

*Conceptual overview of the two-stage predictor.*

## How the agent built it

1. **Measure clean responses in the training contexts.** For each target and training context, the agent estimates a pseudobulk response, meaning the average change across sampled cells. When a training context combines screens with different control profiles, it subtracts the shift caused by differences in screen composition. It also fits low-rank gene programs to capture groups of genes that respond together. See [screen-matched controls](vcz/tables.py#L30), [per-context tables](vcz/tables.py#L162-L195) and [low-rank fitting](vcz/tables.py#L197-L231).
2. **Transfer the response to the new basal expression profile.** For measured targets, the predictor pools training-context estimates using uncertainty weights and represents effects as regularized fold changes. This lets the same effect scale with a gene's baseline expression in the new cells. For unmeasured targets, it estimates a response from neighboring targets and training-derived similarities. See [combining context responses](vcz/model.py#L186), [shift estimation and the unseen-target branch](vcz/model.py#L410-L493) and [neighbor transfer](vcz/model.py#L740).
3. **Render predicted single cells.** The renderer starts from basal gene distributions and uses expression quantiles to fit new marginals to the target means. The pipeline samples basal rows for each request, converts the rendered profiles back to the sampled cells' count scale, and writes a sparse AnnData matrix in the original gene order. See [marginal fitting](vcz/render.py#L64-L80), [cell rendering](vcz/render.py#L327) and [count-scale output](vcz/pipeline.py#L153-L193).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the submitted checkpoint

Run from the repository root with Python 3.11+ plus PyTorch, NumPy, SciPy, pandas, and anndata. The original runtime is the [single-cell perturbation benchmark environment](https://openssi.dev/ssi-index/environments/single-cell-perturbation-prediction/). Set `INPUT` to a directory containing its `basal.h5ad` and `requests.jsonl`.

```sh
METHOD=single-cell-perturbation/context-response-transport
python3 "$METHOD/.archive/restore.py" .artifacts/context-release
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
