# Context response transport

Claude Fable 5.2 fits screen-corrected response tables, transfers them across cell contexts, and renders the resulting changes into a single-cell count matrix. [Method walkthrough](research_summary.md) · [Archived measurement](results.json) · [Original submission description](submission/README.md)

## Predict with the submitted checkpoint

Run from the repository root with Python 3.11+ plus PyTorch, NumPy, SciPy, pandas, and anndata. The original runtime is the [single-cell perturbation benchmark environment](https://openssi.dev/ssi-index/environments/single-cell-perturbation-prediction/). Set `INPUT` to a directory containing its `basal.h5ad` and `requests.jsonl`.

```sh
METHOD=single-cell-perturbation/context-response-transport
python3 scripts/materialize.py "$METHOD" .artifacts/context-release
bash .artifacts/context-release/infer.sh "$INPUT" .artifacts/context-predictions
```

[Model files with checksums](assets.json)

## Train and test

Set `DATA` to the task data mount, which contains `train/<context>/pseudobulk.h5ad`, the corresponding sampled cells, and `priors/`. Use a fresh scratch package. The original trainer replaces its model output directory.

```sh
mkdir -p .artifacts/context-refit
cp -R "$METHOD/submission/." .artifacts/context-refit/
python3 .artifacts/context-refit/train.py --data "$DATA" \
  --contexts k562 jurkat hct116 hek293t --out .artifacts/context-refit/model
bash scripts/test-single-cell.sh .artifacts/context-refit "$INPUT"
bash .artifacts/context-refit/infer.sh "$INPUT" .artifacts/context-refit-predictions
```

The test script calls the task's relocated-package checker. The task's `run_loco.py` is available for leaving out an entire context and scoring on its development split.
