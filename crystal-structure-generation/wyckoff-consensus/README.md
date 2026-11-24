# Wyckoff consensus

Claude Fable 5.2 trains a composition-first crystal language model and searches for chemically plausible structures that recur across conditional draws. [Method walkthrough](research_summary.md) · [Archived measurement](results.json) · [Original submission description](submission/README.md)

## Predict with the submitted checkpoint

Run from the repository root. Set `INPUT` to a request directory with `requests.jsonl`. Use the [CrystalGen environment](https://openssi.dev/ssi-index/environments/crystal-structure-generation/) or Python with PyTorch, NumPy, pymatgen, spglib and safetensors. The target runtime uses CUDA.

```sh
METHOD=crystal-structure-generation/wyckoff-consensus
python3 scripts/materialize.py "$METHOD" .artifacts/wyckoff-release
bash .artifacts/wyckoff-release/generate.sh "$INPUT" .artifacts/wyckoff-output
```

[Original model weights](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/20/20be2595767eec024d482d7d298be6e6069721f50fa5bbb25915d65280e073dd/model.safetensors) · [Asset manifest](assets.json)

## Train and test

Set `MP20` to the task's MP-20 directory with `train.csv` and `val.csv`. Add pandas and joblib to the training environment. The recovered trainer uses the submitted token layout and model, then selects the checkpoint by validation likelihood. Export a fresh checkpoint with the released composition and geometry priors. Those priors are fitted to the exact MP-20 training CSV, which the exporter verifies.

```sh
bash "$METHOD/train.sh" "$MP20" .artifacts/wyckoff-fit
python3 "$METHOD/train/export.py" .artifacts/wyckoff-release .artifacts/wyckoff-fit .artifacts/wyckoff-refit
bash "$METHOD/test.sh" .artifacts/wyckoff-refit "$INPUT" .artifacts/wyckoff-test
```

The test driver invokes the benchmark's UMA relaxation and LeMat scorer in its configured container. The original priors fitting scripts are in [train/priors](train/priors/) and assume the benchmark directory layout. Source recovery is recorded in [train/SOURCE.md](train/SOURCE.md).
