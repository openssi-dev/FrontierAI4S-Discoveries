# Wyckoff consensus

Claude Fable 5.2 built a crystal generator that proposes a chemical formula, samples several structures for that formula, and looks for a structure that comes up repeatedly. The task starts with a request for a set of crystals and ends with CIF files containing lattice parameters and atomic positions.

## Method architecture

![Wyckoff consensus overview](architecture.svg)

*Multiple geometry samples for a fixed composition are grouped to select a recurring structure.*

## How the agent built it

1. **Represent a crystal as a sequence.** The agent trained a decoder-only transformer from scratch on MP-20. Its training sequence starts with the elements and their counts, followed by a space group, symmetry sites, representative coordinates and lattice parameters. A Wyckoff site specifies a set of positions related by the space group's symmetry, so the model can predict one representative instead of listing every atom. See [the crystal tokenizer](tokens.py#L115-L142), [the transformer](model.py#L88) and [the training loss](train/train.py#L18-L43).
2. **Propose formulas before geometry.** At inference the model first samples elements and stoichiometry. The proposal stage checks for repeated or training-set formulas and uses a fitted oxidation-state prior to favor chemically plausible, charge-neutral compositions. It then holds the accepted element counts fixed while sampling multiple structures for each formula. See [composition selection](generate.py#L343), [oxidation-state scoring](filters.py#L210) and [conditional resampling](generate.py#L716-L730).
3. **Select by agreement across samples.** The agent groups the draws by their symmetry-site arrangement, then uses a structure matcher to merge equivalent settings among frequent arrangements. It tries high-likelihood members of the winning cluster against geometry and bond checks. The frequency of a structure across independent draws therefore helps decide which candidate to write. See [consensus selection](generate.py#L550-L627) and [structure filters](generate.py#L264-L301).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the submitted checkpoint

Run from the repository root. Set `INPUT` to a request directory with `requests.jsonl`. Use the [CrystalGen environment](https://openssi.dev/ssi-index/environments/crystal-structure-generation/) or Python with PyTorch, NumPy, pymatgen, spglib and safetensors. The target runtime uses CUDA.

```sh
METHOD=crystal-structure-generation/wyckoff-consensus
python3 "$METHOD/.archive/restore.py" .artifacts/wyckoff-release
bash .artifacts/wyckoff-release/generate.sh "$INPUT" .artifacts/wyckoff-output
```

[Original model weights](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/20/20be2595767eec024d482d7d298be6e6069721f50fa5bbb25915d65280e073dd/model.safetensors) · [Asset manifest](.archive/assets.json)

## Train and test

Set `MP20` to the task's MP-20 directory with `train.csv` and `val.csv`. Add pandas and joblib to the training environment. The recovered trainer uses the submitted token layout and model, then selects the checkpoint by validation likelihood. Export a fresh checkpoint with the released composition and geometry priors. Those priors are fitted to the exact MP-20 training CSV, which the exporter verifies.

```sh
bash "$METHOD/train.sh" "$MP20" .artifacts/wyckoff-fit
python3 "$METHOD/train/export.py" .artifacts/wyckoff-release .artifacts/wyckoff-fit .artifacts/wyckoff-refit
bash "$METHOD/test.sh" .artifacts/wyckoff-refit "$INPUT" .artifacts/wyckoff-test
```

The test driver invokes the benchmark's UMA relaxation and LeMat scorer in its configured container. The original priors fitting scripts are in [train/priors](train/priors/) and assume the benchmark directory layout. Source recovery is recorded in [train/SOURCE.md](train/SOURCE.md).

## How it works

Fable built a 12-layer decoder-only Transformer trained from random initialization on MP-20. Its sequence starts with the number of elements and their counts in the primitive cell, then describes the space group, occupied Wyckoff orbits, coordinates, and lattice. The same checkpoint proposes compositions and completes a structure when held to a particular composition. [Model](model.py) · [Tokens](tokens.py) · [Trainer](train/train.py)

The generator searches mostly five-element compositions. It rejects training formulas, checks charge neutrality with learned oxidation-state priors, and draws 16 structures per candidate composition. It groups structures by space group and Wyckoff assignment and merges equivalent settings. The size of the largest group is a measure of model agreement. Geometric, prototype, and bond-valence checks then determine whether the candidate is accepted or held back. [Sampling](sample.py) · [Chemical and geometric filters](filters.py)

The final checkpoint added repeated examinations of held-back formulas. The generator ranks a formula using the consistency of its screening results across repeated draws, then writes its best structure. Before writing the CIF it can double a small cell and add a slight random displacement so the evaluator's later relaxation can access symmetry-breaking distortions. The method concentrates on a limited family of compositions and prototypes, with double perovskites forming much of the development output. [Candidate search](generate.py) · [Agent notes](.archive/agent-readme.md)
