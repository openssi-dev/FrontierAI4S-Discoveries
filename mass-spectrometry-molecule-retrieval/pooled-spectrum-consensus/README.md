# Pooled-spectrum consensus

Claude Fable 5.2 built a molecule ranker that combines simulated fragments, fingerprints inferred from observed peaks, and evidence from related spectra. Each query provides a tandem mass spectrum and a candidate pool. The final submission returns a ranked list for each query.

## Method architecture

![Pooled-spectrum consensus overview](architecture.svg)

*Consensus combines compatible observations rather than treating every measurement independently.*

## How the agent built it

1. **Compare measured fragments to simulated fragments.** Five scratch-trained GLACIER models simulate the spectrum expected from each supported molecule under the instrument, adduct and collision-energy conditions. The ranker assigns predicted peaks to nearby observed peaks within an instrument-specific mass tolerance. Unmatched predicted intensity goes into a separate bin, so extra simulated peaks count against the match. See [forward simulation](infer.py#L312), [peak matching](infer.py#L409-L444) and [ensemble distance calculation](infer.py#L446).
2. **Infer fingerprints from the candidate formula and observed peaks.** The inverse branch merges compatible observations of a shared candidate pool. For each hypothesized formula, it annotates peaks with possible fragment subformulas and runs five learned FormulaFormer models. Their predictions are compared with the fingerprints of the candidate molecules. See [pool spectrum merging](invrun.py#L60-L126), [fragment annotation](inverse.py#L160-L172), [FormulaFormer](inverse.py#L207) and [candidate distances](inverse.py#L263).
3. **Combine evidence across spectra.** A training-fold library contributes matches to measured spectra, and an intact-ion term adds evidence based on the expected mass of an unfragmented ion. The consensus step can also transfer candidate evidence between related pools in the same input batch. After fusion, the submission aggregates evidence within a pool and writes complete rankings. See [library scoring](library.py#L125), [the intact-ion term](ionterm.py#L71), [cross-pool consensus](consensus.py#L66) and [pool aggregation](infer.py#L592-L611).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the released weights

From the repository root, set `INPUT` to a directory prepared for the [task environment](https://openssi.dev/ssi-index/environments/mass-spectrometry-molecule-retrieval/). The input contains `queries.jsonl` and `candidate_pools.jsonl`. The package writes `rankings.jsonl`. Use the task GLACIER runtime. Pass the deployment batch intact because the shared-pool and cross-pool terms use other spectra in that batch.

```sh
python3 mass-spectrometry-molecule-retrieval/pooled-spectrum-consensus/.archive/restore.py .artifacts/pooled-spectrum-consensus
bash .artifacts/pooled-spectrum-consensus/infer.sh "$INPUT" .artifacts/pooled-spectrum-consensus-predictions
```

The full package is 1.87 GB. [Pinned archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/mass-spectrometry-molecule-retrieval/mass-spectrometry-molecule-retrieval-fable52-xhigh-1h100-48h-20261110a) · [Main checkpoint](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/98/983068f579f829c65c3f3f63d33319876c383c3150834a6729354d4972a8ce6c/model.pt)

## Train

The forward preparation and trainer are in [training/prepare_all.py](training/prepare_all.py) and [training/train.py](training/train.py). The inverse pipeline uses [training/inv/prepare_inv.py](training/inv/prepare_inv.py), [training/inv/train_inv.py](training/inv/train_inv.py) and a mixture of measured, supplied synthetic and self-simulated spectra. [Training recipes](training/recipes/) identify the selected runs. The rebuilt ensemble depends on the benchmark train fold, the task-supplied synthetic corpus, generated caches and the restored GLACIER vendor code. See the [agent's model and training notes](.archive/agent-readme.md#model) before launching those jobs.

## Test

For a public replay, use the task's `tests/replay_local.py` with `--submission` pointing to the restored package and `--input` pointing to the public requests. The FrontierAI4S v0.1 verifier scores 373 isolated batches with at most one query per exact candidate pool in each invocation. The original archive reward and the FrontierAI4S v0.1 replay score are both recorded in the [evaluation receipt](.archive/results.json).
