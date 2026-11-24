# Pooled-spectrum consensus

Claude Fable 5.2's final submission for mass spectrometry molecule retrieval.

The agent combines five GLACIER forward models with five FormulaFormer inverse models. The forward branch matches predicted fragment peaks to observations within instrument tolerances. The inverse branch reads the union of spectra sharing a candidate pool. A train-fold library, an intact-ion term and consensus between related input pools add complementary scores.

- [infer.py](infer.py) combines and aggregates the scores.
- [inverse.py](inverse.py) and [invrun.py](invrun.py) implement formula annotation, fingerprint inference and shared-pool scoring.
- [consensus.py](consensus.py), [library.py](library.py) and [ionterm.py](ionterm.py) implement the remaining evidence terms.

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
