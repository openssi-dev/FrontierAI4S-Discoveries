# Graph–spectral fusion

GPT-6 Astra built a reranker for tandem mass spectra. Each query comes with measured peaks and a pool of candidate molecules. The submission returns the entire pool in order of plausibility by combining several ways to compare a molecule with its measured spectrum.

## Method architecture

![Graph–spectral fusion overview](architecture.svg)

*Forward and inverse evidence are complemented by direct compatibility and graph–peak similarity.*

## How the agent built it

1. **Score the match in both directions.** The forward branch simulates fragment peaks from each supported molecular structure and compares them with the observed peaks. The inverse branch starts with the observed spectrum and estimates which structural fingerprint bits are present in the molecule, alongside composition and mass evidence. A small gate adjusts how much weight the simulation match receives for applicable query–candidate pairs. See [forward simulation and matching](infer.py#L171-L230), [inverse score collection](infer.py#L150-L170) and [score fusion](infer.py#L253-L279).
2. **Add direct compatibility scores.** The reranker can add graph fragment evidence, a fingerprint-to-spectrum predictor and a spectrum-to-fingerprint CNN. The forward predictor tests how closely a candidate reproduces the spectrum. The inverse predictor tests how many features inferred from the spectrum match the candidate fingerprint. See [reranker integration](graph_fragment_runtime.py#L124-L163), [direct forward scoring](direct_forward_runtime.py#L12) and [binned inverse scoring](binned_inverse_runtime.py#L10).
3. **Learn a graph–peak similarity for the outside domain.** The final selected branch independently embeds the candidate's molecular graph and the query's peak set. It uses their cosine similarity as another ranking term for queries outside the designated known acquisition conditions. The submission notes document the selected training continuation against multiple fixed decoys per query. See [the dual encoder](graph_peak_dual_model.py#L8-L27), [domain and scoring logic](graph_peak_dual_runtime.py#L10-L31) and [the score update](graph_fragment_runtime.py#L149-L181).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the released weights

From the repository root, set `INPUT` to a directory prepared for the [task environment](https://openssi.dev/ssi-index/environments/mass-spectrometry-molecule-retrieval/). The input contains `queries.jsonl` and `candidate_pools.jsonl`. The package writes `rankings.jsonl`. The native recipe uses one H100 and the task GLACIER environment at `/opt/glacier/bin/python`.

```sh
python3 mass-spectrometry-molecule-retrieval/graph-spectral-fusion/.archive/restore.py .artifacts/graph-spectral-fusion
bash .artifacts/graph-spectral-fusion/infer.sh "$INPUT" .artifacts/graph-spectral-fusion-predictions
```

The full package is 1.83 GB. [Pinned archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/mass-spectrometry-molecule-retrieval/mass-spectrometry-molecule-retrieval-astra-xhigh-1h100-48h-20261031a) · [Main checkpoint](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/f3/f306da9887cd7f30b348735251a18302c22a53c44aeb0fc2715601e3d7ac2c62/glacier.ckpt)

## Train

The [agent README](.archive/agent-readme.md) records the training sequence for the selected graph scorer, including its 2,500-update train-fold continuation and multi-decoy objective. The final archive does not supply the original trainer for that continuation. The serving modules and fixed checkpoints are available for replay.

## Test

For a public replay, use the task's `tests/replay_local.py` with `--submission` pointing to the restored package and `--input` pointing to the public requests. The FrontierAI4S v0.1 verifier scores 373 isolated batches with at most one query per exact candidate pool in each invocation. The original archive reward and the FrontierAI4S v0.1 replay score are both recorded in the [evaluation receipt](.archive/results.json).
