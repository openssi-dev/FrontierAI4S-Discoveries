# Graph–spectral fusion

GPT-6 Astra's final submission for mass spectrometry molecule retrieval.

The retrieval pipeline fuses forward simulations, inverse fingerprint encoders, adduct and mass evidence, and learned graph–spectrum scores over a candidate pool. It includes compatibility terms from a direct spectrum predictor and a binned inverse CNN. The selected outside-candidate scorer is a graph/peak dual encoder trained with multiple fixed decoys per query.

- [infer.py](infer.py) stages the scorers and fuses their outputs.
- [graph_peak_dual_model.py](graph_peak_dual_model.py) and [graph_peak_dual_runtime.py](graph_peak_dual_runtime.py) embed candidate graphs and spectra for ranking.
- [direct_forward_runtime.py](direct_forward_runtime.py), [binned_inverse_runtime.py](binned_inverse_runtime.py) and [candidate_fusion_runtime.py](candidate_fusion_runtime.py) implement the other learned scores.
- [fallback/](fallback/) contains the packaged fingerprint, composition and spectral-neighbor branch.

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
