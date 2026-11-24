# Leakage-aware transfer matrix

Claude Fable 5.2's final submission for surface code decoding.

This decoder runs GPU transfer-matrix recurrences over detector error mechanisms. A hidden Markov model extracts per-shot leakage features that shift mechanism priors. Distance-3 cases use an exact joint decoder. Distance-5 cases combine separate basis recurrences through a pivot-tree mixture, with a joint mixture pass for ambiguous shots.

- [src/tmdec/leak.py](src/tmdec/leak.py) computes leakage features, and [src/tmdec/seq2.py](src/tmdec/seq2.py) runs the distance-3 recurrence.
- [src/tmdec/pmix.py](src/tmdec/pmix.py) and [src/tmdec/ffmix.py](src/tmdec/ffmix.py) implement the distance-5 stages.
- [src/tmdec/infer.py](src/tmdec/infer.py) groups conditions, runs the decoder and writes predictions.

## Predict with the released weights

From the repository root, set `INPUT` to a directory prepared for the [task environment](https://openssi.dev/ssi-index/environments/surface-code-decoding/). Use the benchmark JAX/CUDA runtime and the pins in [requirements.lock](requirements.lock). The input contains the detector streams and condition metadata.

```sh
python3 surface-code-decoding/leakage-aware-transfer-matrix/.archive/restore.py .artifacts/leakage-aware-transfer-matrix
bash .artifacts/leakage-aware-transfer-matrix/infer.sh "$INPUT" .artifacts/leakage-aware-transfer-matrix-predictions
```

The full package is 6.6 MB. [Pinned archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/surface-code-decoding/surface-code-decoding-fable52-xhigh-1h100-48h-20261110a)

## Train

[Training provenance](training_provenance.json) records the initial detector priors, trained logit offsets, HMM parameters and split choices. It distinguishes the distance-3 training fit and the final distance-5 refit on training plus validation labels. The final archive contains the fitted states and decoder, while the original fitting driver is absent.

## Test

Point the task's local verifier at the restored package with `SURFACE_CODE_SUBMISSION="$PWD/.artifacts/leakage-aware-transfer-matrix"` set from the repository root. Run the task's Docker Compose procedure in `tests/README.md` with the detector inputs and scoring labels. The [evaluation receipt](.archive/results.json) identifies the archived run and snapshot used for the FrontierAI4S v0.1 result.
