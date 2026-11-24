# SetRisk hazard encoder

Claude Fable 5.2's final submission for natural disease progression.

SetRisk compresses each patient's cutoff-bounded events into a set of code-level summary tokens. A set-attention encoder and modality-specific pools feed a cumulative-hazard head. It estimates an overall hazard and distributes it over successive time intervals to produce nondecreasing risks. Cross-fitted teacher predictions provide soft labels during training, and serving uses the single student checkpoint.

- [src/prep.py](src/prep.py) fits and applies tokenization and numeric transforms.
- [src/model.py](src/model.py) defines the set encoder and risk head.
- [src/train.py](src/train.py) fits teacher and student models, and [src/infer.py](src/infer.py) writes predictions.

## Predict with the released weights

From the repository root, set `INPUT` to a directory prepared for the [task environment](https://openssi.dev/ssi-index/environments/natural-disease-progression/). Use the Python environment provided by the task. The package reads the longitudinal tables and writes `predictions.parquet`.

```sh
python3 natural-disease-progression/setrisk-hazard-encoder/.archive/restore.py .artifacts/setrisk-hazard-encoder
bash .artifacts/setrisk-hazard-encoder/infer.sh "$INPUT" .artifacts/setrisk-hazard-encoder-predictions
```

The full package is 97.3 MB. [Pinned archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/natural-disease-progression/natural-disease-progression-fable52-xhigh-1h100-48h-20261110b) · [Main checkpoint](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/0c/0c387bad38f4a26fe3c5346985f60a261edd6ab592575d0ee33fd769d49e79b6/model.pt)

## Train

Follow the [agent's reproduction sequence](.archive/agent-readme.md#reproduction-replayed-end-to-end-from-the-package-files-2026-11-11) in a writable copy with authorized benchmark training and validation inputs. The sequence builds preprocessing artifacts, constructs pseudo-targets, fits cross-fitted teachers with [teacher_config.json](teacher_config.json), then fits the released student with [config.json](config.json). Package a new student checkpoint with `python src/package.py runs/NAME OUT_DIR --readme README.md`. The prediction command above also works with that package.

## Test

Run the task verifier with the restored package. Set `TASK` to the task checkout, `INPUT` to the scoring requests and `SEALED` to the operator-provided scoring bundle.

```sh
python3 "$TASK/tests/main_verifier.py" --submission "$PWD/.artifacts/setrisk-hazard-encoder" \
  --input "$INPUT" --sealed "$SEALED" --output "$PWD/.artifacts/setrisk-test"
```

The [evaluation receipt](.archive/results.json) identifies the archived run and snapshot used for the FrontierAI4S v0.1 result.
