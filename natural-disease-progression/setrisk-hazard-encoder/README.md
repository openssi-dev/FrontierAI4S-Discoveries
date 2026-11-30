# SetRisk hazard encoder

Claude Fable 5.2 built SetRisk to turn a patient's recorded events up to a cutoff into risk curves for multiple outcomes. Each curve gives the estimated probability by successive time horizons, so the same patient's risk for a given outcome can stay flat or rise as the horizon extends.

## Method architecture

![SetRisk hazard encoder overview](architecture.svg)

*A cumulative hazard head constrains risk curves to be nondecreasing over time.*

## How the agent built it

1. **Turn the event history into a set of summary tokens.** The preprocessing code groups each patient's observations by event type and code. A token summarizes how often that event occurred, how recently it occurred, and the distribution of its numerical values when available. The vocabulary and numerical transforms are fitted on training data. See [training-fit artifacts](src/prep.py#L86-L101) and [summary token construction](src/prep.py#L146-L193).
2. **Learn which events matter for a patient's risk.** A set-attention encoder lets event tokens interact. Masked pooling and learned query vectors summarize the attended set alongside demographic features. The model has two jointly trained expert towers, whose cumulative hazards are combined inside a single deployed network. See [token embedding and attention](src/model.py#L14-L90), [pooling](src/model.py#L91-L118) and [combining the experts](src/model.py#L431-L459).
3. **Build monotonicity into the output and use cross-fitted supervision.** The hazard head learns a patient-specific hazard scale and allocates nonnegative increments across intervals. Converting the cumulative sum to risk gives a nondecreasing curve by construction. During training, each teacher predicts soft targets on rows it did not train on. The released student learns from those targets and the observed outcomes. See [the hazard construction](src/model.py#L207-L235), [teacher training](src/train.py#L940-L977) and [soft-target loss](src/train.py#L407-L427).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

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
