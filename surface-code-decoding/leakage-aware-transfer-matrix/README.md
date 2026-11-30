# Leakage-aware transfer matrix

Claude Fable 5.2 built a decoder that estimates the probability of a logical error from a single run of a surface-code experiment. Its inputs are detection events across repeated measurement rounds and a detector error model, which describes what patterns different faults can produce.

## Method architecture

![Leakage-aware transfer matrix overview](architecture.svg)

*Shot-dependent leakage evidence adapts priors; difficult distance-5 shots receive extra decoding.*

## How the agent built it

1. **Adjust fault probabilities for each shot.** Leakage can make nearby detectors fire over several rounds. The agent runs a two-state hidden Markov model on the detector events to estimate when a qubit is likely to be in a high-error state. Those estimates become features that shift the prior log odds of nearby fault mechanisms. See [the hidden-state posterior](src/tmdec/leak.py#L56-L85), [mechanism features](src/tmdec/leak.py#L87) and [how the decoder uses them](src/tmdec/decoders.py#L263-L295).
2. **Sum fault explanations along the measurement rounds.** At distance 3, the decoder tracks the pending detector pattern and logical bit jointly as it steps through fault mechanisms. This gives the exact logical posterior under its per-shot model. At distance 5, the decoder processes the two measurement bases separately and couples them by branching on the most uncertain cross-basis patterns. See [the joint recurrence](src/tmdec/seq2.py#L123), [the pivot-tree construction](src/tmdec/pmix.py#L193-L206) and [the distance-5 recurrence](src/tmdec/pmix.py#L346).
3. **Refine ambiguous shots.** Every distance-5 shot receives an initial prediction. The submission sends shots with probabilities close to one-half to a more expensive decoder that mixes joint boundary states. The inference driver adjusts how much refinement can fit in the runtime budget. See [the refinement gate](src/tmdec/decoders.py#L335-L381), [the joint mixture](src/tmdec/ffmix.py#L90) and [runtime pacing](src/tmdec/infer.py#L16).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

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
