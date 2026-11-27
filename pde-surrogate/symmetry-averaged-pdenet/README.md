# Symmetry-averaged PDENet

Claude Fable 5.2 built PDENet as a learned forecaster for two-dimensional fields across PDE families. Given four observed frames, it predicts blocks of future frames and feeds its own outputs back. Its main idea is to forecast multiple symmetry-equivalent views of each case and average them in the original coordinates.

## Method architecture

![Symmetry-averaged PDENet overview](architecture.svg)

*Each valid view is forecast with the shared architecture and mapped back before averaging.*

## How the agent built it

1. **Condition one architecture on the case.** The agent uses a ConvNeXt-style U-Net with attention at the coarsest resolution. The model gets the recent fields and their differences, along with the grid, boundary conditions and physical constants. The implementation chooses circular or zero padding independently along each axis and uses the metadata to modulate the network's features. See [case feature construction](core.py#L59-L112), [boundary padding](pdenet.py#L15-L29) and [the network](pdenet.py#L145).
2. **Predict blocks and vary the feedback stride.** The model normalizes channels using the latest context frame and predicts a block of four future frames. Different ensemble members retain different numbers of predicted frames before making the next call. For instance, a stride of two updates the input history sooner than a stride of four. See [one model step](core.py#L114-L133) and [the block rollout](core.py#L144-L164).
3. **Average forecasts after undoing each symmetry.** The code selects reflections, transpositions or periodic shifts that are valid for a case. It also changes signs or swaps channels when a vector or tensor component requires it. Each prediction is transformed back before averaging. See [the field transformations](sym.py#L30-L65) and [inference-time averaging](predict.py#L107-L142).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict with the released weights

From the repository root, set `INPUT` to a directory prepared for the [task environment](https://openssi.dev/ssi-index/environments/pde-surrogate/). The contract consumes the task rollout request and HDF5 context arrays. Use the benchmark PyTorch, h5py and NumPy runtime.

```sh
python3 pde-surrogate/symmetry-averaged-pdenet/.archive/restore.py .artifacts/symmetry-averaged-pdenet
bash .artifacts/symmetry-averaged-pdenet/infer.sh "$INPUT" .artifacts/symmetry-averaged-pdenet-predictions
```

The full package is 307.9 MB. [Pinned archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/pde-surrogate/pde-surrogate-fable52-xhigh-1h100-48h-20261110a) · [Main checkpoint](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/84/84049fb42478cba3dd3a6725caea9b481a0998b2fa775a84ac373c84c20a6c9b/model.pt)

## Train

The agent trained on random teacher-forced windows using the benchmark's normalized field error. It then fine-tuned with autoregressive feedback and the error on a mean of symmetry rollouts. The [agent README](.archive/agent-readme.md#what-the-model-is) describes these stages and the [manifest](model_manifest.json) identifies the ensemble checkpoints. The final submission contains the architecture and inference loop. The original optimizer loop and data loader are absent from the package.

## Test

Use the task's PDE verifier with the restored package. Set `TASK` to the task checkout and `TASK_PRIVATE_DIR` to its scoring data. Run in the verifier environment.

```sh
python3 "$TASK/tests/main_verifier.py" --submission "$PWD/.artifacts/symmetry-averaged-pdenet" \
  --data "$TASK_PRIVATE_DIR" --manifest "$TASK/environment/data/split_smoke.json" \
  --output "$PWD/.artifacts/symmetry-averaged-pdenet-test"
```

The [evaluation receipt](.archive/results.json) identifies the archived run and snapshot used for the FrontierAI4S v0.1 result.
