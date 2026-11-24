# Symmetry-averaged PDENet

Claude Fable 5.2's final submission for pde surrogate.

A conditioned ConvNeXt U-Net predicts four future frames at a time. It uses boundary-aware padding and FiLM on case metadata. Each ensemble member rolls out transformed versions of the same input, undoes the transforms on the predictions and averages the trajectories. The members use different feedback strides and retain the same architecture.

- [pdenet.py](pdenet.py) defines the network and boundary-aware blocks.
- [core.py](core.py) builds the input features and case conditioning.
- [sym.py](sym.py) applies field-aware reflections, transpositions and periodic shifts.
- [predict.py](predict.py) manages feedback, inverse transforms and averaging.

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
