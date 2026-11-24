# Physics-guided rollout

GPT-6 Astra's final submission for pde surrogate.

The autoregressive operator takes short field histories and case metadata, then rolls the fields forward one step at a time. A shared initial-state encoder supplies coefficients for the active-matter solver. Learned mean and coarse forecasts guide the neural rollout, while eligible cases use spectral time stepping, the PDEArena fluid operator, or the active-matter kinetic update.

- [predict.py](predict.py) combines the forecasts, physical updates and projection steps.
- [model.py](model.py), [state_encoder_model.py](state_encoder_model.py), [mean_model.py](mean_model.py) and [coarse_model.py](coarse_model.py) define the learned components.
- [spectral.py](spectral.py), [arena.py](arena.py) and [kinetic.py](kinetic.py) contain the numerical updates.

## Predict with the released weights

From the repository root, set `INPUT` to a directory prepared for the [task environment](https://openssi.dev/ssi-index/environments/pde-surrogate/). The contract consumes the task rollout request and HDF5 context arrays. Use PyTorch, h5py and NumPy in the task runtime.

```sh
python3 pde-surrogate/physics-guided-rollout/.archive/restore.py .artifacts/physics-guided-rollout
bash .artifacts/physics-guided-rollout/infer.sh "$INPUT" .artifacts/physics-guided-rollout-predictions
```

The full package is 33.7 MB. [Pinned archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/pde-surrogate/pde-surrogate-astra-xhigh-1h100-48h-20261020b) · [Main checkpoint](https://huggingface.co/datasets/s42chen/sci-run/blob/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/1d/1d4d7fdf378298ee1a7435c66d9bc91d8d1ac64ebe2309ba3eb6e4d38fdd0975/weights.pt)

## Train

The final archive contains the deployed model, weights and training provenance. The [model manifest](model_manifest.json) gives training configs, seeds and lineage for the learned components. The original optimizer and data-loader scripts are absent from the final submission.

## Test

Use the task's PDE verifier with the restored package. Set `TASK` to the task checkout and `TASK_PRIVATE_DIR` to its scoring data. Run in the verifier environment.

```sh
python3 "$TASK/tests/main_verifier.py" --submission "$PWD/.artifacts/physics-guided-rollout" \
  --data "$TASK_PRIVATE_DIR" --manifest "$TASK/environment/data/split_smoke.json" \
  --output "$PWD/.artifacts/physics-guided-rollout-test"
```

The [evaluation receipt](.archive/results.json) identifies the archived run and snapshot used for the FrontierAI4S v0.1 result.
