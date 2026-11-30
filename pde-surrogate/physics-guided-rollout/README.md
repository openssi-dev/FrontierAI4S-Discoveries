# Physics-guided rollout

GPT-6 Astra built a hybrid forecaster for the PDE rollout task. It takes a short history of two-dimensional fields and case metadata, then predicts the fields at future times. A shared learned operator is the starting point, with numerical updates applied where the supplied equations and fields support them.

## Method architecture

![Physics-guided rollout overview](architecture.svg)

*A learned forecast is supplemented or replaced by valid physical updates.*

## How the agent built it

1. **Advance a window of fields one step at a time.** A neural operator reads the latest field history, identifies channels and boundary conditions from the case metadata, and predicts the next frame. It feeds that frame back for the next step. Separate networks forecast means, spatial profiles and coarse fields, which provide guidance and corrections at different scales. See [the learned operator](model.py#L59-L94) and [the autoregressive loop](predict.py#L20-L60).
2. **Use numerical updates on supported cases.** The rollout checks whether a case can use a spectral update or the PDEArena operator. When a numerical step is available and finite, its field becomes the next frame. For active matter, a shared initial-state encoder produces coefficients for a kinetic rollout. The valid kinetic frames can replace the corresponding prefix of the learned forecast. See [solver selection and fallback](predict.py#L38-L54), [the initial-state encoder](state_encoder_model.py#L59-L76) and [the active-matter branch](predict.py#L67-L82).
3. **Correct the remaining trajectory.** The serving loop applies corrections such as mean/profile adjustment or pressure projection where configured. The coarse correction starts after the portion already covered by a physical rollout. See [trajectory corrections](predict.py#L58-L93).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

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
