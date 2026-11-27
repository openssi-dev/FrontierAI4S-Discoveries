# Flux and gap integrator

GPT-6 Astra built a feedback controller that estimates plasma shape from magnetic measurements and turns shape error into coil voltages. Its distinctive addition is bounded integral feedback on the inner and outer midplane gaps, the distances between the plasma boundary and the corresponding reference locations at the midplane.

## Method architecture

![Flux and gap integrator overview](architecture.svg)

*A bounded gap-integral term supplements the feedback controller.*

## How the agent built it

1. **Estimate the boundary from live magnetics.** A fixed fitted estimator reads sensor signals and measured currents. It reconstructs the poloidal flux in a compact basis, then decodes the target-relative boundary, X-points, current centroid and gap estimates used by the controller. See [the flux estimator](flux_runtime.py#L10-L57) and [the compact geometry decoder](compact_flux.py#L6).
2. **Map shape error into coil-current corrections.** When a target changes, the controller builds a regularized linear map from boundary, X-point and gap errors to changes in coil currents. The deployed path caches the operators for the valid X-point combinations and estimates how a proposed gap correction would affect the rest of the boundary. See [the target and operator setup](policy.py#L90-L138) and [the deployed controller's boundary sensitivity calculation](native_control.py#L32-L59).
3. **Bound the steady gap correction by the available shape margin.** Near equilibrium, the native loop accumulates persistent inner and outer gap errors. It bounds the integrator and scales its correction using the estimated boundary error and remaining shape margin. The same loop applies current and voltage limits and runs separate plasma-current and vertical feedback. See [gap integration and the shape bound](control_kernel.c#L34-L63) and [coil-voltage generation and limits](control_kernel.c#L64-L92).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict and test

From the repository root restore the exact controller archive. The bundled C libraries require Linux x86-64. Use Python 3.12 with NumPy and the task's [FreeGSNKE](https://docs.freegsnke.com/) simulator for closed-loop testing.

```sh
METHOD=tokamak-magnetic-control/flux-gap-integrator
python3 "$METHOD/.archive/restore.py" .artifacts/gap-release
python3 "$METHOD/smoke.py" .artifacts/gap-release
bash "$METHOD/test.sh" .artifacts/gap-release .artifacts/gap-replay \
  --cases mastu_diverted_hold --seeds 0 --workers 1
```

The predictor is the resident `bash .artifacts/gap-release/infer.sh` process. It accepts reset, act and close messages using the `tokamak-policy/v1` protocol. The protocol smoke check exercises the wire format. `test.sh` invokes the benchmark's closed-loop evaluator. [Archived controller checkpoint](https://huggingface.co/datasets/s42chen/sci-run/resolve/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/24/24b1737df9181efa4fc0683873b6f1cdf745ece7b43ce76329d828a3edd13485/checkpoint.zip) · [Asset checksums](.archive/assets.json)

## Refit the flux observer

Set `ROLLOUTS` to the closed-loop collection directory with paired `fields_*.npz` and `chunk_*.npz`, `ANCHORS` to the static equilibrium lab records, and `VACUUM` to the machine's vacuum response NPZ. Collection and vacuum extraction source is in [train](train/). Inside the original development environment:

```sh
bash "$METHOD/train.sh" .artifacts/gap-release "$ROLLOUTS" "$ANCHORS" "$VACUUM" .artifacts/gap-fit
bash "$METHOD/test.sh" .artifacts/gap-fit/submission .artifacts/gap-refit-replay \
  --cases mastu_diverted_hold --seeds 0 --workers 1
```

The refit trains the Gaussian flux map and neural residual, then packages them with the released gap-control design and C kernels. The original gap, reserve, and shape-margin fitting scripts are included as separately recovered stages. Recreating those exact choices requires the development collections listed in the [controller provenance](.archive/controller-provenance.json). [Training source notes](train/SOURCE.md)

## How it works

Astra fits a Gaussian observer from magnetic diagnostics to normalized poloidal flux and the current centroid. A small, filtered neural residual updates the flux coefficients while leaving the Gaussian centroid estimate intact. The controller converts the reconstructed field into boundary, X-point, and gap measurements. [Observer](flux_runtime.py) · [Residual](flux_residual_runtime.py) · [Gap geometry](gap_runtime.py)

The policy translates shape errors into current-reference changes using weighted virtual circuits. Current and vertical loops turn these changes into twelve voltages. The final revision adds a bounded integral for each midplane gap near equilibrium. A local response matrix estimates how much the accumulated correction would move the entire boundary. The code reduces the integral contribution as the predicted motion approaches the shape allowance. [Control kernel](control_kernel.c) · [Design provenance](.archive/controller-provenance.json)
