# Delay-aware flux control

Claude Fable 5.2 built a feedback controller that turns live magnetic measurements and a requested plasma shape into coil voltages. Its central addition is a way to detect when the measured vertical motion is consistent with a power-supply delay and switch to a controller designed for that delay.

## Method architecture

![Delay-aware flux control overview](architecture.svg)

*The observer bank detects delay-consistent behavior and changes the feedback law.*

## How the agent built it

1. **Reconstruct flux from the sensors.** The fitted low-rank estimator maps flux loops, magnetic pickups and measured currents to coefficients of a poloidal flux map. The first observation supplies a per-episode offset reference, and missing sensor channels are excluded when the estimator is built. The estimated field gives the controller geometric quantities such as the plasma boundary, midplane gaps and X-points. See [estimator construction](ctl.py#L365-L397) and [geometry recovery](ctl.py#L615-L706).
2. **Convert shape errors to coil commands.** The controller constructs a local response matrix that approximates how changing the coil currents changes the shape. It blends that response around the requested target and uses a regularized least-squares step to turn geometry errors into coil-current corrections. A separate vertical feedback loop drives the fast vertical actuator. See [response matrix setup](ctl.py#L411-L427), [the least-squares operator](ctl.py#L490-L517) and [shape feedback](ctl.py#L729-L776).
3. **Watch for delayed vertical motion.** Several observers predict how the plasma would respond under different supply delays. The controller compares their prediction errors while monitoring sustained vertical oscillation. Once the delay hypothesis and the oscillation both pass the configured checks, it switches to that observer's feedback law and widens the tracked boundary slightly. See [the observer comparison and switch](ctl.py#L916-L968).

[Archived measurement](.archive/results.json) · [Original submission description](.archive/agent-readme.md)

## Predict and test

From the repository root, use Python 3.12 with NumPy. The closed-loop test additionally uses the task's [FreeGSNKE](https://docs.freegsnke.com/) development environment.

```sh
METHOD=tokamak-magnetic-control/delay-aware-flux-control
python3 "$METHOD/.archive/restore.py" .artifacts/delay-release
python3 "$METHOD/smoke.py" .artifacts/delay-release
bash "$METHOD/test.sh" .artifacts/delay-release .artifacts/delay-replay \
  --cases mastu_diverted_hold --seeds 0 --workers 1
```

The predictor is the resident `bash .artifacts/delay-release/infer.sh` process using `tokamak-policy/v1`. [Flux model](https://huggingface.co/datasets/s42chen/sci-run/resolve/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/3e/3e4ee58c40f8a38b172e7e03727982beddf7555ce29c1c62548b5893a90d2f8e/model.npz) · [Observer bank](https://huggingface.co/datasets/s42chen/sci-run/resolve/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/tokamak-magnetic-control/tokamak-magnetic-control-fable52-xhigh-1h100-48h-20261110b/finalization/submission/lq.npz) · [Asset checksums](.archive/assets.json)

## Fit from development equilibria

The research-side static collector is [gen_static.py](train/gen_static.py). It uses the original simulator workspace and the baseline machine data. Given its development equilibrium records in `EQUILIBRIA` and three plant linearisation NPZs for the published delay designs, run:

```sh
bash "$METHOD/train.sh" "$EQUILIBRIA" .artifacts/delay-refit "$DELAY0" "$DELAY1" "$DELAY2"
bash "$METHOD/test.sh" .artifacts/delay-refit .artifacts/delay-refit-replay \
  --cases mastu_diverted_hold --seeds 0 --workers 1
```

The driver rebuilds the rank-64 flux map, grouped Jacobians, target map, and observer bank. The original simulator records and the selected linearisation arrays were external to the final submission. [Training source notes](train/SOURCE.md)

## How it works

Fable fits a rank-64 Wiener map from magnetic diagnostics to the flux field. It uses the first observation in the episode to cancel persistent sensor offsets in the difference channels. A geometry stage turns the reconstructed field into the errors used by a virtual-circuit shape loop. Separate loops stabilize the vertical position and track the requested plasma current. [Controller](ctl.py) · [Wiener fit](train/fluxmap2.py)

The final controller runs three fixed observers for zero-, one-, and two-step actuator delay. They predict the response to the issued voltage. If the vertical oscillation persists and the two-step observer has a substantially lower prediction error, the code switches once to its LQG policy. It also moves the tracked boundary slightly outward on both sides to reduce the simulated vertical instability. The detector and fallback are explicit code and use one set of parameters for all scenarios. [Observer design](train/lqd.py) · [Configuration](candidate.json) · [Agent notes](.archive/agent-readme.md)
