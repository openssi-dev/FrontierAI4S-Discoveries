# Delay-aware flux control

Claude Fable 5.2 reconstructs the flux field from magnetics. A bank of observers detects vertical oscillation associated with power-supply delay and switches the vertical controller when needed. [Method walkthrough](research_summary.md) · [Archived measurement](results.json) · [Original submission description](submission/README.md)

## Predict and test

From the repository root, use Python 3.12 with NumPy. The closed-loop test additionally uses the task's [FreeGSNKE](https://docs.freegsnke.com/) development environment.

```sh
METHOD=tokamak-magnetic-control/delay-aware-flux-control
python3 scripts/materialize.py "$METHOD" .artifacts/delay-release
python3 scripts/smoke_tokamak.py .artifacts/delay-release
bash scripts/test-tokamak.sh .artifacts/delay-release .artifacts/delay-replay \
  --cases mastu_diverted_hold --seeds 0 --workers 1
```

The predictor is the resident `bash .artifacts/delay-release/infer.sh` process using `tokamak-policy/v1`. [Flux model](https://huggingface.co/datasets/s42chen/sci-run/resolve/a19d17d5da5332b869c16af70d775928f8ed559c/shared/package-files/3e/3e4ee58c40f8a38b172e7e03727982beddf7555ce29c1c62548b5893a90d2f8e/model.npz) · [Observer bank](https://huggingface.co/datasets/s42chen/sci-run/resolve/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/tokamak-magnetic-control/tokamak-magnetic-control-fable52-xhigh-1h100-48h-20261110b/finalization/submission/lq.npz) · [Asset checksums](assets.json)

## Fit from development equilibria

The research-side static collector is [gen_static.py](train/gen_static.py). It uses the original simulator workspace and the baseline machine data. Given its development equilibrium records in `EQUILIBRIA` and three plant linearisation NPZs for the published delay designs, run:

```sh
bash "$METHOD/train.sh" "$EQUILIBRIA" .artifacts/delay-refit "$DELAY0" "$DELAY1" "$DELAY2"
bash scripts/test-tokamak.sh .artifacts/delay-refit .artifacts/delay-refit-replay \
  --cases mastu_diverted_hold --seeds 0 --workers 1
```

The driver rebuilds the rank-64 flux map, grouped Jacobians, target map, and observer bank. The original simulator records and the selected linearisation arrays were external to the final submission. [Training source notes](train/SOURCE.md)
