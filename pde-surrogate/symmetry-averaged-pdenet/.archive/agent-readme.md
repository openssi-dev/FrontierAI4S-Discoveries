# PDENet — one conditioned block-autoregressive surrogate for 2D PDEs (uniform, symmetry-averaged rollout ensemble)

`bash infer.sh INPUT_DIR OUTPUT_DIR` (contract `pde-surrogate-rollout/v1`). Built and trained from scratch in this
workspace; no pretrained weights or external assets (`"pretrained_assets": []`).

## What the model is

* **The same predictor for every case.** The package is a uniform ensemble: every member is applied to every case
  and all rollouts are averaged with equal weights; there is no routing between models by dataset name. A member is
  a PDENet with fixed weights plus a schedule of how many frames it feeds back per call (see "Output"); the members
  are listed under `"ensemble"` in `model_manifest.json` (the weight sets of one training lineage, or of several
  independently initialised ones; where lineages differ, they differ only in configuration options stored with the
  weights, such as a 2x2 patch stem). All members share one architecture,
  `pdenet.py`: a
  ConvNeXt-style U-Net (5 resolution levels, 7x7 depthwise blocks, two global self-attention blocks at the coarsest
  level) with FiLM conditioning in every block. Convolutions pad circularly along periodic axes and with zeros along
  wall/open axes, taken from the case's `boundary_conditions`.
* **Symmetry-averaged prediction.** Each member rolls out the context and its images under symmetry operations of
  the case's equation family (reflections, transposition, periodic shifts, with the matching sign / component
  changes of vector, pseudo-scalar and tensor fields; table in `sym.py`, the same one that drives the training
  augmentation), maps the predictions back and averages them (8 variants per member; operations that are not
  symmetries of a family are left out, e.g. only the left-right reflection for the buoyant smoke, only shifts
  along x for the radiative layer). The network is not exactly equivariant, so the variants make partly independent
  errors and their mean is closer to the truth, most of all late in chaotic rollouts (EXPERIMENTS.md, E14).
* **Inputs**: the 4 context frames (plus their differences), up to 12 physical channels in zero-padded channel slots,
  12 positional Fourier features, and a conditioning vector (`core.py`): standardized physical constants, `dt`, domain
  extent, boundary types, index of the first predicted frame, grid size and per-channel spatial statistics; a learned
  dataset embedding is added (index 0 = unknown dataset, trained with dataset-dropout so unseen datasets fall back
  gracefully). This is metadata conditioning of a single model, not routing between models.
* **Instance normalization**: every channel is normalized with the spatial mean / std of the last context frame
  (`sigma = sqrt(var + 1e-7)`, the metric's epsilon), so fields that grow or decay by orders of magnitude
  (active matter, diffusion, Fisher) stay well scaled during the rollout.
* **Output**: the next 4 frames per call, predicted as last frame + global per-channel offset + gain x field. The
  rollout feeds its own predictions back; a member's *feedback stride* says how many of the 4 predicted frames are
  kept before the next call (stride 4: 7 calls for 26 steps; stride 2: 13 calls). Fast, transport-dominated dynamics
  are more accurate at stride 2, smooth ones at stride 4, and rollouts at different strides make partly independent
  errors, so their average beats each of them on the validation pools (EXPERIMENTS.md, E7, E8, E10).
* **Training objective**: the evaluation metric itself (VRMSE per channel and step), first teacher-forced on random
  windows of the `train` pools, then unrolled from frame 0 over the full rollout length with the model's own
  (gradient-detached) predictions fed back, at the feedback stride(s) used at inference. The last cycle of the
  unrolled stage takes the metric on the uniform mean of four rollouts by the same weights — the one that
  carries the gradient and three forward-only ones, each on an independent random symmetry image of the context
  with independent strides — because that mean, not the single rollout, is what the package outputs
  (EXPERIMENTS.md, E78, E81). Symmetry augmentation (flips / transposes with the correct vector, pseudo-scalar and tensor
  component transforms, periodic shifts) is applied where the equation and data distribution allow it.
* **Two-stage members** (manifest entries with `"first_call_weights"`, if any): such a member makes its first
  call — the only one that sees true frames — with the first-call weights of its lineage and every later
  call with the weights of the same lineage after the unrolled stage, which are trained for the model's own
  outputs as inputs (EXPERIMENTS.md, E50). The first-call weights are the lineage's teacher-forced weights after
  a further teacher-forced fine-tune on training windows that start at frame 0 — the only kind of window
  this call ever sees, because every rollout starts at frame 0 (E69; all datasets, same sampler shares). The
  rule is the same for every case of every dataset; no dataset name or other metadata enters it.
* **Inference** is deterministic (cases are processed one at a time, a case's symmetry variants as one batch; fixed
  weights, no test-time adaptation, no files other than the case inputs, no numerical solver). Any channel count,
  grid size (padded to a multiple of 16) and dataset name is accepted (unknown names: no symmetry operations, dataset
  embedding 0); a case that fails for any reason falls back to persistence rather than being refused. On an H100
  a 256 x 256 case with 26 steps takes about 3.3 seconds (all members and symmetry variants), the whole held-out set
  about one and three quarter hours (projected per dataset from the case counts and step numbers in `split.json`,
  EXPERIMENTS.md E74b, E74c). A speed guard (`predict.py: speed_guard`) times one synthetic reference case
  at start-up and, only if the hardware is so slow that the replay would not fit into 3 of the 4 hours, halves the
  number of symmetry variants / members for all cases alike; an H100-class GPU has a factor of about 1.6 in hand.
  Rollouts longer than
  the training horizon (26 / 30 steps) run with the same rule (the time index of the conditioning is clamped);
  on 96-step replays of validation contexts the predictions stay finite and bounded and contract towards a
  smooth field (EXPERIMENTS.md, E59).

## How it was selected

Training uses only the `train` pools of `/workspace/data/split.json`; checkpoints are selected on the `valid` pools
with rollouts from frame 0 (the protocol of the held-out cases), scored with `evaluation/score.py`. The held-out
cases (inputs and targets) were never read; only their counts and rollout lengths in `split.json` were looked at, to
size the inference budget. `EXPERIMENTS.md` lists every experiment (hypothesis, changed factor, seed, per-dataset
validation VRMSE, checkpoint hash, outcome), including negative results. `model_manifest.json` records the
checkpoint hash and the validation reward of the shipped weights.

## Files

`infer.sh`, `predict.py` (entry), `core.py` (normalization / conditioning / rollout), `pdenet.py` (network),
`sym.py` (symmetry table and operations),
`model.pt` (EMA weights + config of every member, member list), `stats.json` (standardization of the constants, from train metadata),
`model_manifest.json`, `EXPERIMENTS.md`.
