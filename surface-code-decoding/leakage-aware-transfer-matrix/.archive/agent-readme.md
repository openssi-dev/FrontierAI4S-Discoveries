# Transfer-matrix maximum-likelihood decoder (tmdec) — v16

Exact / near-exact maximum-likelihood decoding of a detector error model (DEM) whose mechanisms span at most
two adjacent detector layers, evaluated per shot by forward recursions on GPU (JAX), with per-shot
modulation of the DEM priors by a small hidden-Markov "leakage" model.

* **Priors.** Mechanism prior logits start from the provided even-round-fitted `pij_from_even_for_odd.dem`
  files; a per-(time-phase, footprint) logit offset is trained on training-split labels (d=5 since v16: training and validation splits, see below).
* **Prior pooling across round counts (new in v9).** The per-condition DEM logits of rare mechanisms are noisy
  (each DEM is fitted from one experiment). The prior logit of every mechanism is therefore pulled towards the
  mean of the DEM logits of the same (time-phase, footprint) class over the 13 round counts of the group:
  `theta = theta_cond + lam * (class_mean - theta_cond)`, with one trained weight `lam` per mechanism kind
  (14 per group). The resulting per-condition logits are precomputed and stored in the state files.
* **Leak-HMM features (`leak.py`).** For every data qubit a 2-state hidden Markov chain over detector layers
  (hot / not hot) is run on the shot's own detection events of the adjacent stabilizers (forward-backward).
  The smoothed hot-probabilities of the data qubits around a mechanism's footprint give 5 features; a trained
  per-footprint weight vector turns them into a per-shot shift of that mechanism's prior logit. All HMM and
  weight parameters are trained end-to-end on label cross-entropy through the decoder (from zero weights).
* **Hot-ancilla HMM features (d=3 only, new in v7).** A second bank of 2-state chains, one per stabilizer
  ancilla, whose emissions are the ancilla's own detector and the (up to 4) diagonally adjacent stabilizers of the
  other type (the pairs that fire together when an ancilla is leaked/hot; such pairs share no mechanism in the DEM).
  Its smoothed probabilities give 5 more features per mechanism, used exactly like the data-qubit features. On d=5
  this bank gave no validation gain and is not used.
* **d=3 (`decoder: full_leak_s`).** Exact posterior P(L | all detectors) of the per-shot-modulated DEM over
  both bases (state: pending syndrome of all 8 stabilizers x logical bit), in-place frontier-scheduled
  mechanism application (`seq2.py`).
* **d=5 (`decoder: pmix_leak_s`, `pmix.py`).** The joint problem is split into an exact off-basis chain (2^12 states)
  and an exact on-basis chain (2^13 states x logical bit). Forward states and backward messages of the off-basis
  chain give, per shot and per slab, exact posterior marginals of every off-basis error-pattern group (autodiff of the
  slab log-partition function). Turbo-1 (v4) would turn these into independent likelihood ratios for the mechanisms
  touching both bases. Here, in addition, the most uncertain groups of each slab are conditioned on one after another
  (chosen per shot from the exact conditional marginals: a binary "pivot tree"). For every leaf of the tree the exact
  conditional marginals of all other groups are recomputed, a group conditioned to "odd" contributes exactly one of
  its member mechanisms (token states in the on-basis sweep), and the on-basis slab transfer is the
  posterior-weighted mixture over the leaves. v5-v9 used the full tree of depth 2, v10 the full tree of depth 3.
* **Truncated pivot trees (v11).** A tree T(D, k) splits a branch until it holds D pivots or k "odd" outcomes
  (the leaf weights still sum to one). The cost of a leaf grows as 2^(odd pivots), so deep trees with few odd
  outcomes are cheap: T(8,1) has 9 leaves and 17 token states, the full depth-3 tree of v10 8 leaves and 27 states.
  Every d=5 shot is first decoded with T(8,1). Since v12 the pivot score Q(1-Q) is quantized to 1/1024 and ties go to
  the lowest group index: two groups with complementary marginals tie structurally, and in v11 such ties were
  decided by float32 rounding noise of GPU reductions, which made a few outputs differ from run to run.
* **Joint frontier-mixture decoder, second stage (new in v12; `ffmix.py`).** A shot whose first-stage |logit| is
  below 1.0 is decoded again by a more accurate approximation of the joint posterior. The on-basis chain is carried
  jointly with the identity of the off-basis frontier state: at every slab boundary the 8 most probable off-basis
  frontier states of the shot (two-sided posterior of the exact off-basis chain) are explicit mixture components and
  all other states form a "rest" component (product form, as in turbo-1). A slab maps component m to component m'
  with the exact off-basis weight W[m,m']; for the 12 heaviest pairs (m, m') of the shot and slab the on-basis slab
  is evaluated with a pivot tree conditioned on the pair (since v14 the full depth-2 tree T(2,2), 4 leaves and 9
  token states; v12/v13 used T(4,1), 5 leaves and 9 states); all remaining pairs are not dropped but merged, per
  output component, into one aggregated pair (mass-weighted input state) that is evaluated with the plain slab.
  The final logit of a re-decoded shot is 0.3 x first-stage logit + 0.7 x joint logit (weight selected on
  validation). The rule is a fixed function of the shot's own first-stage output: no cross-shot statistics,
  independent of batch composition and order. v11 used T(6,2) on shots with |logit| < 0.5 as second stage.
* **Pair tree T(2,2) (new in v14).** For 1,024 validation shots of the 9-round condition of each basis the exact
  joint posterior of the model was computed offline (both bases jointly, 2^25 states per time step, same per-shot
  priors; about 0.8 s per shot, so only a diagnostic) and compared with the decoder output (no labels involved).
  The v13 joint stage decided differently from the exact posterior on 2.4% (bZ) / 2.9% (bX) of the shots (model
  regret 0.0024 / 0.0038). More components, more pairs or deeper trees with a single odd outcome hardly changed
  that, but pair trees that allow two odd cross groups did: T(2,2) has regret 0.0011 (bZ) at the same cost as
  T(4,1), deeper two-odd trees 0.0009 (T(4,2), 3x the joint-stage time) to 0.0006 (T(6,3)). v14 uses T(2,2).
* **Joint-stage base logits (new in v13).** The d=5 parameters were trained through the turbo-1 decoder. Evaluated
  with the more accurate joint decoder, the trained base logits of the mechanisms that touch only off-basis
  detectors are no longer optimal: label cross-entropy on training and validation shots improves when they are
  moved 40% of the way back toward their DEM-prior values (the v7 values) and the space-like ones (pure off-basis
  data errors within one time layer) are then raised by 0.25. The first stage T(8,1) is neutral to this change and
  keeps the trained values. The d=5 state files therefore hold a second copy of the base logits (`j_rRR_theta`;
  `j_W` equals `W`) that only the joint stage uses (stage option `"par": "j_"`). Only these two scalars were
  selected (on training and validation shots); there was no gradient training.
* **d=5 training (changed in v8).** The d=5 parameters are trained on label cross-entropy through the turbo-1 decoder.
  Since v8 the gradient also flows through the off-basis chain, so the offsets and leak-feature weights of
  mechanisms that touch only off-basis detectors are trained as well (v4-v7 left them at the DEM prior). The
  decoding algorithm is unchanged.

* **Train + validation refit of the d=5 parameters (new in v16).** Decoder code and configuration are those of
  v15. The two d=5 groups were retrained with the unchanged v9 recipe (same initial values, 300 Adam steps, no
  evaluation-based stopping or checkpoint selection) on the union of the training and validation splits, and the
  joint-stage copy of the base logits was rebuilt from the refit exactly as in v13 (same two scalars). The d=3
  parameter files are unchanged. Reason: the validation split is a contiguous block of every run, and the d=5
  decoder is clearly worse there than on training shots (v15: 0.22113 on validation, 0.21708 on the first 5,120
  training shots of every condition), so parameters that have also seen that period should serve shots from it
  better. Evidence (training and validation data only):
  Fold checks (first-stage decoder; parameters trained on train + one half of the validation rows and scored on the other half; error / cross-entropy, train-only -> train + half): d5 bZ fold 0 0.2236/0.4118 -> 0.2232/0.4112, fold 1 0.2175/0.4057 -> 0.2178/0.4055; d5 bX (earlier v4-era recipe, 2026-11-10) 0.2380/0.4289 -> 0.2361/0.4287 and 0.2294/0.4218 -> 0.2295/0.4211: cross-entropy lower in 4 of 4 folds (mean -0.0004), error -0.0005 on average (bZ alone: -0.00005). d3 (bX_3_5 and bZ_5_7, two folds each): mean error +0.0008, mean cross-entropy -0.0002, i.e. no gain.
  Full decoder on the first 5,120 training shots of every d5 condition (in-sample for both parameter sets; v15 -> refit, error / cross-entropy): bX 0.22261/0.41515 -> 0.22275/0.41550 (net +9 errors), bZ 0.21155/0.40058 -> 0.21325/0.40102 (net +113 errors, 1,975 discordant decisions). A small positive shift is expected here because each training shot has less influence in a 26% larger training set (own estimate: about +27 errors per group); two equally good parameter draws differ in about 3% of the decisions (about +-45 errors per group), so the sum over both groups (+122 errors in 133,120 shots) is about one standard deviation above that expectation.
  Full decoder on the validation split (in-sample for the refit; v15 -> refit, error): bX 0.22629 -> 0.22464, bZ 0.21597 -> 0.21363 (net -110 and -156 errors), close to the shift expected from in-sample fitting alone (own estimate: about -106 errors per group), so these numbers neither prove nor contradict a gain on unseen data.
  Train-period holdout check (run after the first publication of v16 at 05:38 UTC, with the rule fixed beforehand to revert to v15 if clearly negative; first-stage decoder; the last 20% of the shuffled training rows are held out; parameters trained on the other 80% -> on the other 80% + all validation rows; error / cross-entropy on the held-out training rows): d5 bZ 0.2165/0.4071 -> 0.2162/0.4064, i.e. the validation rows also help unseen training-period shots (v16 kept). d3 (4 groups): bX_3_5 0.2397/0.4462 -> 0.2396/0.4460, bZ_5_7 0.2320/0.4324 -> 0.2316/0.4325, bX_5_3 0.2518/0.4568 -> 0.2516/0.4570, bZ_7_5 0.2283/0.4265 -> 0.2281/0.4262 (mean error -0.0002, mean cross-entropy -0.00005), i.e. no gain for d3, which stays on the train-only parameters.
  The expected gain on unseen data is small (order 1e-4 in P, comparable to the coin-flip noise between two
  equally good parameter draws on a test-sized set) and cannot be measured on the validation split any more. The
  refit was shipped for d=5 because the fold checks show a small gain on validation-period shots and the in-sample
  checks are consistent with no loss on training-period shots; it was not shipped for d=3 because the fold checks
  show no gain there.

Each shot is decoded independently from its own detectors only (no cross-shot statistics, no use of IDs).
No pretrained weights; no test data of any kind. See `training_provenance.json`.

## Validation (5,120 shots x 130 conditions; never used for gradient steps up to v15)

| version | P | d3 balanced failure | d5 balanced failure |
|---|---|---|---|
| v3 (static trained priors) | 0.76533 | 0.24012 | 0.22922 |
| v4 (leak-HMM per-shot priors, d5 turbo-1) | 0.76631 | 0.23931 | 0.22808 |
| v5 (d5 pivot-mixture turbo, npiv=2) | 0.76740 | 0.23931 | 0.22589 |
| v6 (same parameters and algorithms as v5, faster inference) | 0.76740 | 0.23931 | 0.22589 |
| v7 (d3 with hot-ancilla features, d5 as v6) | 0.76753 | 0.23906 | 0.22589 |
| v8 (d3 as v7, d5 retrained with off-chain gradient) | 0.76825 | 0.23906 | 0.22444 |
| v9 (all groups retrained with learned prior pooling) | 0.76852 | 0.23861 | 0.22435 |
| v10 (v9 parameters, d5 decoded with 3 pivots per slab instead of 2) | 0.76895 | 0.23861 | 0.22349 |
| v11 (v9 parameters, d5 decoded with truncated pivot trees in two stages) | 0.76913 | 0.23861 | 0.22312 |
| v12 (v9 parameters, d5: T(8,1), then joint frontier-mixture decoder for uncertain shots) | 0.76979 | 0.23861 | 0.22181 |
| v13 (v12 with separate joint-stage logits for off-basis-only mechanisms) | 0.76991 | 0.23861 | 0.22157 |
| v14 (v13 with pair tree T(2,2) in the joint stage) | 0.77013 | 0.23861 | 0.22112 |
| v15 (v14 decoder and parameters, finer wall-clock guard) | 0.77013 | 0.23861 | 0.22114 |
| **v16 (this package; v15 decoder, d5 parameters refit on train + validation)** | **0.77113 (d5 in-sample)** | **0.23861** | **0.21913 (in-sample)** |

**The v16 row is not comparable with the rows above:** its d5 parameters were trained on the validation shots, so
its d5 number (and P) is an in-sample fit, not an estimate of test performance. The last out-of-sample validation
score is the v15 row; v16 is expected to be equal to it or better by about 1e-4 in P on unseen data.

Reproducibility: d=3 outputs are bitwise reproducible on the reference GPU. d=5 outputs are reproducible up to
float32 rounding of GPU reductions for almost all shots: in two complete validation runs of the staged package
42 of 133,120 d=5 shots differed by more than 1e-3 in logit (largest difference 0.114) and 2 decision(s)
differed; the (in-sample) validation score was P 0.77113 in both runs (d5 0.21913 and 0.21913). The remaining
differences come from pivot scores that lie on a quantization boundary, where rounding noise can still change the
pivot choice. In v11 and earlier, structural pivot ties were decided by rounding noise (10-20 shots per condition
differed between runs); the quantized pivot score (since v12) removes most of that.

## Inference time and the wall-clock guard

Since v6 the inference code is compiled and run as follows:

* **Shared compilation.** One XLA program is compiled per (group, round-count bucket) instead of per condition
  (d3 buckets: up to 13 and up to 25 rounds; d5 since v11: one program per group and stage for all round counts).
  All per-condition tables are runtime arguments padded to the bucket shape; padded trailing slabs are skipped
  exactly (d5 since v11: skipped at run time, so the cost is proportional to the actual number of rounds). Predictions agree with v5
  to float32 rounding (identical validation score). Test-sized input (130 conditions x 25,000 shots) on one H100:
  2053 s (v15: 2068 s, v14: 2079 s; measured on a different host with the same GPU type than the earlier versions; v13: 1999 s, v12: 1999 s, v11: 1344 s, v10: 1919 s, v9: 548 s, v8: 553 s, v7: 614 s, v6: 547 s, v5: 1190 s).
  Peak GPU memory on the most expensive condition (d5, 25 rounds, 25,000 shots): 5 GiB.
* **Wall-clock guard (refined in v15).** While running, the code measures compile and per-batch times and projects
  the total run time. Only if the projection exceeds the budget (`time_budget_s` in `model_config.json`, 3000 s;
  override with the environment variable `TMDEC_TIME_BUDGET_S`, 0 disables) the remaining d5 conditions are decoded
  in a cheaper way with the same parameters. Reduction levels 1-6 only narrow the gate of the second (joint) stage
  (shots with |logit| < 0.7, 0.5, 0.35, 0.25, 0.12, 0.05 instead of 1.0 are re-decoded), so the closest calls keep
  the joint decoder; level 7 drops the joint stage (v14 and earlier did that at once); further levels halve the depth
  of the first-stage tree (8 -> 4 -> 2 -> 1 -> 0, the last being the plain turbo decoder of v4). The check is
  repeated before every condition and the level is raised until the projection fits. On the reference hardware
  the guard never triggers (the test-sized run needs about 70% of the budget); it exists so that slower hardware
  still yields a complete, valid output and loses as little accuracy as possible.
  Offline numbers, measured with the v15 parameters (saved first-stage and joint-stage outputs; d5 error, mean over the 13 round counts, bZ, bX; validation / first 5,120 training shots of every condition; in brackets the share of the joint-stage work that remains): gate 1.0 0.21597, 0.22628 / 0.21155, 0.22261; gate 0.7 (84%) 0.21606, 0.22632 / 0.21154, 0.22266; gate 0.5 (71%) 0.21629, 0.22635 / 0.21148, 0.22260; gate 0.35 (59%) 0.21657, 0.22652 / 0.21151, 0.22273; gate 0.25 (49%) 0.21686, 0.22659 / 0.21175, 0.22261; gate 0.12 (32%) 0.21756, 0.22722 / 0.21206, 0.22368; gate 0.05 (19%) 0.21822, 0.22761 / 0.21276, 0.22548; no joint stage 0.21845, 0.22871 / 0.21324, 0.22631.
  Forced-budget tests of the guard on the validation set, measured with the v15 parameters (normal run: about 600 s, P 0.77013): budget 500 s -> levels 1-3 after the first d5 condition, 475 s, P 0.76994 (d5 0.22152); budget 420 s -> levels 1-5, 410 s, P 0.76954 (d5 0.22232); with the joint stage dropped (what v14 did for any shortfall): 271 s, P 0.76894 (d5 0.22352).
  The guard depends on elapsed time only, never on the data.

* **Safety net (new in v15).** If the decoder of a condition raises an unexpected error (for example a transient GPU
  fault), the condition is decoded again; if that fails as well, a d5 condition is decoded with the first stage only
  and then with the plain turbo decoder (same parameters, freshly compiled programs). Only if every attempt fails,
  the file of that condition is written with the constant probability 0.25 ("no flip"), so that the output stays
  complete and valid. Every such event is reported on stderr. A normal run never enters this path; it was tested
  by fault injection on a mixed set of 12 conditions (transient fault in every condition: d3 outputs bitwise
  identical, d5 identical up to GPU rounding; fault in every multi-stage decode: first-stage outputs; fault in every
  attempt: valid constant files).

Run: `bash infer.sh INPUT_ROOT OUTPUT_ROOT`.
