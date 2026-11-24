# C72: joint mean calibration

Run `bash infer.sh INPUT_ROOT OUTPUT_ROOT`. The package accepts arbitrary basal
gene panels and CRISPRi target requests and writes count-scale
`predictions.h5ad` in the required gene order.

For targets measured in training, frequency-adjusted source responses are
combined using basal expression, gene availability and basal covariance.
For unseen targets, GO-neighbor responses and a rank-128 semantic ridge model
use packaged ESM-2, GO and training-line dependency features. Source validation
decides whether each optional component is active; see the JSON configuration.

Supported responses in both branches receive population-mean count calibration:
40 bounded L-BFGS-B steps, ridge 0.001, count multipliers between 0.25 and 4.
This corrects sampling and count-realization error while preserving direct-target
raw counts and zero positions. Solves can remain truncated. Unsupported targets
use the available direct-knockdown or sampled-basal fallback.

Training uses only the mounted K562, Jurkat, HCT116 and HEK293T release and priors,
with seed 20261021. All weights and preprocessing needed for inference are local.
There are no context-identity or request lookups. SE-600M is not required.
Dependencies are the installed NumPy, SciPy, pandas, anndata and PyTorch runtime.
Calibration uses one GPU when available, with a sparse CPU fallback.

The full relocated package check passed on 120,000 cells and 18,080 genes in
212.7 seconds. The complete development LOCO mean is 0.145985; hidden-test reward
is unknown. Current gains mainly improve conserved-response transfer and count
realization. Context-specific strength and direction reversals remain weak.
Reproduction, source gates, controls and limitations are documented in
`research/instruction.md` and `research/research_report.md` outside this standalone
inference package.
