# SetRisk — set-of-summary-tokens encoder with a cumulative-hazard multi-time head

One jointly trained neural network (PyTorch). `infer.sh INPUT_DIR OUTPUT_DIR` runs `src/prep.py`
(tokenisation with the packaged train-fit `artifacts.json`) and one forward pass of
`src/model.py::SetRisk` with `model.pt`. Nothing else is evaluated at inference: no trees, no rate
tables, no population time scaling, no second model. A patient's risks depend only on that
patient's own cutoff-bounded events — not on row order, on the other patients in the file, or on
the values of `sample_id` / `stay_key` (`event_group_key` is not read; the one place where a key's
value could matter, and never did, is described under "Invariance and robustness").

**Training has two stages (stated first so that it is not missed).** Stage 1 trains cross-fitted
one-tower copies of the network (items 1-8; 6 epochs, pseudo-index weight 0.5) on parts of the
training partition; each copy computes soft targets for the training rows it did not see
(self-distillation, item 10). Stage 2 trains the released network
once, from scratch, with one optimiser and one loss, on the blend of recorded outcomes and those
targets. The copies and the soft targets are training intermediates: they are not in the package,
are never run at inference and do not vote on any prediction. The inference graph is the single
network in `model.pt`; the two expert towers of item 9 are branches of it, optimised together in
that one run and stored in the one checkpoint.

`EVIDENCE.md` holds the tables, the limits of each claim, the rejected experiments and (appendix)
the longer README text of revisions up to v10i.

## Architecture

1. **Tokens.** Every (patient, event type, code) pair in the cutoff-bounded history is one summary
   token: counts (total / index stay / previous stay / numeric), recency of first and last occurrence,
   and value statistics (last, first, min, max, mean, index-stay mean, pre-index mean) as
   train-quantile normal scores. Types: diagnosis, lab, prescription, administration. A lab code
   is item x unit, and a non-numeric result seen in 20 or more training patients is a code of its
   own; codes seen in fewer than 5 training patients are pooled per type and parent code; at most
   512 tokens per patient are read (0.03 % of the training patients have more).
2. **Token embedding.** Code embedding + parent-code embedding (ICD prefix / lab item / NDC
   product) + type embedding + type-slotted linear projection of the numeric features + per-code
   piecewise-linear value embedding, then a residual MLP.
3. **Set encoder.** 2 pre-norm self-attention blocks over the token set (no positions).
4. **Pooling + trunk.** Per-modality masked means, max, 4 learned-query attention pools, modality
   counts and a demographic / stay-timing MLP feed a residual MLP trunk.
5. **Multi-time head (learned, patient-specific).** For each of the 262 diseases and death,
   `risk(t_k | x) = 1 - exp(-exp(a_j(x)) * F_jk(x))`: `a_j(x)` is the patient-specific log 365-day
   cumulative hazard and `F_j.(x)` a patient-specific cumulative softmax allocation of it over the
   13 intervals. Risks are nondecreasing in time by construction; there is no fixed population
   curve. Four further allocation cells (follow-up to 545 / 730 / 1,095 / 1,460 days, `late`)
   receive training targets only and are not emitted.
6. **Training.** All 262 diseases + death jointly, with the discrete-time survival likelihood of
   the head (`loss_mode: "interval"`): one Bernoulli term per (patient, disease, interval) still at
   risk under the supplied validity masks; unknown outcomes are never treated as negatives. The
   late intervals add training-partition targets beyond day 365, derived by the task's own label
   rules (2.1x the incident events; never inputs). AdamW, cosine schedule over 9 epochs, EMA
   weights, token dropout 0.2 (training only). A learnable per-disease, per-horizon label-domain
   offset absorbs the under-recorded outcomes of ICD-9-era training patients and is dropped at
   inference.
   A cell whose follow-up ended before its horizon gets no gradient (ICD-10-era training rows: 24 %
   as many such cells as labelled ones); giving these cells the soft targets of item 10 was tested
   and changes nothing (`EVIDENCE.md` "Probes after v10q").
7. **Pseudo-index examples (training only).** Each training patient with an earlier stay (68,134
   of 68,175) is also presented with the history truncated at the *previous* discharge — in the
   code, the last recorded event of the stay before the index stay, which in 15 % of these stays
   lies more than an hour after its diagnoses' timestamp
   (mostly discharge prescriptions; cutting at that timestamp instead was tested and changes
   nothing, EVIDENCE.md "Probes after v10k"). The targets are the time-to-first-record of every
   disease rebuilt from the index stay's diagnoses and the post-index labels (`src/pseudo.py`); a
   record made at the index stay is timed at the index admission, not at its discharge as the
   task's label rule would (18 % of those records turn positive at least one horizon early). The
   view is cut on event time: 0.14 % of its events, in 9 % of the training patients, mostly
   laboratory results, became available only after the cut (the real training rows and the
   validation inputs contain no such event). Discharge timing and a view of available events only
   were each tested and change nothing (EVIDENCE.md "Probes after v10n").
   Same network, own training-only offset, likelihood weight `pseudo: 1.0`. A third view cut at
   the first admission was tested and adds nothing (EVIDENCE.md "Probes after v10m").
8. **Masked-diagnosis phenotype head.** In an extra forward pass per step, all diagnosis tokens of
   a random half of the patient's recorded disease families are hidden, and a linear head on the
   patient representation must tell hidden families from families not in the record. The view
   also carries token dropout, and a family that token dropout alone removed (19 % of recorded
   family cells) counts as "not in the record"; counting it as hidden or leaving it out was tested
   and changes nothing (EVIDENCE.md "Probes after v10n"). Its logit enters
   the log hazard of the same disease through a learned per-disease coefficient (`phen_link`). It
   is part of the single network and optimisation; at inference it reads the unmodified record.
   Hiding and predicting every frequent diagnosis code instead of the scored families only was
   tested: the wider task is learned and changes nothing (EVIDENCE.md "Probes after v10m").
9. **Internal expert towers (`experts: 2, towers: true`).** Items 2-5 exist twice. Both experts
   read the same tokens and are trained jointly (half of the likelihood on the combined output,
   half on the experts' own outputs, `mix_loss: 0.5`; the phenotype head is shared). Prediction:
   `1 - exp(-exp(mean_k log H_k(t | x)))`, the geometric mean of the experts' cumulative hazards.
10. **Cross-fitted self-distillation (`distill: 0.5`, training only).** In every at-risk interval
    cell the 0/1 outcome `y` is replaced by `0.5 * y + 0.5 * q`; `q` is the interval probability
    predicted for that training row by single-tower copies of the network (items 1-8,
    `teacher_config.json`, `src/train.py --teach full`) trained on the four hash folds that do not
    contain the row (two cross-fits, seeds 0 and 1, averaged in log hazard). A copy never labels a
    row whose outcome it has seen. Validation rows, labels and predictions play no part.

**What each component is worth** at the published operating point (training-partition
cross-validation with one tower, against four seeds of the complete one-tower configuration; change
in all-disease recall@5 % / AUROC when the component is removed, paired bootstrap SE in brackets):

| removed | recall@5 % / AUROC | reading |
|---|---|---|
| all value statistics (1) | -0.0079 (.0024) / -0.0038 (.0008); panel recall -0.021 | needed |
| parent-code embedding (2) | -0.0070 (.0022) / -0.0027 (.0007) | needed |
| per-code value embedding (2), stage-1 copies rebuilt without it, two seeds | +0.0007 (.0019) / +0.0008 (.0007) | **no measurable contribution** |
| code-level embedding (2); the same with the value embedding removed as well | -0.0002 (.0020) / -0.0013 (.0005); -0.0034 (.0023) / +0.0001 (.0008) | **AUROC only (2.8 SE, one run); recall@5 % not shown to depend on it** |
| set-attention blocks (3) | -0.0042 (.0018) / -0.0008 (.0005); panel -0.0115 (.0047) | needed for the top of the ranking |
| token dropout (6) | -0.0056 (.0022) / -0.0036 (.0007) | needed |
| label-domain offsets; ICD-9-era cells of the under-recorded diseases masked instead (6) | +0.0008 (.0020) / -0.0006 (.0005) | **not shown to be better than masking** |
| four long-horizon cells (5, 6), two seeds | -0.0034 (.0019) / -0.0015 (.0006); mean recall at 3-8 % -0.0039 (.0015) | needed (AUROC and the recall band) |
| pseudo-index rows (7) | -0.0086 (.0022) / -0.0044 (.0007); panel -0.0177 (.0057) | needed |
| phenotype head and link (8) | -0.0115 (.0023) / -0.0046 (.0008) | needed |
| phenotype link only, head kept as auxiliary task (8) | -0.0002 (.0018) / -0.0004 (.0004) | **link not shown to contribute** |
| second expert tower (9): four one-tower runs against three two-tower runs | -0.0025 (.0015) / -0.0018 (.0004); mean recall at 3-8 % -0.0033 (.0011) | supported on AUROC and the recall band |

The three unsupported parts stay because they are in the published weights. Except in the third
and the last row, the soft targets still came from copies with the complete network, so a loss is
a lower bound and a zero is weaker evidence than a loss.

**Three things differ from release v8; none is an architectural change.** (a) 9 epochs
instead of 6: on recorded outcomes 9 epochs gain nothing (-0.0014 (.0028) / -0.0004 (.0010)); on
the blended targets they add +0.0061 (.0017) / +0.0026 (.0004) with two towers. (b) Pseudo-index weight
1.0 instead of 0.5: all-disease readings unchanged (-0.0004 (.0014) / +0.0004 (.0004)), pooled
panel recall +0.0130 (bootstrap SE .0040; .0060 with the seed-to-seed spread), confined to the 17
panel endpoints and carried mostly by one of two runs. It is released as "not lower on any
instrument", not as a demonstrated gain on the reward. (c) Tokens: v10 and its stage-1 copies were
trained on the order-invariant tokens introduced with v8c. v8's weights, the cross-validation row
of the previous configuration in the table below and the nested teacher targets behind the
cross-validation readings (computed once and kept, so that arms stay comparable; arms with rebuilt
stage-1 copies use the current tokens) come from the earlier tokens. Where one configuration was
run on both token versions the difference is inside seed noise (panel recall .3521 against .3479 /
.3466 at 9 epochs, .3465 against .3475 at 6; seed SD .005).

## Structural difference from the baseline temporal GRU

The baseline (`baseline/temporal-gru/longitudinal.py`) embeds single events (code, modality, one
standardised value, missingness), averages all of them and reads at most 512 (the 256 latest, the
rest evenly spaced) in time order with a GRU. One MLP emits 13 hazard increments per disease,
cumulated to monotone risks; it is trained with a positively weighted cross-entropy per (disease,
horizon) cell and shrunk towards prevalence afterwards. A monotone cumulative hazard is therefore
common to both models. What differs:

- **Input: no event sequence.** The history is a *set of per-code summary tokens with value
  distributions* (a patient has two inpatient stays but a median of 127 such tokens, most of
  them laboratory items and drugs, so the order of single events carries little), encoded by set
  attention with hierarchical code embeddings.
- **Head and likelihood.** The cumulative hazard is factorised into a patient-specific 365-day
  magnitude and a learned allocation over time, and it is trained with the interval-censored
  survival likelihood, extended over follow-up intervals up to four years, with training-only
  label-domain offsets for the ICD-9 / ICD-10 recording shift. No calibration step follows.
- **Supervision.** Two further supervised views of the training patients shape the shared
  representation: the pseudo-index view and the masked-diagnosis phenotype task.
- **Experts and targets.** The encoder-to-hazard path exists as two jointly trained internal
  experts whose log cumulative hazards are averaged, and the targets blend each recorded outcome
  with the out-of-sample prediction of cross-fitted copies of the network.

## Validation evidence

Selection uses 5-fold cross-validation on ICD-10-era *training* patients (22,808 out-of-fold
patients, two seeds per arm) scored with the official panel rules. Recall@5 % and AUROC averaged
over the 194 diseases with enough cases are the instrument for general changes; the pooled
`panel_recall_at_5pct` over the 17 endpoints expected on test is read next to it. The official
validation reward is the release gate: new weights are published only if their reward exceeds that
of the published ones. No validation label enters a loss, a target or a feature. Apart from the
gate, validation is read in aggregate only: `train.py` scores it after every epoch (monitoring;
secondary evidence in the first-day experiments), and aggregate validation diagnostics of the
released and the replayed network are reported below and in `EVIDENCE.md`. A second reader audited
this protocol on the stored files and found no leak, no scorer mismatch and no shift between the
cross-validation population and the validation inputs (`EVIDENCE.md` "Probes after v10q").

| | official validation reward | CV panel recall@5 % | CV all-disease recall@5 % / AUROC |
|---|---|---|---|
| baseline temporal GRU (task figure) | 0.2112 | – | – |
| LightGBM reference (task figure; not a component of anything here) | 0.235 | – | – |
| v8c / v8d (previous release: 6 epochs, pseudo weight 0.5) | 0.3408 | .3468 | .3313 / .8157 |
| **v10 (this release: 9 epochs, pseudo weight 1.0)** | **0.3478** | **.3601** | **.3370 / .8187** |
| replay of this release: both stages retrained from the package files (not shipped, not a candidate) | 0.3238 | – | – |
| v10 minus previous (paired patient-bootstrap SE) | +0.0070; on the 17-endpoint reading of the same predictions +0.0026 (.0130) | +0.0133 (.0043) | +0.0056 (.0018) / +0.0030 (.0005) |

**The reward of the shipped file is a high draw of its recipe.** A full replay of both training
stages from the package files gives the same model by every all-disease reading on validation
(recall@5 % -0.0040 (.0051), AUROC +0.0002 (.0011); 365-day risks correlate .993 on the log
scale) but puts 181 instead of 191 of the 628 panel cases into the top 5 %: reward 0.3238 against
0.3478. Two builds of one recipe thus differ by 0.024 on the reward (build-to-build SD about
0.014-0.017), three times the margin by which this release passed the gate. The shipped file was
kept because it was selected before the replay existed; re-drawing builds until one reads high is
what the gate must not become. What the recipe yields on validation is better described as
0.32-0.35 than as 0.348; the case for the configuration is the cross-validation columns (ranked
within each fold model: +0.0173 (.0046) panel and +0.0077 (.0018) all-disease recall against the
previous configuration, 2.7 and 3.4 SE with the seed-to-seed spread), not the validation column.

Not supported: the validation difference to the previous release (6 more of 628 panel cases) is
inside the noise of the validation set. Lower than the previous release on validation: panel
recall@1 % (.112 against .124), panel AUPRC (.105 against .109), calibration slope (.905 against
.955).

## Invariance and robustness

`sample_id` joins the two input files and `stay_key` groups events into stays; `event_group_key`
is not read. A patient's stays are ordered by last-event time, then first-event time, then event
count, and only then by the value of `stay_key`: no two stays of a patient tie even on the first
of these in the training or validation inputs, so the key's value has decided nothing. The
package was run on the public validation *inputs* under (a) a global shuffle of the rows of both
input files with all three keys replaced by fresh opaque strings and (b) a 400-patient subset in
which three patients lost all events and one got unseen codes. Every unaltered patient's 3,419
risks agree with those from the original file to float32 rounding (largest difference 2e-7 under
(a), 7e-7 for the 396 under (b); CPU and GPU agree to 2e-6; the same input twice on the GPU gives
a bit-identical file); the four altered patients get valid risks.
Outputs are finite, in [0, 1] and nondecreasing. The "last" / "first" value of a token is the mean
of the results at its latest / earliest timestamp and all means run over sorted values, so no
statistic depends on row order; inference is float32 on every device.

Malformed inputs: 20 cases on a 300-patient subset of the validation inputs (CPU) — rows of an
unknown event type; missing codes, event types, timestamps, stay keys, units, mapping status or
seconds-before-cutoff; unparsable values; duplicated rows; missing or out-of-range demographics;
extra or re-ordered columns and other Arrow types; reversed sample order; events of unknown
samples; patients without events; an events file without rows; one- and two-patient inputs. Every
case exits 0 with a valid file in the row order of `samples.parquet`, and patients whose rows were
not altered keep bit-identical risks (a patient scored alone agrees to 3e-8, two patients to 2e-7). Three cases (a
diagnosis row without a code; an events file without rows, for 300 patients and for one) ended
revisions up to v10j with an error and no file. They are fixed since v10k, a missing age now
reads as 60 (the centre of the age feature) rather than an undefined value, and the predictions on
the well-formed validation inputs are bit-identical to v10j (table in `EVIDENCE.md`).

At hidden-test size (the validation inputs three times, 11,745 patients, rows shuffled) the
package takes 11 s on the GPU, or 69 s and 6 GB of RAM without one, and every replica's risks are
within 3e-7 of its original's. The forward pass holds at most 5.2 GB of GPU memory (8.0 GB on the
device); since v10q the length-sorted batches run longest first — shortest first, the allocator
reserved 23 GB at this size — with bit-identical risks. If the GPU attempt raises (tested with 7,
6 and 4 GB free), `src/infer.py` repeats the same forward pass on the CPU; if the process dies,
`infer.sh` starts it once more with the GPU hidden. An error unrelated to the device still ends
non-zero and writes no file. The predictions file is written under a temporary name and renamed.

`src/model.py` and `src/train.py` carry switches of experiments that were rejected; all are off
in `config.json`, and `model.pt` holds 133 tensors with 23,021,065 parameters.

## Reproduction (replayed end to end from the package files, 2026-11-11)

```
R=/some/empty/dir; mkdir -p $R; cp -r src config.json teacher_config.json README.md EVIDENCE.md $R/; cd $R
export NDP_ROOT=$R                 # working directory of train.py / pseudo.py / ambig_map.py
python src/prep.py --input /workspace/data/train --out cache/train --artifacts cache/artifacts.json \
    --fit --labels /workspace/data/train/label_windows.parquet --with-first
python src/prep.py --input /workspace/data/public/validation --out cache/val --artifacts cache/artifacts.json \
    --labels /workspace/data/trusted/validation/label_windows.parquet      # validation: monitoring / selection only
python src/ambig_map.py                           # cache/icd9_ambig_map.json (training labels only)
python src/pseudo.py                              # pseudo-index targets (config.json: pseudo > 0)
python src/pseudo.py --late 545,730,1095,1460     # ... at the late horizons (config.json: late)
# stage 1 (config.json: distill > 0): cross-fitted teacher copies -> soft/ktf2_s{0,1}_full.npy
python src/train.py --name ktf2_s0 --set "$(cat teacher_config.json)" --teach full
python src/train.py --name ktf2_s1 --set "$(python3 -c 'import json; c = json.load(open("teacher_config.json")); c["seed"] = 1; print(json.dumps(c))')" --teach full
# stage 2: the released network (frozen config; reads the teacher targets named in config.json "soft")
python src/train.py --name NAME --set "$(cat config.json)" --full runs/NAME
cp teacher_config.json runs/NAME/
python src/package.py runs/NAME OUT_DIR --readme README.md --evidence EVIDENCE.md && bash OUT_DIR/infer.sh INPUT_DIR OUTPUT_DIR
# selection (not needed for a rebuild): 5-fold CV of the frozen configuration on nested teacher
# targets soft/kt_s{0,1}_f<fold>.npy (`--teach cv`; kt_s1: the same command with seed 1, as above)
python src/train.py --name kt_s0 --set "$(cat teacher_config.json)" --teach cv
python src/train.py --name NAME --set "$(python3 -c 'import json; c = json.load(open("config.json")); c["soft"] = "kt_s0,kt_s1"; print(json.dumps(c))')"
```

One H100: 1.2 CPU-minutes for the first five commands, 6 + 6 minutes for stage 1, 8 minutes
for stage 2 on an idle GPU (13 in the replay, which shared the GPU), 9 s for packaging and
inference. The `--evidence` option and the last selection command were added to this block and
tested on 2026-11-12. The replay ran `train.py` / `pseudo.py` with the `NDP_ROOT` lines shipped
since v10c and read the packaged ambiguity map (`ambig_map.py` rebuilds it byte for byte). It
reproduced tokens, labels and sample tables byte for byte, the vocabulary / quantile artifact in
the five keys the code uses (the shipped file carries a sixth, `alias`, left by a rejected
experiment and switched off in `config.json`) and the pseudo-index targets in every array the
configuration reads; the sources of this revision give the same files (`dx_roles.npz` up to row
order). It did not
reproduce the weights (GPU training is not bit-reproducible here): the replayed network's risks
agree with the shipped ones to a per-disease rank correlation of .987 (median), and its validation
readings are those given above (0.3238 against 0.3478). `train.py` evaluates the validation split
after every epoch for monitoring only; no validation label enters a loss, a target or a feature,
and the frozen configuration fixes the number of epochs.

Inference needs python3, torch, numpy, duckdb and pyarrow (scipy optional); training also needs
scipy, scikit-learn and the task's `/workspace/evaluation/panel_scoring.py` (per-epoch
monitoring). All are in the task image. Scope: scores rank recorded inpatient diagnoses under the
task's censoring and competing-death semantics; they are not statements about biological disease
onset.
