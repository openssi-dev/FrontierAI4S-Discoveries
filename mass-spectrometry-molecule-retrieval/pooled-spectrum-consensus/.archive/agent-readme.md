# MassSpecGym v1.5 retrieval package: five scratch-trained GLACIER simulators (tolerance-matched distance of their mean prediction) + formula-transformer inverse branch (five networks trained with spurious-peak augmentation, reading the union of a pool's spectra) + train-fold library-neighbour branch + measured intact-ion term + cross-pool consensus term + pool aggregation

Interim release (the research loop continues; see `EXPERIMENTS.md` at the package root).

## What it does

`bash infer.sh INPUT_ROOT OUTPUT_ROOT` reads `queries.jsonl` and `candidate_pools.jsonl` and
writes `OUTPUT_ROOT/rankings.jsonl` with one complete ranking per query. Four
components score every candidate from the query spectrum, their distances are added, and a
fifth transfers evidence between related pools of the input.

**The rankings of one input are computed jointly.** Three steps use the other queries of the
same input: the union spectrum read by the inverse branch (item 2; new in this release,
E72) and the pool mean (item 7), both over the queries naming the same candidate pool, and the
cross-pool consensus term (item 6; spectra of *other* pools that resemble the query
spectrum). The ranking of a query therefore depends on which other queries the input
holds, and a subset of an input is ranked differently from the whole input (Validation:
"It depends on the input set"; Limits). No label, no stored answer and no fitted
per-query parameter is involved in any of the three.

1. **Forward branch (spectrum simulation).** Every supported candidate SMILES is simulated
   with a GLACIER forward model (ms-pred commit `ed8311f2`, vendored under `vendor/ms_pred`)
   under the query's adduct, instrument and rounded collision energy (missing energy -> the
   model's "no energy" embedding; missing instrument -> `Unknown`). Simulations are
   deduplicated across queries. Each observed spectrum (top-50 peaks, square-root
   intensities) is compared with each simulated candidate spectrum (top-100 predicted
   fragments) by a Jensen-Shannon distance, with three global, label-free choices selected
   on validation (`views` in `model_config.json`):
   - **fragment-only view**: observed and predicted peaks at or above `precursor_mz - 0.5`
     are left out before normalization; a spectrum with no fragment peak falls back to the
     binned full-spectrum distance;
   - predicted intensities are raised to the power 0.75 before normalization;
   - **tolerance-matched comparison** instead of fixed 0.01 Da bins:
     every predicted peak is assigned to the nearest observed peak if it lies within
     `max(ppm x m/z, floor)` of it; the divergence is taken over the observed peaks and the
     predicted intensity that matches no observed peak counts as its own outcome. The
     tolerance depends only on the query's `instrument_type`: max(10 ppm, 1 mDa) for
     `Orbitrap`, max(20 ppm, 4 mDa) for every other or missing instrument
     (`match_ppm`, `match_floor_mda`, `match_by_instrument`).
   Unsupported candidates get distance 1. The package holds **five** simulators (see
   Model). For every candidate the five members' matched
   predictions (the predicted probability assigned to each observed peak and, with it, the
   unmatched remainder) are averaged and compared once with the observed spectrum
   (`"ensemble": "prediction"`).
2. **Inverse branch (fingerprint prediction;** `inverse.py`, `invrun.py`**).** The branch
   reads one *input spectrum* per query. **New in this release (E72): where a pool has
   several spectra of one kind, the input spectrum is their union** (`inverse.input` in
   `model_config.json`). The query spectra of one pool that share the adduct and the
   condition class (`[M+H]+` with a recorded collision energy, or anything else) form a
   group; they are spectra of one unknown. In a group of three or more spectra the peaks
   of all its spectra (each scaled to its base peak) are sorted by m/z, peaks closer than
   a tolerance to their neighbour become one peak at their intensity-weighted mean m/z,
   and every spectrum of the group is replaced by this union spectrum. The intensity of
   a union peak is
   - in groups of `[M+H]+` spectra with a collision energy (typically an energy series):
     the square of the mean square-root intensity over the spectra of the group, a
     spectrum without the peak counting as zero (tolerance 10 mDa);
   - in all other groups (repeated measurements without a recorded energy, `[M+Na]+`):
     the **share of the group's spectra that contain the peak** (tolerance 5 mDa) - how
     often a peak recurs, not how strong it is.

   Spectra in groups of one or two are read as they are. Every query keeps its own
   instrument and collision energy as context of the network. The union depends on the
   group as a set, not on the order of the queries, and reads spectra, pool ids, adducts
   and the presence of an energy - no label, candidate, precursor m/z or position.
   For every pool and every *distinct molecular formula among its
   candidates* (computed from the candidate SMILES), each input spectrum of the pool is annotated
   under that formula: its 100 strongest peaks are matched to heavy-atom sub-compositions of
   the candidate formula (adduct-shifted, tolerance `max(20 ppm, 0.004 Da)`, RDBE >= 0) and
   the 48 strongest explained peaks are kept (50 and 24 up to the previous release; the
   networks were trained with at most 24 peaks per row, see Limits). A 25.0 M-parameter transformer
   (`FormulaFormer`: root-formula token with adduct / instrument / collision-energy context,
   peak tokens with sub-formula, neutral loss and intensity, pairwise formula-difference
   attention biases) predicts a 4096-bit Morgan fingerprint (radius 2). The predicted bit
   probabilities are averaged over all spectra of the pool (`"pooled": true`), and the
   inverse distance of a candidate is the cosine distance between that mean probability
   vector **under the candidate's own formula**, raised element-wise to the power 0.7, and
   the candidate's fingerprint (`"score": {"members": "probability", "power": 0.7}`). The
   power lifts bits the network predicts with a low but non-zero probability; it is one
   global constant selected on validation. The branch holds **five networks** of one
   architecture (E70: their simulated training rows carry random
   spurious peaks, and each network has one further augmentation setting; see Model); their pooled
   probability vectors are averaged before the power is applied. Their training data
   include spectra that this project's own forward models simulated for the structures
   of the supplied corpus (see Model). The hypothesized formula is always
   the formula of the candidate being scored; no label, no true formula and no
   precursor-m/z error enters the branch (the precursor m/z is not an input of the network
   or of the annotation). Candidates with elements outside the supported list or with more
   than 4 M heavy-atom sub-compositions get inverse distance 1.
3. **Library-neighbour branch (**`library.py`**).** A memory-based
   component: `model.pt` holds a library of the **train fold** (194,119 spectra as binned
   fragment and neutral-loss vectors, and the 4096-bit Morgan fingerprints of their 25,046
   structures). A query spectrum is compared with every library spectrum,
   `similarity = 0.5 x (fragment cosine + neutral-loss cosine)` (0.01 Da bins, square-root
   intensities, peaks at or above `precursor_mz - 0.5` dropped, query peaks spread to the
   two adjacent bins; the neutral-loss view bins `precursor_mz - m/z`); the similarity of a
   library molecule is the maximum over its spectra. The 20 most similar library molecules
   (plus every molecule tied with the 20th among the 32 most similar, so that the vote does
   not depend on the library order) vote for the candidates that resemble them:
   `score(c) = sum_j s_j^6 x Tanimoto(c, m_j) / sum_j s_j^6 - prior(c)`; the library
   distance is `-score(c)`. `prior(c)` is the mean Tanimoto similarity of the candidate to a
   fixed sample of 1,024 library molecules: it removes the part of the score that does not
   depend on the query spectrum (how much a candidate resembles train-fold molecules in
   general), so the branch carries spectrum-specific evidence only. Train-fold molecules
   are not candidates' answers: the benchmark split keeps train, validation and test
   molecules apart, the neighbours act as structural analogues (median Tanimoto of the best
   neighbour to the validation label 0.16), and with neighbours taken from a *different*
   query the branch gives nothing (control below). No query, pool, label or fold other than
   train is in the library, and nothing is fitted at inference.
4. **Measured intact-ion term (**`ionterm.py`**).** An MS/MS spectrum
   often still contains the unfragmented ion (53 % of the train-fold spectra have a peak
   within 20 mDa of it). For every candidate the term asks whether the spectrum has a peak
   at *that candidate's own* ion mass - the monoisotopic mass of the candidate's formula
   (from its SMILES) plus the adduct shift - and how far the nearest observed peak is from
   it. The signed distance `e` is scored with an error model fitted on the train fold (see
   Model): per acquisition class - (`[M+H]+` with energy, `[M+H]+` without, `[M+Na]+`) x
   (`Orbitrap`, `QTOF`, other) - a Gaussian core with a relative width and offset plus a
   uniform background over the window `W` = 20 mDa,
   `term = -log((1 - b) exp(-z^2 / 2) + b sqrt(2 pi) sigma / (2 W))`,
   `z = (e - offset_ppm x m) / sigma`, `sigma = sigma_ppm x m`. A candidate with a peak at
   its ion mass gets a term near 0, one without gets the "no peak" value (3.4 - 7.4 on
   validation, depending on class and mass). The term depends on the candidate only through
   its formula: it separates candidates of *different formulae* and gives isomers the same
   value. On validation 40 % of the queries have at least one candidate with such a peak.
   Only measured peaks are read: **the reported `precursor_mz` field is not an input of
   this term** (see Limits). Queries with an adduct other than `[M+H]+` / `[M+Na]+` or
   without peaks get no term; a candidate whose formula the candidate store cannot
   represent gets the "no peak" value.
5. **Fusion of the four components.** `fused = forward + w x inverse + u x library + v x ion` with fixed rules on
   acquisition metadata and pool structure (`inverse`, `library` and `ion` in `model_config.json`):
   `w = 1.0` for `[M+H]+` spectra with a recorded collision energy, otherwise
   `w = max(0.2, 0.5 / n)`, where `n` is the number of query spectra that name the same
   `candidate_pool_id` (0.75 and `max(0.05, 0.5 / n)` up to the previous release; re-selected
   for the union input, E72); `u = 0` for `[M+H]+` spectra with a recorded collision energy,
   otherwise `u = 0.4`; `v = 0.05` for `[M+H]+` spectra with a recorded collision energy,
   otherwise `v = 0.01`. Global constants selected on validation; nothing is fitted per
   query.
6. **Cross-pool consensus term (**`consensus.py`**).** Spectra of
   related molecules resemble each other, and an input usually holds many related unknowns.
   The term transfers structure evidence between the pools of one input - the idea of
   annotation propagation in molecular networks, with the package's own current first
   candidates in place of known identities. It reads the input spectra, the candidate
   pools and the fused distances of item 5, nothing else:
   - every spectrum is compared with the spectra of all **other** pools of the input by the
     similarity of the library branch (item 3: `0.5 x (fragment cosine + neutral-loss
     cosine)`, 0.01 Da bins); the similarity `s_B` of a pool `B` is the maximum over its
     spectra;
   - every pool `B` has *current answers*: its first 10 candidates `b` under the pool mean
     `D_B` of the fused distance, weighted
     `P_B(b) = softmax(-(D_B(b) - min D_B) / 0.02)` (ties by candidate id);
   - a candidate `c` of the query's pool receives from pool `B` the evidence
     `e_B(c) = sum_b P_B(b) x Tanimoto(c, b) - prior(c)` (4096-bit Morgan fingerprints);
     `prior(c)` is the mean of the first sum over **all** pools of the input - what `c`
     gets from resembling the input's current answers in general. Subtracting it leaves
     the evidence that depends on the query spectrum;
   - the 10 most similar pools vote (plus every pool tied with the 10th among the 32
     retrieved, so that the vote does not depend on the order of the input):
     `vote(c) = sum_B s_B^3 x e_B(c) / (sum_B s_B^3 + 0.5^3)`, and
     `distance = fused - vote` for every query (`consensus` in `model_config.json`:
     `answers`, `temperature`, `k`, `top`, `power`, `absorb`, weights 1 / 1).
   The constant `0.5^3` acts as a neighbour of similarity 0.5 that carries no evidence: a
   spectrum that resembles nothing else in the input gets a vanishing term, and on an
   input of one pool the term is absent. Nothing is fitted or stored; no label, candidate
   position or table of molecules is read; the "answers" are the fixed model's own
   predictions for the same input, right or wrong. One round only: the answers come from
   the fused distance of item 5, not from the output of this step.
7. **Pool aggregation (multi-spectrum evidence).** Queries that name the same
   `candidate_pool_id` are spectra of the same unknown, so the final distance of a candidate
   is the mean of its distances (`fused - vote`) over all scored spectra of that pool
   (`pool_aggregation: 1.0`). This uses only the supplied inputs: no labels, no formulae, no
   candidate positions. With weight 1 all spectra of a pool receive the same ranking.
8. Candidates are sorted by distance, ties by candidate id.

## Model

- **Forward members**: five GLACIER networks (15.1 M parameters each), all descending from
  **random initialization**, trained under all acquisition conditions (194,119 train
  spectra), batch 32, stock cosine intensity loss; EMA weights. Source checkpoint sha256:
  - run B, seed 1 (`research/runs/B-all-b32`), train fold only: step 20,000
    `80ec4715663e505007412e3d89dbe6020cd145713840c15affaf82604fc5765c`, step 30,000
    `0228e4fa0589333f02db8223e49d6ecd23cd100d1a6182ad268d9db4f8468798`;
  - run B2, seed 2 (`research/runs/B2-all-b32-seed2`), train fold only: step 20,000
    `ac3c85cdabfb5f68ca3ca506732f1f8e79fa6e9f3d5bf5fa574b6e1f3249312c`, step 30,000
    `f11667b8ee56a15c82d26ab9052816ecc63f2081eaa6fd4ea82d38d1e2a36ce1`;
  - **fork S2** (`research/runs/S2-B20k-synth`): run B's own training state at step
    20,000 continued to step 30,000 with an additional auxiliary intensity loss on 32
    spectra per step of the task-supplied `synthetic_augmentation` corpus; step 30,000
    `44742fa31f337e59b543d903018780560569c2e8e50a008ba008859c8440e3a2` (E47).
- **Inverse members**: five `FormulaFormer` networks (dim 512, 6 layers, 8 heads,
  24,997,832 parameters each), **randomly initialized**, binary cross-entropy on Morgan
  bits, batch 512, 50,000 steps, seed 1, EMA weights. They have the training data of the
  two networks of the previous release (below) and one augmentation that is new (E70):
  **with probability 0.5 a simulated training row receives 1 to 12 spurious peaks** -
  random sub-compositions of the row's own formula (a common size fraction with a
  per-element scatter of 0.35, hydrogen count uniform up to the RDBE bound of the
  annotation), intensity `0.05 + 0.95 u^3` with `u` uniform - after which the 24
  strongest peaks of the row are kept, as for a measured spectrum. A measured spectrum
  contains such peaks (chimeric and noise peaks whose mass fits a sub-formula of the
  hypothesized formula are annotated like fragments); a simulated one does not. The
  generator reads no spectrum. The five networks differ in one further setting each
  (checkpoint `step-0050000-ema.pt` of each run; recipes in `research/runs/<run>/recipe.json`):

  | run (`research/runs/`) | further setting | checkpoint sha256 |
  |---|---|---|
  | `I16-ff512x6-real08-corpus2+train3-noise05` | none | `035b6418b0be40e11479e170e5c926b352bc56cd8ce823cdfa88169421c91ff1` |
  | `I18-ff512x6-real08-corpus2+train3-noise05-real025` | spurious peaks also on train-fold rows, probability 0.25 | `2eb34f936b8645b0eaabfcb2a483c2c88d6fb640937a89c66cda6a9def1ef267` |
  | `I19-ff512x6-real08-corpus2+train3-noise05-jit08` | log-normal intensity jitter of the simulated rows 0.8 instead of 0.15, base peak renormalized | `7b95edd35fa25625b8ad091d901545d59b5257c95122f7912931317abbc42701` |
  | `I20-ff512x6-real08-corpus2+train3-noise05-near067` | 67 % of the spurious peaks are a small formula step away from one of the row's own peaks | `0e017ce27059d5215f38a8b16124408a8a2e3e61c4b86704751485e6a6f610de` |
  | `I21-ff512x6-real08-corpus2+train3-noise05-real05` | spurious peaks also on train-fold rows, probability 0.5 | `152cbfe71ab16096186443adff88b0ad14cce4dae65c655858476185167d5ebc` |

  The only data-derived part of the augmentation is the table of 64 formula steps of
  I20 (`research/inv/noise_deltas.json`, `training/analysis/noise_deltas.py`): the most
  frequent differences between a measured peak that a simulation lacks and the nearest
  simulated peak, counted on **train-fold** spectra against simulations of the same
  train-fold molecules by train-fold-trained forward members. No validation or test
  record entered it. Their training data have three sources:
  - the MassSpecGym v1.5 train fold (194,119 spectra annotated under their label formula,
    sampled with weight `spectra_of_molecule ** -0.5`): 8 % of every batch;
  - the task-supplied `synthetic_augmentation` corpus (2,333,477 ICEBERG-simulated spectra of
    435,076 structures): 46 % of every batch. The task documents describe this corpus as
    held-out-clean optional training data available to every method; our check found 0
    structures (2D InChIKey block) shared with validation labels;
  - **self-simulated spectra (E60)**: 46 % of every batch. The
    structures are those of the same supplied corpus and no others. They were simulated
    with this package's own simulation code by two of its forward members - run B step
    30,000 and run B2 step 30,000, both trained on the train fold only; the fork member S2
    is left out because its auxiliary loss saw corpus rows - under (adduct, instrument,
    collision energy) conditions copied (a) from two of the structure's own corpus rows
    (868,083 spectra) and (b) from three train-fold rows of similar precursor mass
    (1,163,218 spectra), which brings in `[M+Na]+` and spectra without a recorded energy,
    conditions the corpus does not contain. A simulated spectrum (mean of the two members'
    predictions; peaks at or above 2 % of the base peak, at most 24, annotated under the
    structure's formula) is a training row like any other. 2,031,301 rows of 434,950
    structures; store manifests `research/inv/selfsim/*.manifest.json`, source
    `training/inv/selfsim.py`. This is data generated from supplied structures by networks
    that were themselves fitted to the train fold only: no validation or test spectrum,
    label, structure or candidate pool was simulated or otherwise read for training.
- **Train-fold library** (`research/library/manifest.json`, asset sha256
  `22d1ddb216eef78d5040209ff6526371e5fcd8aac88e68a36823b6d5e73b3712`): built by
  `training/build_library.py` from `train.jsonl` only (source sha256
  `de7f46e91f7b67eb5ca67468381abbdb20a8f739a0ae4b27070276798ecad0fc`): 194,119 spectra,
  25,046 molecules, 6.77 M fragment and 6.76 M neutral-loss entries, 1,024 prior-sample rows
  (`numpy.random.default_rng(0)`). It is fitted data of the model in the same sense as
  network weights - a nearest-neighbour model over the training fold - and is declared
  here because it is not a gradient-trained tensor. It contains no validation or test
  record. `model_config.json` -> `library_asset` repeats the manifest.
- **Intact-ion error model** (`research/inv/ion_error_table.json`, sha256
  `39aca3a714fd25a20cbaba4d46942764b52d730828a4b8205bf46ac5fc2a6225`; repeated in
  `model_config.json` -> `ion_asset` and stored in `model.pt`): fitted by
  `training/analysis/ion_fit.py` on the **train fold only**. For each of the 194,119 train
  spectra: the signed distance between the ion mass of the spectrum's label formula and the
  nearest observed peak, kept if within 20 mDa; per acquisition class a two-component
  mixture (Gaussian core with relative width and offset + uniform background) by 200 EM
  iterations. 27 fitted numbers:

  | class | train spectra | peak within 20 mDa | offset (ppm) | sigma (ppm) | background share |
  |---|---|---|---|---|---|
  | `[M+H]+` with energy, Orbitrap | 64,738 | 0.507 | +0.36 | 1.51 | 0.020 |
  | `[M+H]+` with energy, QTOF | 34,603 | 0.511 | +0.03 | 4.35 | 0.087 |
  | `[M+H]+` with energy, other instrument | 36 | - | (row of QTOF) | | |
  | `[M+H]+` without energy, Orbitrap | 51,704 | 0.548 | -0.94 | 2.94 | 0.120 |
  | `[M+H]+` without energy, QTOF | 11,931 | 0.626 | +0.67 | 4.58 | 0.080 |
  | `[M+H]+` without energy, other instrument | 3,467 | 0.670 | +0.85 | 4.27 | 0.102 |
  | `[M+Na]+`, Orbitrap | 24,454 | 0.495 | -0.87 | 2.94 | 0.183 |
  | `[M+Na]+`, QTOF | 2,361 | 0.860 | +1.12 | 4.10 | 0.080 |
  | `[M+Na]+`, other instrument | 825 | 0.931 | +3.00 | 2.97 | 0.032 |

  Like the library it is fitted data of the model, declared here because it is not a
  gradient-trained tensor. No validation or test record entered the fit; validation chose
  only the two weights `v`.
  **Provenance note:** `model_manifest.json` keeps the contract's literal
  `training_provenance.data` value ("MassSpecGym v1.5 train fold") because the contract fixes
  the manifest fields; the additional supplied synthetic training corpus (inverse members,
  forward member S2) and the self-simulated spectra of its structures (inverse members) are
  declared here and in `model_config.json` (`members[].training_data`,
  `inverse_members[].training_data`, `inverse_members[].self_simulated_store`), the
  train-fold library and the train-fold intact-ion table in `library_asset` and
  `ion_asset`. All of these are training *data* or statistics of it - supplied with the
  task, or generated from supplied structures by networks of this project that were trained
  from random initialization on the train fold - and not pretrained assets: no pretrained
  weights, no published GLACIER / MIST / ICEBERG weights and no external model are used at
  any point.
- Validation never contributed a gradient or a library entry. Validation labels selected:
  the checkpoint steps and the member combinations, the matching tolerance per instrument
  class, the ensemble rule, pooled scoring, the three inverse fusion constants (two of them
  re-selected in this release for the union input: eleven weight pairs in the full rule,
  E72), the input of the inverse branch (union or not, the two intensity rules and
  tolerances, the smallest group, the peak budget: about thirty inputs scored for the
  inverse branch alone on the full fold, E72), the inverse score (mean probability, power 0.7; about forty
  scoring functions were compared on the full fold, E59), the training recipe of the inverse
  members (which simulated rows enter; seven runs and their pairs compared, E60 / E61 / E63; the
  spurious-peak augmentation, its rate and the set of five networks: eight runs and
  thirteen ensembles of them compared on the full fold, E70), the two weights
  of the intact-ion term (twelve weight pairs, after about 230 scored variants of the term's form and weights
  showed one plateau, E64), the settings of the cross-pool consensus term (10 answers,
  temperature 0.02, 10 neighbours, power 3, absorbing constant 0.5, weight 1, prior on,
  one round; about eighty settings were scored on the full fold, E65), and for the
  library branch its similarity (fragment +
  neutral-loss sum; fragment-only and loss-only were tried), `k = 20`, the power 6, the
  prior correction and the two weights (`u = 0 / 0.4`) - more than a hundred fused settings
  were scored on the full validation fold (E48), so the reported gain carries selection
  noise.
- `model.pt` (927 MB, sha256
  `983068f579f829c65c3f3f63d33319876c383c3150834a6729354d4972a8ce6c`) is a single PyTorch
  file holding the forward member list, the inverse member list, the library tensors and
  the intact-ion table. **It is byte-identical to the `model.pt` of the previous release
  `sjhb_7v0`**: no weight, library entry or table changed in this release. What changed
  is inference code and configuration: `invrun.py` (union spectra, peak budget),
  `infer.py` (the candidate store of the inverse branch is built from the union spectra)
  and the `inverse` block of `model_config.json` (`input`; `weight_domain` 1.0,
  `weight_other` 0.2). `infer.sh`, `fastfeat.py`, `inverse.py`, `library.py`,
  `ionterm.py`, `consensus.py`, `model_manifest.json` and `vendor/` are byte-identical to
  `sjhb_7v0`; without the `input` entry the code computes what `sjhb_7v0` computed.
  Since `sjhb_7v0` the three accumulations of `consensus.py` are element-wise products
  reduced along one axis instead of an `index_add_` with repeated indices, a
  matrix-vector product and an `einsum`. The term is the same to 6e-16; the reason is
  reproducibility: on a GPU the `index_add_` of `kyd8miv4` left about 3e-16 of
  run-to-run noise in the term, which reordered candidates whose scores are *exactly*
  tied (candidates of one pool with identical fingerprints and identical simulated
  spectra, mostly stereo variants of one structure). Three runs of one build on the
  validation fold gave three different ranking files (41 pools between the first two; in
  one of them the first candidate changed among three tied wrong candidates; Hit@1, Hit@5
  and Hit@20 were identical). With the new sums the term is bit-identical from run to run and bit-identical
  for such candidates, so exact ties are broken by candidate id as everywhere else in the
  package, and two runs write byte-identical rankings (E70;
  `research/logs/consensus-determinism-5Ms-N5-L-ion-net-old.log`, `-new.log`,
  `research/logs/fullfold-5Ms-N5-L-ion-net2-again.cmp`; this build:
  `research/logs/fullfold-5Ms-N5u48-L-ion-net2-again.cmp`).

## Validation (selection evidence; not comparable to the test reference)

Full validation fold, 19,429 queries / 3,386 pools, query-set sha256
`7e6f5034f6196d3f18afe31ec8cfc24305b12d09b6cd04293da061cd3f7746e6`. Official scorer
(`/workspace/evaluation/score.py`), report `research/logs/fullfold-5Ms-N5u48-L-ion-net2.report.json`.

| ranking | Hit@1 | Hit@5 | Hit@20 | 95 % CI Hit@1 (molecule-group bootstrap) |
|---|---|---|---|---|
| **released** (`sjhb_7v0` with union spectra and 48 peaks as input of the inverse branch, inverse weights 1.0 / 0.2; the whole fold as one input) | **0.8173** | 0.8738 | 0.9045 | 0.7603 - 0.8619 |
| previous release `sjhb_7v0` (`kyd8miv4` with five inverse networks trained with spurious-peak augmentation) | 0.8063 | 0.8759 | 0.9169 | 0.7495 - 0.8513 |
| previous release `kyd8miv4` (`qo3ligq0` + cross-pool consensus term) | 0.8022 | 0.8719 | 0.9164 | 0.7445 - 0.8469 |
| release `qo3ligq0` (five forward members, two inverse networks, library branch, intact-ion term) | 0.7713 | 0.8797 | 0.9377 | 0.7153 - 0.8193 |
| release `2neva96r` (one inverse network trained with self-simulated spectra; no intact-ion term) | 0.7591 | 0.8761 | 0.9364 | 0.7022 - 0.8064 |
| release `hun9z36i` (three inverse networks; inverse score = power 0.7 of the mean probability) | 0.7525 | 0.8728 | 0.9292 | 0.6961 - 0.8005 |
| release `z3hoccsj` (five forward members + inverse + library branch) | 0.7481 | 0.8744 | 0.9313 | 0.6932 - 0.7960 |
| release `q4j2rs0g` (four forward members + inverse) | 0.7327 | 0.8565 | 0.9156 | 0.6762 - 0.7808 |
| release `ue3i0ea7` (same four members, mean of member distances) | 0.7316 | 0.8563 | 0.9152 | 0.6760 - 0.7796 |
| release `meqq___h` (forward pair of run B, 0.01 Da bins) | 0.7384 | 0.8418 | 0.9104 | 0.7015 - 0.7736 |
| release `1yfse16j` (same forward pair, inverse I1 50k only) | 0.7265 | 0.8372 | 0.9033 | 0.6895 - 0.7628 |
| release `xjj2vs5c` (forward pair only) | 0.6539 | 0.8177 | 0.8925 | 0.6164 - 0.6942 |

Paired difference to `sjhb_7v0` by the official scorer (molecule groups resampled):
**+0.0111 [-0.0049, +0.0273]** - the interval includes zero. Per query the result is
decided by a few pools of 27 to 80 spectra that changed sides (three gained, two lost;
together +94 of the +215 queries). Counted per pool the gain is clearer and small:
pool-macro Hit@1 0.8866 against 0.8813, **+0.0053 [+0.0012, +0.0097]**, 35 pools gained
and 17 lost (next section). **Hit@5 did not gain and Hit@20 fell**: per query -0.0020 and
-0.0124, per pool -0.0009 [-0.0041, +0.0021] and **-0.0035 [-0.0062, -0.0009]** (at rank
20: 5 pools gained, 17 lost) - the price of the larger inverse weight outside the stock
domain (next section; Limits). Both also remain lower than in
`qo3ligq0` (0.8797 / 0.9377), the effect of the consensus term on one pool of 542 spectra
described below. Strata of the official report:
`[M+H]+` 0.876, `[M+Na]+` 0.635; recorded collision energy 0.864-0.958, missing energy
0.685; Orbitrap 0.812, QTOF 0.859, no instrument 0.788; stock GLACIER domain (`[M+H]+` with
energy) 0.945, other 0.689 (`sjhb_7v0`: 0.941 / 0.671). These numbers hold for the fold
given to the package as **one input** of 19,429 queries; see "It depends on the input set".

### The change against `sjhb_7v0` (E72): the inverse branch reads the union of a pool's spectra

All weights, the library and the tables are those of `sjhb_7v0` (`model.pt` is
byte-identical). Changed: what the inverse networks read (item 2) and two of the three
inverse weights of the fusion (item 5). Nothing was trained for this release.

**Why.** Up to `sjhb_7v0` the inverse networks read one spectrum at a time, and only their
outputs were averaged over the pool. The spectra of a pool are measurements of one
compound: mostly an energy series inside the stock domain, repeated measurements without
a recorded energy outside it. The union of an energy series shows more fragments than any
of its members, and a peak that recurs in repeated measurements is more likely a fragment
than a peak seen once. The release was weakest where pools are large and outside the
domain (`sjhb_7v0` without its consensus term, pool-macro Hit@1 by kind of pool and number
of spectra: domain 3 - 5 spectra 0.959; other 1 - 2: 0.769, 3 - 5: 0.697, **6 - 20: 0.423**
(97 pools), **more than 20: 0.656** (131 pools, 5,606 queries); mixed 0.81 - 0.85;
`research/logs/swap-strata-hybp48-domw.log`, `branch-strata-hyb-p48.log`), and there the
inverse branch alone was right for a quarter to a third of the pools (0.258 and 0.351).

**What was changed** - at inference only: union spectra for groups of three or more
spectra of one pool, adduct and condition class; the annotation is offered the 100
strongest peaks and keeps 48 (was 50 / 24); inverse weight 1.0 for domain spectra (was
0.75) and `max(0.2, 0.5 / n)` for the others (was `max(0.05, 0.5 / n)`).

**Evidence, inverse branch alone** (the unchanged five networks; pool rule, power 0.7, full
validation fold; `training/analysis/recur_store.py` builds the input,
`training/inv/eval_score.py` scores it; `research/logs/eval-score-N5-recur-*.log`).
17,307 of the 19,429 validation spectra are in groups of three or more spectra of one pool
and adduct, 17,048 when the groups are also split by condition class:

| input of the inverse networks | Hit@1 | domain | other | Hit@5 | pool-macro |
|---|---|---|---|---|---|
| `sjhb_7v0`: own spectrum, 50 peaks offered / 24 kept | 0.6171 | 0.8530 | 0.3802 | 0.7230 | 0.7357 |
| own spectrum without the peaks seen in no other spectrum of the group | 0.6096 | 0.8445 | 0.3738 | 0.7189 | 0.7265 |
| union, mean intensity, 10 mDa | 0.6501 | 0.8539 | 0.4454 | 0.7614 | 0.7439 |
| union, maximum intensity | 0.6402 | 0.8487 | 0.4309 | 0.7549 | 0.7392 |
| union, squared mean square root ("sqrt") | 0.6572 | 0.8563 | 0.4573 | 0.7702 | 0.7493 |
| union, share of the spectra with the peak ("share") | 0.6541 | 0.8167 | 0.4908 | 0.7700 | 0.7073 |
| sqrt for domain groups, share (5 mDa) for the other groups | 0.6806 | 0.8545 | 0.5060 | 0.7907 | 0.7457 |
| own spectrum, 100 offered / 48 kept | 0.6206 | 0.8581 | 0.3822 | 0.7269 | 0.7425 |
| union-sqrt for all groups, 100 / 48 | 0.6623 | 0.8613 | 0.4625 | 0.7654 | 0.7569 |
| union-sqrt, 200 / 72 | 0.6564 | 0.8619 | 0.4500 | 0.7624 | 0.7587 |
| **released input: sqrt / share, 100 / 48** | **0.6890** | **0.8606** | **0.5167** | **0.7922** | **0.7552** |

Removing peaks that do not recur loses (a peak seen once is still evidence); the union
gains; which intensity is right depends on the group. An energy series wants an
intensity-like union. Repeated measurements without a recorded energy want the share of
spectra that show the peak - their intensities are not comparable from spectrum to
spectrum, and the recurrence of a peak is the signal; the same rule is bad for energy
series (0.8167). Twice the peak budget helps although the networks never saw more than 24
peaks per row in training; three times does not add. About thirty inputs were scored
(`EXPERIMENTS.md` E72 has all of them, also the negative ones: recurrence weights, other
tolerances, power means, two views mixed at the probability level).

**Training for the new input did not help.** A network trained with random unions of
rows of one molecule (I30: the I16 recipe with half of the rows merged with 1 - 7 others)
is no better than I16 on union spectra and worse outside the domain (hybrid 100 / 48
input, one network alone: I16 0.6707, other 0.4871, pool-macro 0.7454; I30 0.6361, 0.4177,
0.7448). Networks trained with up to 48 peaks per row are worse than I16 on the same input
(E73). The released networks are those of `sjhb_7v0`.

**Evidence inside the release rule** (the inverse distances of the saved full-fold branch
outputs are replaced, the consensus term is recomputed, paired bootstrap over pools against
`sjhb_7v0`; `training/analysis/inv_swap.py`, `research/logs/swap-N5-recur-hyb-s10-f5-p48-w*.log`;
the weight of a non-domain spectrum is `max(other, 0.5 / n)`):

| inverse weights domain / other | Hit@1 (difference) | pool-macro Hit@1 difference | pools gained / lost | pool-macro Hit@20 difference |
|---|---|---|---|---|
| 0.75 / 0.05 (the weights of `sjhb_7v0`) | 0.8079 (+0.0016 [-0.0021, +0.0061]) | +0.0021 [-0.0006, +0.0047] | 15 / 8 | -0.0012 [-0.0030, +0.0003] |
| 0.75 / 0.1 | 0.8093 (+0.0030 [-0.0084, +0.0129]) | +0.0030 [+0.0003, +0.0056] | 18 / 8 | -0.0021 [-0.0041, 0.0000] |
| 0.75 / 0.2 | 0.8164 (+0.0101 [-0.0034, +0.0250]) | +0.0044 [+0.0012, +0.0080] | 27 / 12 | -0.0035 [-0.0062, -0.0009] |
| 0.75 / 0.3 | 0.8080 (+0.0017) | +0.0032 [-0.0003, +0.0071] | 29 / 18 | |
| 0.75 / 0.5 | 0.7935 (-0.0128) | +0.0021 [-0.0027, +0.0068] | 36 / 29 | |
| 1.0 / 0.1 | 0.8102 (+0.0039 [-0.0081, +0.0137]) | +0.0041 [+0.0006, +0.0077] | 27 / 13 | -0.0018 [-0.0041, +0.0006] |
| 1.0 / 0.15 | 0.8113 (+0.0050) | +0.0035 [-0.0003, +0.0074] | 30 / 18 | -0.0035 |
| **1.0 / 0.2 (released)** | **0.8173 (+0.0111 [-0.0032, +0.0263])** | **0.8866, +0.0053 [+0.0012, +0.0097]** | **35 / 17** | **-0.0035 [-0.0062, -0.0009]** |
| 1.0 / 0.3 | 0.8082 (+0.0019) | +0.0038 [-0.0003, +0.0083] | 36 / 23 | |
| 1.25 / 0.2 | 0.8168 (+0.0106) | +0.0041 [0.0000, +0.0092] | 38 / 24 | |

(Hit@1 intervals of this table by the same pool bootstrap; the official scorer's
molecule-group interval of the released row is [-0.0049, +0.0273].) Every one of the eleven
weight pairs scored has a positive pool-macro difference (+0.0021 to +0.0053); with the old
weights the new input alone gives +0.0021. A larger weight outside the domain converts
more pools (36 gained at 0.5) and loses more (29), and from 0.15 on the label is pushed
out of the first twenty in more pools than it is pulled in.

**Where it gains and what it costs** (`training/analysis/rank_strata.py` on the two
packaged ranking files; `research/logs/rank-strata-5Ms-N5u48-L-ion-net2.log`). Pools
gained / lost at rank 1: domain pools of 3 - 5 spectra 13 / 6, other domain pools 4 / 3;
non-domain pools of 1 - 5 spectra 4 / 2, of 6 - 20 spectra 5 / 3, of more than 20 spectra
4 / 3; mixed pools 5 / 0. The five largest pools that changed: 80 spectra lost, 76, 64 and
61 gained, 27 lost. At rank 20: 5 pools gained, 17 lost, twelve of the lost ones
non-domain pools of three or more spectra (0 / 4, 0 / 3 and 2 / 5 in the three size
classes; -181 queries in the largest). At rank 5 it is even (13 / 16). The official strata
moved accordingly: domain 0.9409 -> 0.9452, other 0.6711 -> 0.6889; `[M+H]+` 0.868 ->
0.876, `[M+Na]+` 0.615 -> 0.635.

**A bounded form was tried and dropped.** Clipping the inverse distance of non-domain
spectra at the branch's K-th best candidate (so that the term only separates its first K
candidates from the rest) avoids the loss at rank 20 and looked best without the consensus
term (K = 10, weight 0.5: pool-macro Hit@1 +0.0086 [+0.0032, +0.0139]); with the consensus
term it is flat (+0.0015 [-0.0030, +0.0065], 36 / 31 pools; Hit@1 0.8022, -0.0041). The
decision was taken in the full rule.

**How to read it.** The inverse branch alone improves a lot outside the domain (0.380 ->
0.517) and the release improves little (pool-macro +0.005): in most pools where the union
makes the inverse branch right the other branches were right already, and the branch still
enters with a small weight outside the domain because it is far off where it is wrong. By
stratum the union lifts the branch alone in non-domain pools of more than 20 spectra
(pool-macro 0.351 -> 0.489) and in domain pools of 3 - 5 spectra (0.854 -> 0.877), and not
in non-domain pools of 3 - 20 spectra (0.535 -> 0.519 and 0.258 -> 0.258), the weakest
stratum of the release, which this change leaves as it was. The
per-pool gain at rank 1 has an interval above zero; the per-query gain of +0.011 is half
made of five large pools and its interval includes zero; the loss at rank 20 has an
interval below zero. Hit@1 is the primary metric of the task, so the release takes the
trade. The weights were selected on this fold among eleven pairs.

### The change of `sjhb_7v0` against `kyd8miv4` (E70; kept in this release): inverse networks trained with spurious-peak augmentation, five in place of two

The numbers of this section are those of `sjhb_7v0` (the networks read single spectra with
at most 24 peaks; inverse weights 0.75 / 0.05 / 0.5). Forward members, library, intact-ion table, the consensus settings and all fusion constants
were those of `kyd8miv4`; the two inverse networks were replaced by five.

**Why.** 92 % of every training batch of an inverse network is simulated, and a simulated
row is cleaner than a measured one. Measured on the **train fold** (10 conditions, 9,100
train-fold spectra against the simulation of the same molecule and condition by the
train-fold-trained forward members; `training/analysis/real_vs_sim.py`, `rank_keep.py`,
`research/source/analysis/sim_missing.py`, `research/logs/real-vs-sim-cal2.log`,
`rank-keep.log`, `sim-missing.log`): the simulation
contains only 41 - 68 % of the annotated peaks of the measured spectrum; a measured row
holds 4.0 - 11.7 annotated peaks that its simulation lacks, with a median intensity of 0.10
to 0.24 of the base peak. Because the annotation gives a sub-formula to every peak whose
mass fits one, chimeric and noise peaks reach the network as fragments - in measured rows
only. The reverse gap (simulated peaks missing from the measurement: 56 - 72 %, mostly
weak ones; a simulated peak of rank 1 is found in 76 - 91 % of the measured rows, of rank
10 in 7 - 37 %) is already covered by the peak-dropping augmentation of all earlier runs.

**What was changed** (Model, "Inverse members"): spurious peaks are added to half of the
simulated rows during training. Nothing changed at inference in `sjhb_7v0`.

**Evidence, inverse branch alone** (pool rule, power 0.7, full validation fold;
`research/logs/eval-score-*.log`; all runs: recipe of the previous release, 50,000 steps,
seed 1, plus the named factor):

| network(s) | changed factor | Hit@1 | domain | other | pool-macro |
|---|---|---|---|---|---|
| I9b (in `kyd8miv4`) | - | 0.5887 | 0.8242 | 0.3521 | 0.7011 |
| I13 (in `kyd8miv4`; seed 2) | - | 0.5788 | 0.8129 | 0.3437 | 0.6849 |
| I9b + I13 (`kyd8miv4`) | - | 0.5931 | 0.8314 | 0.3538 | 0.7050 |
| **I16** | spurious peaks on 50 % of the simulated rows | 0.6140 | 0.8454 | 0.3817 | 0.7289 |
| I17 | on 100 % of the simulated rows | 0.5718 | 0.8270 | 0.3156 | 0.7082 |
| **I18** | I16 + on 25 % of the train-fold rows | 0.6422 | 0.8506 | 0.4330 | 0.7295 |
| **I19** | I16 + intensity jitter 0.8 | 0.6046 | 0.8441 | 0.3641 | 0.7224 |
| **I20** | I16 + 67 % near-step spurious peaks | 0.6066 | 0.8481 | 0.3642 | 0.7215 |
| **I21** | I16 + on 50 % of the train-fold rows | 0.6100 | 0.8411 | 0.3780 | 0.7212 |
| I22 | I16 + peak-drop bound of simulated rows 0.6 (0.3) | 0.6060 | 0.8357 | 0.3753 | 0.7197 |
| I25 | I16 + rank-dependent thinning of simulated rows (train-fold keep shares) | 0.6052 | 0.8092 | 0.4004 | 0.7044 |
| **I16 + I18 + I19 + I20 + I21 (released)** | | **0.6171** | **0.8530** | **0.3802** | **0.7357** |

The step from no spurious peaks to a rate of 0.5 is the effect: pool-macro 0.685 and 0.701
for the two seeds of the old recipe, 0.721 - 0.730 for the five runs at rate 0.5 without
extra thinning; a rate of 1.0 loses most of it. The further settings of I18 - I21 are equal within
the run-to-run spread (0.721 - 0.730; the 0.642 of I18 is one very large pool), so the five
networks act as an ensemble of one recipe with slightly different augmentation, not as
five tuned recipes. Stronger thinning of the simulated rows (I22, I25) *improved* what the
trainer measures on validation spectra (cosine to the true fingerprint 0.767 and 0.781
against 0.754) and *worsened* retrieval, most in the stock domain (I25: 0.809) - the
networks are selected on full-fold retrieval, not on the trainer's metrics. By stratum the
gain of the released set over the old pair lies below 500 m/z (`[M+H]+` Orbitrap with
energy 0.851 -> 0.875, `[M+Na]+` 0.337 -> 0.426, `[M+H]+` without energy 0.488 -> 0.556);
above 850 m/z little changed (0.520 -> 0.526, 0.207 -> 0.223, 0.307 -> 0.308;
`research/logs/inv-strata-N5.log`).

**Evidence inside the release rule** (the inverse distances of the saved full-fold branch
outputs are replaced, the consensus term is recomputed, paired bootstrap over pools against
`kyd8miv4`; `training/analysis/inv_swap.py`, `research/logs/swap-*.log`; inverse weights
`w` = 0.75 / 0.05 / 0.5 as released unless noted):

| inverse branch | official Hit@1 (difference) | pool-macro difference | pools gained / lost |
|---|---|---|---|
| I16 | 0.8077 (+0.0055 [-0.0020, +0.0145]) | +0.0050 [+0.0009, +0.0095] | 39 / 22 |
| I18 | 0.8034 (+0.0012 [-0.0042, +0.0067]) | +0.0053 [+0.0012, +0.0095] | 36 / 18 |
| I16 + I18 | 0.8045 (+0.0024 [-0.0030, +0.0077]) | +0.0068 [+0.0030, +0.0112] | 37 / 14 |
| I16 + I18 + I20 | 0.8050 (+0.0028 [-0.0031, +0.0086]) | +0.0059 [+0.0021, +0.0103] | 35 / 15 |
| **I16 + I18 + I19 + I20 + I21 (released)** | **0.8063 (+0.0041 [+0.0000, +0.0088])** | **0.8813, +0.0074 [+0.0038, +0.0115]** | **33 / 8** |
| the same, domain weight 1.0 instead of 0.75 | 0.8062 (+0.0041 [-0.0007, +0.0093]) | +0.0068 [+0.0027, +0.0109] | 38 / 15 |

Further measures of the released set against `kyd8miv4`: Hit@1 with pool weight
min(n, 30) +0.0048; Hit@5 / Hit@20 0.8759 / 0.9169 (+0.0040 / +0.0005); domain 0.9409
(+0.0045), other 0.6711 (+0.0037); Orbitrap spectra without energy 0.6425 (+0.0022);
precursor above 850 m/z 0.5438 (-0.0008), below 0.8660 (+0.0052). **Without the consensus
term** the same swap gives official 0.7685 against 0.7713 (-0.0028 [-0.0097, +0.0033]) and
pool-macro 0.8650 against 0.8591 (+0.0059 [+0.0018, +0.0100]; 38 pools gained, 18 lost):
more pools are right, and a few large pools decide the sign of the per-query number. With
these networks the consensus term adds +0.0378 [+0.0168, +0.0632] official and +0.0162
[+0.0097, +0.0224] pool-macro (91 pools gained, 36 lost; `kyd8miv4`: +0.0308 and +0.0148).

**How to read it.** Every noise-trained network and every ensemble of them gains about
+0.005 pool-macro with an interval above zero; that part is robust. The official
difference of single networks ranges from +0.0006 to +0.0068 with intervals that include
zero, and the released set was chosen among thirteen ensembles on this fold, with the
lower end of its official interval at zero. We expect the per-pool gain to carry over and
the per-query gain to be small. The inverse weights were not re-tuned: of the other weight
triples scored for I16, I18 and the released set (domain weight 1.0 or 1.25, other weights
up to 0.1 / 1.0) none improved the pool-macro difference by more than 0.0003. Adding an
old network to a new one gave no more than adding a second new one (alone, pool-macro:
I9b + I16 0.7283, I14 + I16 0.7336, I16 + I18 0.7339).

### The change of `kyd8miv4` against `qo3ligq0` (E65; kept in this release): the cross-pool consensus term

The numbers of this section are those of `kyd8miv4` (two inverse networks); the term and
its settings are unchanged in this release.
In `kyd8miv4` every weight, table and constant of `qo3ligq0` was unchanged; one step was added between the
fusion and the pool mean. Why a new source of evidence: `qo3ligq0` misses 477 of the 3,386
validation pools, mostly among isomers of the right formula, and a diagnostic re-ranker
fitted on the four existing branch outputs (cross-validated over pools, analysis only,
never packaged) reached pool-macro +0.0044 [-0.0009, +0.0097] - the branches hold no unused
evidence. The input set does: the spectrally most similar *other* pool of a validation
spectrum has a target with a mean Tanimoto similarity of 0.339 to the query's target
(a random pool: 0.100; 0.817 where the spectral similarity is at least 0.8). The identities
of those pools are unknown at inference, but the package's first candidates for them are
right or structurally close most of the time, which is enough for a vote.

Evidence on the full validation fold (analysis code `training/analysis/netprop.py`, which
the packaged `consensus.py` reproduces to 4e-16, see the end of this section; paired
bootstrap over pools against `qo3ligq0`; `research/logs/netprop-released.log`):

| measure | `qo3ligq0` | `kyd8miv4` |
|---|---|---|
| official Hit@1 | 0.7713 | **0.8022, +0.0308 [+0.0095, +0.0561]** (official scorer) |
| pool-macro Hit@1 (every pool counts once) | 0.8591 | **0.8739, +0.0148 [+0.0089, +0.0213]** |
| pools gained / lost | - | 83 / 33 |
| query-weighted Hit@1 without the 20 largest pools | - | +0.0245 |
| Hit@1 with pool weight min(n, 30) | - | +0.0244 [+0.0102, +0.0396] |
| fused Hit@1 per spectrum (no pool mean) | 0.6184 | 0.6807 |
| Hit@5 / Hit@20 (official) | 0.8797 / 0.9377 | 0.8719 / 0.9164 |
| pool-macro Hit@5 / Hit@20 | 0.9306 / 0.9666 | 0.9383 / 0.9687 |
| domain / other Hit@1 | 0.9314 / 0.6106 | 0.9364 / 0.6674 |
| the term alone, after the pool mean (official weighting / pool-macro) | - | 0.4493 / 0.3804 |

**Controls that must not gain** (same settings; `research/logs/netprop-released-shuffle.log`,
`-shuffle2.log`, `-randcand.log`):
- *neighbours of a randomly chosen other spectrum* (two seeds): official -0.0005
  [-0.0074, +0.0055] and -0.0007 [-0.0122, +0.0104], pool-macro -0.0018 [-0.0053, +0.0015]
  and -0.0006 [-0.0038, +0.0027], pools 14 gained / 20 lost and 14 / 16. The gain needs the
  spectral match; a vote of arbitrary pools of the fold does nothing.
- *a random candidate of each neighbouring pool in place of its current answers*: official
  -0.0096 [-0.0340, +0.0095], pool-macro -0.0035 [-0.0086, +0.0015], pools 36 / 48. The
  gain needs the model's answers; it does not come from similar spectra having similar
  candidate lists.

**It depends on the input set.** The term can only use related pools that are in the same
input. The same package on random shares of the validation pools (each share is a complete
input of its own; base = `qo3ligq0` on the same share; `research/logs/netprop-released-sub-*.log`;
the `val-sub` and `val-tiny` rows are end-to-end replays of the package):

| share of the pools (seed) | pools | base Hit@1 / pool-macro | Hit@1 change | pool-macro change | pools gained / lost |
|---|---|---|---|---|---|
| 100 % | 3,386 | 0.7713 / 0.8591 | +0.0308 [+0.0100, +0.0559] | +0.0148 [+0.0089, +0.0213] | 83 / 33 |
| 50 % (1) | 1,693 | 0.7629 / 0.8529 | +0.0333 [+0.0085, +0.0604] | +0.0106 [+0.0030, +0.0189] | 33 / 15 |
| 25 % (1) | 846 | 0.7410 / 0.8416 | +0.0362 [+0.0004, +0.0816] | +0.0071 [-0.0035, +0.0178] | 13 / 7 |
| 25 % (2) | 846 | 0.7629 / 0.8404 | +0.0132 [-0.0112, +0.0371] | +0.0130 [+0.0012, +0.0236] | 18 / 7 |
| 12 % (`val-sub`) | 413 | 0.7718 / 0.8862 | **-0.0126 [-0.0379, +0.0028]** (official scorer) | 0.0000 | 4 / 4 |
| 10 % (1) | 339 | 0.7684 / 0.8319 | +0.0000 [-0.0247, +0.0222] | +0.0029 [-0.0059, +0.0118] | 2 / 1 |
| 10 % (2) | 339 | 0.7644 / 0.8437 | +0.0048 [-0.0071, +0.0218] | +0.0059 [-0.0059, +0.0177] | 3 / 1 |
| 3 % (1) | 102 | 0.7995 / 0.8725 | +0.0360 [+0.0000, +0.1160] | +0.0098 [+0.0000, +0.0294] | 1 / 0 |
| 3 % (2) | 102 | 0.8165 / 0.8431 | 0 | 0 | 0 / 0 |
| 1 % (`val-tiny`) | 40 | 0.8833 / 0.8750 | 0 | 0 | 0 / 0 |

The number of pools the term corrects falls with the size of the input, faster than the
input itself (83 - 33 = 50 net pools at 100 %, 18 at 50 %, 6 and 11 at 25 %, 0 to 2 at
10 - 12 %). On no share is the pool-macro measure lower; the per-query value follows the
size of the pools that flip, and on `val-sub` it is **lower** than without the term because
one pool of 22 spectra moves from rank 1 to rank 14 (4 pools gained, 4 lost). A verifier
that scores the test fold in several shards will therefore see a smaller gain than one
that scores it in one call, and on a small input the term is noise of either sign.

**Where the gain is** (full fold; pools gained / lost). By number of spectra in the pool:
1: 14 / 7 (431 pools); 2 - 4: 37 / 13 (2,303); 5 - 19: 18 / 8 (452); 20 - 49: 10 / 4
(161); 50 - 99: 3 / 1 (35); 100 and more: 1 / 0 (4) - every class gains about twice what
it loses, and two thirds of the per-query gain come from the 200 pools with at least 20
spectra. By condition: pools of `[M+H]+` spectra with an energy 13 / 6 (2,153 pools), mixed
12 / 6 (254), pools without such spectra 58 / 21 (979) - the gain sits where the models are
weak. Of the gained pools 31 had the label at rank 2, 25 at ranks 3 - 5, 13 at ranks
6 - 10, 14 further down. 354 pools have a target whose 2D structure (first InChIKey block)
is also the target of another pool - stereoisomers and the like, which the benchmark
counts as different molecules: 32 gained / 7 lost there, 51 / 26 in the other 3,032 pools.

**What gets worse.** 33 pools that were right are now wrong (17 of them with the label at
rank 2, 27 inside the top five). Per query, Hit@5 and Hit@20 fall: the largest pool of the
fold (542 spectra, label at rank 5 before) drops to rank 28, which alone costs 2.8 points
of Hit@5 and Hit@20; without that pool Hit@1 / Hit@5 / Hit@20 go from 0.7935 / 0.8762 /
0.9359 to 0.8252 / 0.8969 / 0.9427, and per pool 50 pools enter the top five while 24 leave
it (top twenty: 23 / 16). The term mostly reorders pools whose first candidates were nearly
tied: the margin between the first and the second candidate is 0.005 (median) in the
pools it changes and 0.34 in the pools that stay right. Neither that margin nor the
similarity of the neighbours separates the gained from the lost pools (gains outnumber
losses about two to one or better in every class of neighbour similarity and under every
margin gate tried, `research/logs/netprop-margin.log`), so no confidence gate is used.

**Selection and plateau.** About eighty settings were scored on this fold. Pool-macro
change / pools gained and lost / official Hit@1 around the released point (10 answers,
temperature 0.02, `k` 10, power 3, absorbing constant 0.5, weight 1): answers 1 -> +0.0100,
72 / 38, 0.7747; 3 -> +0.0127, 75 / 32, 0.7854; 5 -> +0.0145, 83 / 34, 0.7878; **10 ->
+0.0148, 83 / 33, 0.8022**; 20 -> +0.0145, 82 / 33, 0.7976; 40 -> +0.0139, 81 / 34, 0.7951;
temperature 0.05 -> +0.0136; and with 5 answers: `k` 5 / 20 -> +0.0130 / +0.0142; power
2 / 6 -> +0.0139 / +0.0121; absorbing constant 0.3 / 0.7 -> +0.0139 / +0.0121; weight
0.5 / 1.5 -> +0.0109 / +0.0136. The pool-macro measure is a plateau (+0.012 to +0.015)
for 5 to 40 answers; **the official value moves between 0.788 and 0.802 on that plateau**
because a handful of very large pools flip, so the 0.8022 of `kyd8miv4` is its upper end and
+0.031 is an optimistic reading - the plateau supports +0.017 to +0.031. Variants
that were not better and are not in the package: no prior (+0.0127, 87 / 44), a second and
a third round with the answers of the previous round (+0.0118, +0.0109), weighting each
neighbour by the confidence of its answers (+0.0127 to +0.0145), a cap of 0.8 on the
similarity (no gain in an early one-answer form), and plain normalization without the
absorbing constant (+0.0139 with 90 / 43 on the full fold - equal within noise - but it
flips more pools on small inputs: 6 / 5 against 2 / 1 on a 10 % share).

**What is and is not shown.** Every pool-level interval and the official scorer's
molecule-group interval exclude zero on the full fold, the two controls behave as they
should, and the gain is present in every pool-size class. Not shown: that an input has to
be as large and as inter-related as the validation fold for the gain to appear is a
property of the method, and how many related molecules the test fold holds, and whether
the verifier scores it as one input, cannot be known here. The term adds no new knowledge
about fragmentation - it makes the package's answers for related spectra agree with each
other, and where the models are wrong about a whole family in the same way it will
reinforce the error.

### The two changes of `qo3ligq0` against `2neva96r` (E63, E64; the intact-ion term is kept in this release, the two networks were replaced): a second inverse network and the measured intact-ion term

This section describes release `qo3ligq0`. Its forward members, library, inverse score and the inverse / library fusion constants were
those of `2neva96r`. Evidence on the full validation fold, every variant inside the release
rule, paired bootstrap over pools against `2neva96r` (`research/logs/fused-I13-vs-I9b.log`,
`research/logs/ion-term-package-I9b.log`, `research/logs/ion-term-package-I9b+I13.log`; the
last two use the packaged `ionterm.py` itself):

| measure | `2neva96r` | + second inverse network | + intact-ion term (one network) | `qo3ligq0` (both) |
|---|---|---|---|---|
| official Hit@1 | 0.7591 | 0.7638, +0.0047 [-0.0025, +0.0121] | 0.7659, +0.0068 [+0.0021, +0.0143] | **0.7713, +0.0122 [+0.0057, +0.0206]** |
| pool-macro Hit@1 (every pool counts once) | 0.8535 | 0.8544, +0.0009 [-0.0024, +0.0038] | 0.8571, +0.0035 [+0.0012, +0.0062] | **0.8591, +0.0056 [+0.0018, +0.0095]** |
| pools gained / lost | - | 15 / 12 | 16 / 4 | 31 / 12 |
| query-weighted Hit@1 without the 20 largest pools | - | +0.0053 [-0.0031, +0.0135] | +0.0077 [+0.0023, +0.0156] | +0.0138 [+0.0062, +0.0229] |
| Hit@1 with pool weight min(n, 30) | - | +0.0060 [-0.0015, +0.0138] | +0.0071 [+0.0023, +0.0137] | +0.0134 [+0.0062, +0.0219] |
| fused Hit@1 per spectrum (no pool mean) | 0.6158 | 0.6172, +0.0013 [-0.0005, +0.0033] | 0.6168, +0.0009 [-0.0002, +0.0021] | 0.6184, +0.0025 [+0.0005, +0.0049] |
| Hit@5 / Hit@20 (official) | 0.8761 / 0.9364 | 0.8788 / 0.9377 | 0.8766 / 0.9361 | 0.8797 / 0.9377 |
| domain / other Hit@1 | 0.9227 / 0.5947 | 0.9274 / 0.5995 | 0.9268 / 0.6044 | 0.9314 / 0.6106 |

**Second inverse network (E63).** Three further networks were trained from the recipe of
the released one, each with one factor changed: six instead of three train-like
self-simulated conditions per structure (I11), a larger self-simulated share (I12), and
seed 2 with nothing else changed (I13). None beats the released network; the seed twin
differs from it by -0.010 alone and by +0.002 official / -0.003 pool-macro in the fused
ranking with 30 pools gained and 41 lost. So a single retrained network moves the fused
Hit@1 by about +/- 0.003, and the differences between the recent recipes are inside that
spread. Averaging two networks is the only step with a consistent sign (pairs: +0.0035 and
+0.0047 official, 15 - 18 pools gained against 12 lost; a third member adds nothing). Alone
this step is **not** significant on any measure; it enters because it adds to the second
change (0.0047 + 0.0068 separately, 0.0122 together) and costs about a minute per 20,000
queries. The pair of the two seeds was preferred over the pair with I11 (equal within
noise) because it changes nothing but the seed.

**Measured intact-ion term (E64).** Candidates of a pool have a median of 55 distinct
formulae; when the unfragmented ion is still in the spectrum, its measured mass says which
of them are possible - evidence neither network branch is built to read at the ppm level
(the forward comparison drops the precursor region, the inverse annotation uses a 20 ppm
tolerance, the library bins are 0.01 Da). The shape of the term is fitted on the train
fold; validation chose two weights. Evidence beyond the table:
- **Form does not matter, weight plateau.** Hand-set kernels, kernels with the train-fold
  widths (x 1 to x 3), normalized likelihoods and the released mixture give the same
  result at the same weights: with one inverse network official +0.001 to +0.007 and
  pool-macro +0.002 to +0.004, with two networks official 0.765 - 0.771 and pool-macro
  0.857 - 0.859. Released mixture, two networks, `v` domain / other: 0.02 / 0.01 -> 0.7706,
  pool-macro 0.8585; **0.05 / 0.01 -> 0.7713, 0.8591**; 0.05 / 0.02 -> 0.7714, 0.8594;
  0.1 / 0.01 -> 0.7709, 0.8579; 0.05 / 0.05 -> 0.7679, 0.8582; 0.05 / 0 -> 0.7678, 0.8579.
  At a domain weight of 0.5 with the kernel form the term overrides the models (11 pools
  lost, pool-macro -0.005 to -0.011). The released pair is an interior point, with the
  smaller non-domain weight chosen away from the downturn at 0.05.
- **Where the gain is** (`qo3ligq0` against `2neva96r`, points of the official metric):
  `[M+H]+` with energy below 400 m/z +0.22, 700 - 850 m/z +0.13 (0.643 -> 0.732); without
  energy, `[M+H]+` 400 - 500 m/z +0.18, 500 - 600 +0.10, `[M+Na]+` 400 - 500 +0.15,
  500 - 600 +0.09; positive in 20 of 24 stratum x mass cells, largest loss -0.01.
- **Ceiling.** If every candidate with a formula other than the label's were removed (an
  oracle, analysis only), `2neva96r` would reach 0.7854: formula errors are 2.6 of its 24.1
  lost points, and the term recovers about a quarter of them. The remaining errors are
  isomers of the correct formula, which this term cannot touch.

**What is and is not shown.** For the two changes together every pool-level interval
excludes zero, and so does the official scorer's molecule-group interval; it was the
first release since `z3hoccsj` for which that held. For the term alone the intervals
exclude zero with only 4 pools lost; for the second network alone nothing is significant.
The weights were picked among twelve pairs and the member set among four ensembles, on this fold,
so part of the difference is selection; the neighbouring settings lie within 0.001 - 0.004
of the released one. Whether test spectra contain the intact ion as often as validation
spectra do cannot be measured here; where it is absent the term is constant and changes
nothing.

### The change of `2neva96r` against `hun9z36i` (E60, E62; the training data are kept in this release, the network was replaced): an inverse network trained with spectra simulated by the package's own forward models

This section describes release `2neva96r`, whose inverse branch was the single network
I9b. Forward members, library, inverse score and fusion constants were those of `hun9z36i`. Its
three inverse networks (trained on the train fold and the supplied ICEBERG corpus) are
replaced by one network of the same architecture and schedule; half of its simulated
training rows are spectra that our forward members simulated for the corpus structures
(see Model). Why it should help: E59 showed the inverse branch limited by its simulated
rows; the supplied rows come from a different simulator and cover only `[M+H]+` with an
energy, while our forward members were fitted to the train fold under all conditions, so
their output looks like the real rows the inverse network meets at inference and can be
produced under the conditions the corpus lacks. Controlled steps (E60; same recipe, seed
and schedule; member alone, Hit@1 per spectrum / after the pool mean, trainer metric):
corpus rows only 0.432 / 0.488; plus the corpus structures self-simulated under two of
their corpus conditions 0.489 / 0.537; plus three train-like conditions per structure
(network I9b) 0.511 / 0.551. A quarter of the corpus rows plus self-simulated
rows for the other three quarters of the structures (0.477 / 0.521) beats the full
corpus. Evidence on the full validation fold with the release rule
(`research/logs/eval-score-I9b.log`, `research/logs/fused-I9b-vs-hun9z36i.log`,
`research/logs/inv-strata-I9b.log`, `research/logs/fused-I9b-bins-vs-hun9z36i.log`; paired
bootstrap over pools):

| measure | `hun9z36i` | `2neva96r` |
|---|---|---|
| inverse branch alone, Hit@1 after pooling (official weighting / pool-macro) | 0.5272 / 0.6007 | 0.5887 / 0.7011 |
| official Hit@1 of the fused ranking | 0.7525 | **0.7591, +0.0066 [-0.0013, +0.0143]** |
| pool-macro Hit@1 (every pool counts once) | 0.8414 | 0.8535, +0.0121 [+0.0068, +0.0177] |
| pools gained / lost | - | 68 / 27 |
| query-weighted Hit@1 without the 20 largest pools | - | +0.0074 [-0.0016, +0.0169] |
| Hit@1 with pool weight min(n, 30) | - | +0.0076 [-0.0016, +0.0172] |
| fused Hit@1 per spectrum (no pool mean) | 0.6053 | 0.6158, +0.0105 [+0.0065, +0.0147] |
| Hit@5 / Hit@20 (official) | 0.8728 / 0.9292 | 0.8761 / 0.9364 |
| domain / other Hit@1 | 0.9136 / 0.5907 | 0.9227 / 0.5947 |

**What is and is not shown.** The branch alone improves by 0.06 on the official measure
and 0.10 pool-macro, one network against an ensemble of three. About a tenth of that
arrives in the fused ranking, because the forward branch already ranks most of the pools
the inverse branch gains. The pool-macro and the per-spectrum interval exclude zero; the
official interval and the two query-weighted measures that single pools cannot decide
include it narrowly. Every Hit@k is higher. Where the gain is (inverse branch alone,
`hun9z36i` -> `2neva96r`): precursor m/z below 300: 0.613 -> 0.763, 300-450: 0.690 ->
0.792, 450-700: 0.553 -> 0.652, **700-850: 0.350 -> 0.305, above 850: 0.276 -> 0.257** -
all of it lies below 700 m/z; for the 31 % of validation queries above 700 m/z the new
network is slightly worse alone (only 4 % of the corpus rows are that heavy), and the
fused ranking barely moves there (0.510 -> 0.509; below 700 m/z 0.860 -> 0.870). By condition (alone): `[M+H]+` with energy 0.729 ->
0.824, `[M+H]+` without 0.382 -> 0.418, `[M+Na]+` with 0.349 -> 0.519 (241 queries),
`[M+Na]+` without 0.260 -> 0.271. Selection on this fold: four training recipes were
compared (two smaller self-simulation stores, this one, and one with generated
structures, which was worse, E61); the fusion constants were re-scanned with the new
network and stay where they were. A caveat on independence: the self-simulated rows carry
the forward models' view of fragmentation (out of sample a simulated spectrum shares
22-32 % of the real peaks of its structure, E60), so the two branches may err together
more often than before; the fused gain is positive in both condition classes, but this
was not measured directly.

### The change of `hun9z36i` against `z3hoccsj` (E59 c; score kept in this release): how the inverse prediction is compared with a candidate

This section describes release `hun9z36i`, which still had three inverse networks; the
score it introduced is kept. Its networks and library were those of `z3hoccsj`. Only the comparison between the
predicted fingerprint and a candidate fingerprint changed: one cosine distance of the three
networks' mean bit probability raised to the power 0.7, instead of the mean of three plain
cosine distances. Why it should help: the networks are trained with a bit-wise
cross-entropy and spread probability mass over many bits at low values when a spectrum is
uninformative; the plain cosine is dominated by the few confident bits and nearly ignores
that low-probability evidence, a concave transform restores it. Evidence on the full
validation fold (`research/logs/fused-score.log`, `research/logs/fused-score-gamma.log`,
`research/logs/score-scan.log`, `research/logs/score-scan-idf.log`; paired bootstrap over
pools):

| measure | `z3hoccsj` | `hun9z36i` |
|---|---|---|
| inverse branch alone, Hit@1 after pooling (official weighting / pool-macro) | 0.5139 / 0.5898 | 0.5272 / 0.6007 |
| official Hit@1 of the fused ranking | 0.7481 | **0.7525, +0.0044 [-0.0020, +0.0114]** |
| pool-macro Hit@1 (every pool counts once) | 0.8379 | 0.8414, +0.0035 [+0.0003, +0.0071] |
| pools gained / lost | - | 23 / 11 |
| query-weighted Hit@1 without the 20 largest pools | - | +0.0049 [-0.0018, +0.0127] |
| Hit@1 with pool weight min(n, 30) | - | +0.0046 [-0.0020, +0.0121] |
| fused Hit@1 per spectrum (no pool mean) | 0.6012 | 0.6053, +0.0041 [+0.0025, +0.0058] |
| Hit@5 / Hit@20 (official) | 0.8744 / 0.9313 | 0.8728 / 0.9292 |
| domain / other Hit@1 | 0.9089 / 0.5867 | 0.9136 / 0.5907 |

The power is on a plateau: fused official difference +0.0019 / +0.0019 / +0.0015 / +0.0039 /
**+0.0044** / +0.0040 / +0.0038 for powers 0.9 / 0.85 / 0.8 / 0.75 / **0.7** / 0.65 / 0.6
(pool-macro +0.0015 ... +0.0035, pools gained > lost for every one), -0.0013 at 0.5; the
mean probability without a power gives +0.0008. The fusion constants were re-scanned with
the new score and stay where they were. **What is and is not shown:** the gain is small.
The pool-macro and the per-spectrum interval exclude zero, the official one does not, and
Hit@5 / Hit@20 are 0.002 lower. The variant was picked among about forty scoring functions
(powers, logarithms, bit-frequency weights, centred cosines, Tanimoto, likelihoods) of
which the concave ones cluster at +0.001 to +0.005 official, so part of +0.0044 is
selection. It was released because every Hit@1 measure agrees in sign, the branch alone
improved clearly, and the change costs nothing at inference.

### The two changes of `z3hoccsj` against `q4j2rs0g` (E47, E48; unchanged in this release)

The official Hit@1 is query-weighted and all spectra of a pool receive one ranking, so a
few very large pools can decide it (one validation pool is 2.8 % of the fold). Every change
is therefore also read on measures that single pools cannot decide. Paired bootstrap over
pools against `q4j2rs0g` (`research/logs/knn-evaluate-inclusive.log`,
`research/logs/knn-evaluate-inclusive-5Ms.log`, `research/logs/big-pools-S2-compositions.log`):

| measure | `q4j2rs0g` | + fifth member (S2 30k) | + library branch (four members) | `z3hoccsj` (both) |
|---|---|---|---|---|
| official Hit@1 | 0.7327 | 0.7371, +0.0044 [+0.0003, +0.0089] | 0.7465, +0.0137 [+0.0027, +0.0256] | **0.7481, +0.0154 [+0.0032, +0.0282]** |
| pool-macro Hit@1 (every pool counts once) | 0.8317 | 0.8349, +0.0032 [+0.0000, +0.0065] | 0.8361, +0.0044 [+0.0018, +0.0071] | **0.8379, +0.0062 [+0.0021, +0.0103]** |
| pools gained / lost | - | 23 / 12 | 19 / 4 | 37 / 16 |
| query-weighted Hit@1 without the 20 largest pools | 0.7681 | +0.0050 [+0.0002, +0.0102] | +0.0115 [+0.0010, +0.0225] | +0.0133 [+0.0014, +0.0250] |
| Hit@1 with pool weight min(n, 30) | - | +0.0051 [+0.0002, +0.0104] | +0.0115 [+0.0020, +0.0206] | +0.0133 [+0.0024, +0.0243] |
| fused Hit@1 per spectrum (no pool mean) | 0.5908 | 0.5939, +0.0031 [+0.0007, +0.0053] | 0.5990, +0.0082 [+0.0035, +0.0132] | 0.6012, +0.0104 [+0.0056, +0.0156] |
| Hit@5 / Hit@20 (official) | 0.8565 / 0.9156 | 0.8575 / 0.9158 | 0.8711 / 0.9260 | 0.8744 / 0.9313 |
| domain / other Hit@1 | 0.9072 / 0.5575 | 0.9072 / 0.5664 | - | 0.9089 / 0.5867 |

**Fifth forward member (E47).** The simulator's weakness on unseen molecules is its
intensity model; the auxiliary loss on the synthetic corpus shows that model seventeen
times more structures. The fork member is the best single simulator so far (per spectrum
0.4910 against 0.4862 for its twin without the term, +0.0048 [-0.0044, +0.0142]; the gain
sits in `[M+H]+` with energy, where the corpus has data), and adding it is a small step
whose pool-level intervals all sit at or above zero. It costs 25 % more simulation time.

**Library-neighbour branch (E48).** Alone it is a weak ranker (Hit@1 0.168 per spectrum,
0.254 after the pool mean), but it is independent of both models
and helps exactly where they are weakest: spectra without a recorded collision energy and
`[M+Na]+` spectra (other-conditions Hit@1 0.558 -> 0.587). For `[M+H]+` spectra with an
energy the forward model is strong and any library weight was neutral or negative, so its
weight there is 0. Evidence that the gain is spectrum-specific and not a "resembles the
train fold" prior (which the split construction could reward, and which this project
excludes on principle, E21):
- with the neighbours of a *randomly chosen other query* the branch alone scores 0.010 per
  spectrum (0.020 after the pool mean), and fused at `u` = 0.25 / 0.5 it changes the
  per-spectrum Hit@1 by -0.0013 / -0.0051, pool-macro by +0.0006 [-0.0006, +0.0018] /
  +0.0000 [-0.0021, +0.0021] with 3 / 7 pools gained and 1 / 7 lost, and the official Hit@1
  by +0.0017 [-0.0001, +0.0044] / +0.0027 [-0.0071, +0.0130]
  (`research/logs/knn-evaluate-shuffled-debias.log`); the real neighbours give +0.0081 per
  spectrum and 12 pools gained / 4 lost at 0.25;
- the prior term removes the spectrum-free "resembles the library" component of the vote.
  It also makes the branch better (alone, k = 10, power 3: 0.153 -> 0.171 per spectrum,
  0.204 -> 0.253 after the pool mean) and the control tighter (without it: official +0.0037
  [-0.0031, +0.0115] at 0.25 and -0.0116 [-0.0338, +0.0041] at 0.5).

Weight plateau (four released members + library, `u` for other conditions): 0.25 -> 0.7416,
0.35 -> 0.7442, **0.4 -> 0.7465**, 0.45 -> 0.7466, 0.5 -> 0.7483, 0.6 -> 0.7435, 0.65 ->
0.7345, 0.8 -> 0.7302; pool-macro +0.0024 / +0.0038 / +0.0044 / +0.0038 / +0.0044 / +0.0032
for 0.25 ... 0.6. With five members the official value falls from 0.7486 at 0.45 to 0.7445
at 0.5 because two more pools (about 80 spectra net) become misses, while pool-macro stays
flat (0.8385 / 0.8382). 0.4 was chosen as an interior point of the plateau, not as its
maximum.

**What is and is not shown.** Pool-macro, the trimmed and the capped measure and the
per-spectrum score all move in the same direction with intervals above zero, for each
change and for both together; the official difference (+0.0154) rests partly on large
pools and its interval nearly reaches zero. The library settings were chosen among more
than a hundred on this fold; the neighbouring settings (k 10-32, power 3-10, weight
0.25-0.5) give +0.007 to +0.016 on the official measure and +0.002 to +0.005 pool-macro,
so we expect a real but smaller gain on unseen data. Test molecules may have fewer close analogues in the
train fold than validation molecules do, or more; this was not and cannot be measured
here.

How the numbers of this release were produced: the packaged `infer.py` of this exact build
ran the union spectra and the complete inverse branch (all five networks), the library branch
(neighbour search over the packaged library included), the intact-ion term, the matched
scoring of all five members, the fusion and the consensus term on the full fold as one
input, taking the forward simulations of the five members from their saved full-fold
prediction files (`--load-predictions`; 449 s;
`research/logs/fullfold-5Ms-N5u48-L-ion-net2-saved-simulations.log`), and the official scorer
produced the released row and the paired difference against the rankings of the same run
of the previous build. **The run was repeated and wrote byte-identical rankings and branch
outputs** (589 s; `research/logs/fullfold-5Ms-N5u48-L-ion-net2-again.cmp`).
Agreement with the analysis code on the full fold
(`research/logs/consensus-equivalence-5Ms-N5u48-L-ion-net2.log`): forward, library and
intact-ion outputs equal to those of the previous build's run (difference 0); inverse
distances equal to those of the separate scoring pass on the store that the packaged
functions build (`research/logs/eval-score-N5-pkg-hyb-p48.log`; difference 0 for every
supported candidate and the same first candidate for 19,429 / 19,429 queries; the 61,937
entries of unsupported candidates are 1.0 in the package and a sentinel in the analysis
file); consensus term - 19,428 queries covered on both sides (one spectrum has similarity 0
to every other pool), largest absolute difference 5.6e-16; rank of the label
in the package's rankings equal to the analysis value for 19,429 / 19,429 queries (hence
0.8173 / 0.8738 / 0.9045 on both sides).
End-to-end replays of this build (forward simulation included) from a read-only copy
outside the workspace with an `env -i` environment and no other job on the GPU, each with
exit status 0, 0 unscored queries, unchanged file hashes of the copy (326 files)
and no process left behind. (After these replays the `training/` source copy of the build was
refreshed with the final analysis and check scripts; the 129 files outside `training/` are
byte-identical to the replayed ones, `research/logs/build-5Ms-N5u48-L-ion-net2.tested.sha256`,
and the published copy was replayed again.) Because the union spectra and the pool mean need whole pools
and the consensus term depends on the whole input, a replay on a subset (complete pools) is
compared with the analysis code run on **the same subset**
(`research/logs/consensus-subset-5Ms-N5u48-L-ion-net2.log`), not with the full-fold run:
- `val-tiny` (180 queries, 40 complete pools;
  `research/logs/replay-5Ms-N5u48-L-ion-net2-val-tiny.log`): 180 / 180 rankings, 87 s wall,
  2.75 GiB peak resident memory; label rank equal to the
  analysis value for 180 / 180; top candidate equal to the previous release's replay for
  179 / 180 (Hit@1 / 5 / 20: 0.9056 / 0.9111 / 0.9889; previous release 0.9111 / 0.9389 / 0.9889).
- edge-case input (24 hand-built queries: single candidate, 256 candidates, duplicate,
  unparsable, charged and unsupported candidates, missing metadata, adducts outside the
  supported two, empty and one-peak spectra, added to 180 validation queries;
  `research/logs/replay-5Ms-N5u48-L-ion-net2-edge.log`): 204 / 204 complete rankings, 95 s
  wall, 2.77 GiB peak resident memory; top candidate equal to the previous
  release's replay for 203 / 204.
- group edge cases, new for the union step (the edge-case input plus 42 queries in ten
  odd groups: all spectra of a group empty; an unsupported adduct; empty, zero-intensity,
  one-peak and 900-peak spectra in one group; duplicate, unsorted, non-positive and
  above-precursor peaks; identical spectra; a single-candidate pool; a pool without a
  usable candidate; an energy series of seven; two plus two spectra of two adducts; peaks
  closer than the tolerance; `training/checks/make_edge_groups.py`,
  `research/logs/replay-5Ms-N5u48-L-ion-net2-edge2.log`): 246 / 246 complete rankings,
  215 spectra in merged groups. (This replay shared the GPU with a training job; its
  411 s are not a timing.)
- `val-sub` (2,147 queries, 413 complete pools, 295,422 simulations x 5 members;
  `research/logs/replay-5Ms-N5u48-L-ion-net2-val-sub.log`): 2,147 / 2,147 rankings, 663 s
  wall, 3.69 GiB peak resident memory; label rank equal to the analysis value on the same
  subset for 2,147 / 2,147; official scorer on the subset: Hit@1 0.7960 (0.6985 - 0.8907),
  Hit@5 0.8896, Hit@20 0.8985 (`research/logs/replay-5Ms-N5u48-L-ion-net2-val-sub.report.json`;
  previous release on the same subset: 0.7648 / 0.8528 / 0.8985, paired difference
  **+0.0312 [+0.0026, +0.0710]**; `qo3ligq0`, without the consensus term: 0.7718 / 0.8407 / 0.8840 -
  see "It depends on the input set").
The published copy was replayed once more on `val-tiny` (`EXPERIMENTS.md` E72).

**Not run for this build:** an end-to-end replay on the full fold with all simulations
recomputed (about 1.6 h of the single GPU). The simulation code and the forward weights are
those of `kyd8miv4` (unchanged in `sjhb_7v0` and here), which was replayed that way after its release (`EXPERIMENTS.md` E66 h:
5,617 s; first candidate equal to the saved-simulation run for 19,429 / 19,429 queries,
official 0.8022 / 0.8719 / 0.9164 as released), and the forward distances of this build's
full-fold run are byte-identical to those of that release's run.

## Limits

- Non-domain conditions (`[M+Na]+`, missing collision energy; half of the validation queries)
  remain much weaker than the stock GLACIER domain (0.689 vs 0.945). The largest single
  class of misses is still Orbitrap pools of many `[M+H]+` / `[M+Na]+` spectra without a
  recorded energy and with few peaks per spectrum (E33). On unseen molecules the simulator's
  intensity model is the weak part (E42 d).
- The validation estimate depends on a few very large pools (47 % of validation queries sit
  in pools with >= 16 spectra and are hit or missed as a whole; one pool is 2.8 % of the
  fold); the molecule-group interval is wide (0.760 - 0.862), and member sets, the ensemble
  rule, the fusion constants, the inverse score, the inverse input, the inverse training recipe, the
  intact-ion weights, the consensus settings and the library settings were chosen inside
  that noise.
- **The gain of this release over `sjhb_7v0` is a gain at rank 1 paid for at rank 20, and
  per query it is not significant.** Official Hit@1 +0.0111 [-0.0049, +0.0273]; pool-macro
  Hit@1 +0.0053 [+0.0012, +0.0097] (35 pools gained, 17 lost); pool-macro Hit@20 **-0.0035
  [-0.0062, -0.0009]** (5 gained, 17 lost), official Hit@20 0.9045 against 0.9169; Hit@5
  unchanged within noise. On the replayed subsets: `val-sub` (12 % of the fold) +0.0312 [+0.0026, +0.0710],
  `val-tiny` (180 queries) -0.0056 [-0.0203, 0.0000]. With the union input the inverse
  branch is right much more often outside the stock domain (alone 0.380 -> 0.517), and the
  release gives it four times the weight in large non-domain pools (0.05 -> 0.2); where it
  is wrong, its distance now pushes the label further down than before. The two weights
  were chosen for Hit@1 among eleven pairs on the validation fold. With the weights of
  `sjhb_7v0` the union input alone gives pool-macro Hit@1 +0.0021 [-0.0006, +0.0047] and
  pool-macro Hit@20 -0.0012 [-0.0030, +0.0003]. Whoever needs the first twenty rather than
  the first candidate is better served by `sjhb_7v0`.
- **The union spectrum assumes that the spectra of one pool are spectra of one compound** -
  as the pool mean (item 7) does - and its effect depends on how the input is composed. A
  pool that arrives with fewer than three spectra of one adduct and condition class is
  read spectrum by spectrum as before (2,381 of the 19,429 validation spectra); a fold with
  fewer spectra per pool gains less. The networks were trained on single spectra with at
  most 24 peaks and are applied to unions with up to 48; training them on unions or with 48
  peaks did not help so far (E72 c, E73), so the release applies them outside their
  training distribution because validation retrieval says it is better. The
  share-of-spectra intensity discards the measured intensities of non-domain groups; it is
  the better input for these networks on this fold (other-condition Hit@1 of the branch
  alone 0.4625 -> 0.5167 against the intensity union), nothing more general. The branch
  now costs three times as long as before (159 - 182 s on the validation fold).
- **The gain of `sjhb_7v0` over `kyd8miv4` (E70) is small and partly selected.** Official
  +0.0041 with an interval that ends at zero (+0.0001), on `val-sub` +0.0056 [-0.0004, +0.0121];
  (numbers of `sjhb_7v0`)
  the set of five networks was chosen among thirteen ensembles on the validation
  fold. What is stable is the per-pool gain (+0.005 to +0.007 pool-macro for every
  noise-trained network or ensemble, intervals above zero). The spurious peaks are random
  sub-formulae; they imitate the *presence* of unexplained peaks in measured spectra, not
  their chemistry (a variant that placed them next to real peaks was no better), and
  heavy molecules (above 850 m/z) and sodium adducts above 500 m/z did not improve.
- **The rankings of an input are computed jointly, and the gain of the consensus term needs a
  large input.** The consensus term uses the spectra and current answers of the other
  pools of the same input. A query is ranked differently when the input is split,
  reduced or extended; the validation estimate applies to an input like the validation
  fold given in one call. On shares of the fold the pool-macro gain shrinks from +0.015
  to +0.011 (50 %), +0.007 / +0.013 (25 %) and +0.003 / +0.006 (10 %) (measured for
  `kyd8miv4`), and on the 12 % subset `val-sub` the official Hit@1 of `kyd8miv4` was 0.013
  **lower** than without the term (one pool of 22 spectra; `sjhb_7v0`: 0.7648 against 0.7774
  without the term; this release: 0.7960 against 0.7946 without the term,
  0.0242 higher than `qo3ligq0`). How many related molecules the test fold holds per input is unknown.
- The consensus term propagates the package's own guesses. It makes the answers for
  related spectra agree with each other; where the models are wrong about related pools
  in the same way it reinforces the error, and it turned 33 validation pools that were
  right into misses (83 the other way). It reorders pools whose first candidates are
  nearly tied, and no measured quantity (own margin, neighbour similarity, neighbour
  confidence) tells its gains from its losses, so it has no confidence gate. Hit@5 and
  Hit@20 per query are lower than in `qo3ligq0` because of one very large
  pool. Its official gain varies by +/- 0.015 between equivalent settings. Pools whose
  targets share a 2D structure with another pool's target (354 of 3,386 on validation)
  gain at about five times the rate of the others (32 of 354 against 51 of 3,032); a
  fold without such pools would gain less.
  The search among the input spectra is quadratic in their number (8.5 s for 19,429).
- The library branch depends on the train fold containing structural analogues of the
  query molecule with similar spectra. Where it has none, its vote is diffuse and, after
  the prior correction, close to uninformative; it cannot identify a molecule by itself. Its
  weight is a constant; a confidence-dependent weight was not explored.
- The inverse networks are trained mostly on simulated spectra, half of them simulated by
  this package's own forward members. They therefore inherit what those simulators get
  wrong, and the two branches are less independent than their architectures suggest. Their
  gain over the earlier networks lies entirely below 700 m/z; heavy molecules (31 % of
  the validation queries, 4 % of the corpus rows) did not improve, and adding generated
  heavy structures to the training data made it worse (E61); the networks of `sjhb_7v0`,
  kept here, did not change that. The five networks share seed, data and architecture and differ in
  one augmentation setting each, so they are less diverse than five recipes; one retrained
  network moves the fused Hit@1 by about +/- 0.003 (E63, E70). What the trainer measures on
  validation spectra (loss, cosine to the true fingerprint) does not order the networks by
  retrieval (E70), so every candidate network needs a full-fold retrieval run. Three of
  the five forward members share run B's first 20,000 steps.
- The intact-ion term can only tell formulae apart. It is silent when the spectrum does
  not contain the unfragmented ion (60 % of the validation queries have no candidate
  with a peak at its ion mass) and it never separates isomers, which are the bulk of the
  remaining errors: with perfect formula knowledge release `2neva96r` would gain 2.6
  points, the term gains about 0.7 (E64). A fragment or noise peak that happens to lie at
  a wrong candidate's ion mass counts for that candidate; the small weights bound the
  damage. Its error model has one row per coarse acquisition class; instruments or
  calibrations unlike the train fold's would be scored with the wrong width.
- Candidates that RDKit cannot parse, contain unsupported elements or have more than 100
  heavy atoms get forward distance 1; elements outside
  `C N P O S Si I H Cl F Br B Se Fe Co As Na K` get inverse distance 1. A candidate without
  a fingerprint has library distance 0 (no vote, no prior); queries with an adduct other
  than `[M+H]+` / `[M+Na]+` get no inverse, no library and no intact-ion term (they do get
  the consensus term when their spectrum resembles another pool's).
- The reported `precursor_mz` field is used by the forward scoring view and by the library vectors to
  separate fragment peaks from the precursor region, and by the library's neutral-loss view
  (`precursor_mz - m/z` of the *query's own* peaks, compared with library spectra; it is
  never compared with a candidate's mass); the consensus term compares the same two
  vectors between spectra of the input. A mass-error term on that field was evaluated
  (E21) and deliberately **not** enabled: for a large part of the benchmark the field is
  not a measurement but a value computed from the reference formula (in the train fold it
  equals the label's theoretical ion mass within 0.05 mDa for 96 % of the Orbitrap
  `[M+H]+` spectra with an energy). The inverse branch and the intact-ion term do not
  read the field. The intact-ion term compares candidate masses with *peaks of the
  spectrum*, whose errors in the same class are Gaussian with a width of 0.7 - 1.5 ppm,
  as measured values are; one small class (365 train spectra, `[M+Na]+` Orbitrap with
  four-decimal peak lists) looks recalibrated (0.1 ppm) and is not treated differently.
- The same fixed weights and library handle every query; acquisition metadata (adduct,
  presence of a collision energy) and the number of spectra per pool select the fusion
  weights; the other queries of the input enter through the union spectra of the inverse
  branch, the pool mean and the consensus term; candidate order, labels and popularity
  are never read.

## Runtime

`/opt/glacier/bin/python` (override with `MASSSPECGYM_GLACIER_PYTHON`), one GPU, <= 14 CPU
workers, no network, no writes inside the package. Forward branch: every candidate is
featurized once and simulated by all five members; the simulation is GPU-bound and linear
in the number of members (about 2,850 simulations / s per member on an H100, E45).
Everything else on the full validation fold with the five members' simulations loaded from
disk, 13 workers: 449 s and 589 s in the two runs of this build (first run: canonicalization and planning
84 s, candidate store with fingerprints and union spectra 57 s, intact-ion term 0.6 s, library branch 99 s
of which the neighbour search on the CPU 91 s, inverse branch with five networks 159 s,
scoring 69 s of which the consensus term 26 s; second run: 80 s, 76 s, 0.8 s, 160 s (155 s), 182 s,
45 s (19 s)). Neither run had the machine to itself - the first shared the GPU with a training job, the second ran while the load average of the host
was about 50 (jobs outside this container) - and `sjhb_7v0` took 338 s under better conditions;
the part that this release adds is the inverse branch: about 32 - 36 s per network on the fold instead of
about 10 s, because the networks read up to 48 peak tokens instead of 24 and pairwise attention biases grow with the square.
End to end with 13 workers and no other job on the GPU: `val-tiny` (180 queries, 29,258 simulations x 5 members)
87 s; `val-sub` (2,147 queries, 295,422 simulations x 5 members) 663 s, of which the simulation 602 s (about 490 candidates / s for the five members).
**Measured end to end on the full validation fold for the previous release `kyd8miv4`**
(`EXPERIMENTS.md` E66 h; relocated read-only copy, clean environment, 16 cores, one H100,
no other GPU job): **5,617 s wall**, of which 5,344 s for 2,540,748 simulations x 5
members (about 600 candidates / s at the start, about 225 / s for the
largest molecules, which come last), 11.6 GiB peak resident memory. This release has the
same forward path and adds about 160 s for the inverse branch (three more networks since
`kyd8miv4`, and the 48-peak union input), so **about 5,800 s
are expected for a fold of the size of validation or test** and about 11,500 s if every
pool had 256 candidates - inside the 18,000 s limit. This build itself was not replayed
end to end on a full fold. Host memory, measured
on the full validation fold: 11.9 - 12.0 GiB peak resident in the largest process (the neighbour
search holds a dense 400 x 194,119 similarity block per chunk); the annotation workers are
forks of about 1.7 GiB each (mostly shared pages).

## Files

`infer.sh`, `infer.py`, `fastfeat.py` (compact featurization, tensor-equal to the stock one),
`inverse.py` (formula annotation, `FormulaFormer`), `invrun.py` (inference-side candidate
store, pooled scoring and the ensemble score), `library.py` (library-neighbour branch),
`ionterm.py` (measured intact-ion term), `consensus.py` (cross-pool consensus term), `model.pt`,
`model_config.json`, `model_manifest.json`, `vendor/ms_pred` (+ `LICENSE.ms-pred`),
`training/` (training, preparation, publication and analysis source used for this release;
`training/inv/` holds the inverse-branch preparation and training code,
`training/build_library.py` builds the library, `training/analysis/ion_fit.py` fits the
intact-ion table, `training/analysis/netprop.py` is the analysis twin of `consensus.py`,
`training/checks/consensus_equivalence.py` and `training/checks/consensus_subset.py` compare the two,
`training/checks/consensus_determinism.py` tests the term for bit-reproducibility;
`training/inv/invdata.py` holds the training augmentations of the inverse networks,
`training/analysis/recur_store.py` is the analysis twin of the union step of `invrun.py` (it built every input
variant of E72), `training/analysis/rank_strata.py`, `inv_bonus.py`, `swap_strata.py` and `branch_strata.py` are the
stratified comparisons of E72, `training/checks/make_edge_groups.py` builds the group edge cases;
`training/analysis/real_vs_sim.py`, `rank_keep.py`, `noise_deltas.py` and `research/source/analysis/sim_missing.py` are the
train-fold comparisons of measured and simulated spectra behind them (tables `research/inv/noise_deltas.json`,
`research/inv/rank_keep.json`), `training/analysis/inv_swap.py`
evaluates an inverse branch inside the release rule). Experiment records: `EXPERIMENTS.md` and
`research/` at the package root.
