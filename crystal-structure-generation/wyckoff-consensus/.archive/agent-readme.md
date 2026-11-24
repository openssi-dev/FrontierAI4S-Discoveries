# WyckoffLM-CF — from-scratch composition-first autoregressive crystal generator (MP-20 train only)

**Model.** One decoder-only transformer (39.87 M parameters, `model.safetensors`; 12 layers, width 512, dropout
0.3, fixed periodic-table descriptors added to element embeddings) trained from random initialisation on
`mp20/train.csv` only (40 epochs, EMA weights, checkpoint with the best validation NLL). A crystal is one token
sequence `BOS, number of elements, (element, atoms per primitive cell)*, END, space group, (Wyckoff letter,
element, x, y, z) per symmetry orbit, END, a, b, c, α, β, γ` in spglib's standardized conventional cell
(coordinates on a 240-grid, log-binned lengths, 0.5° angles). The same network therefore models
p(number of elements), p(composition | number of elements) and p(structure | composition). Validation NLL
(45.11 nats/structure) and the validation rate at which the model recovers a held-out structure from its
composition are used only to pick the checkpoint and hyper-parameters.

**Generation (`generate.sh INPUT_ROOT OUTPUT_ROOT`).** Seeded, unconditional, no target inputs:
1. sample a composition from the model: the number of elements from the model's own distribution restricted to
   five or more (`min_elements`; the model then emits exactly that many elements); the element tokens are drawn
   at temperature 1.8 (`temps: {"CA": 1.8}`), every other token at temperature 1. The temperature only decides
   which formulas are proposed sooner: every log-probability used below is the model's untempered one. (The
   formulas that pass the rules below are few and a request has to find many of them; at 1.8 a round of proposals
   finds as many distinct first-class compositions as at 1.3 and about three times as many of the second class,
   see "Acceptance classes".) A proposed composition is considered once per request (held-back ones and those
   whose structure samples failed step 4 are examined again, see "Acceptance classes") and skipped if it
   - was already examined in this request (`retry_rejected: false`) or reproduces a reduced formula of the
     training set (`train_formulas.json`, derived from `train.csv`; a novelty filter, not a source of
     structures);
   - has a model log-probability above −13 (`logp_comp_range`; the model's most probable five-element
     formulas are near-copies of training compounds), or its count tokens (the stoichiometry given the
     elements) have a log-probability below −4.5 (`logp_cn_range`);
   - fails the oxidation-state prior (`oxi_prior`, `oxi_priors.json`): for formulas with an anion (O, S, Se, Te,
     halogen, N, H at their closed-shell charge) every other element gets one oxidation state such that the
     formula is charge neutral; the score is the geometric mean over those elements of
     P(state | element, anion class), a table fitted by expectation–maximisation on the formulas of `train.csv`
     only. The score must reach 0.8 + 0.05 · max(0, −14 − L), where L is the model's log-probability of the
     element tokens (`gm_min`, `el_slope`, `el_ref`): the less probable the model finds the set of elements,
     the more typical their oxidation states have to be. A composition that reaches 0.8 but misses the raised
     value by at most 0.3 (`margin_min`) is not dropped but belongs to the second class below; a larger
     shortfall is never used. Formulas with no neutral assignment or without an
     anion (`require_tested`: the prior cannot test intermetallics, so they are not generated) are skipped.
     Held-out validation five-element compounds have a median score of 0.74; the model's own five-element
     proposals reach 0.7 only one time in eight (typical failure: a cation in a rare state, e.g. W4+ next to
     Sr2+ in an oxide);
2. sample 16 structures for that composition from the same model (`k_struct`), with hard symmetry constraints
   (valid Wyckoff letters for the sampled space group, orbit multiplicities that add up to the composition);
3. keep the most frequent crystal among the 16 (`select: mode`, `conc_equiv`): the samples are grouped by (space
   group, Wyckoff/element assignment), and arrangements that describe the same crystal in equivalent settings
   (for instance the origin choices that exchange the Wyckoff positions 4a/4b or 4c/4d of F-43m) are merged by
   comparing one representative of each with pymatgen's `StructureMatcher` at its default tolerances. The
   share of the 16 samples that fall on the most frequent crystal is used as the model's structural confidence
   for the composition; the composition is dropped if the share is below 5 of 16 (`min_conc`). The structure
   kept is the sample with the highest coordinate/lattice likelihood of the most frequent arrangement of that
   crystal (`pick: best`);
4. reject the structure (and move on to the next composition) if it is undecodable, has overlapping atoms, if
   its volume is above the sum of the per-element atomic volumes fitted on the training set or more than 22 %
   below it, or its shortest distance is below 0.9 of the shortest training distance of that element pair
   (`geom_prior`, `geom_priors.json`), if its (space group, Wyckoff-letter) prototype never occurs in the
   training set (`min_proto_count`, `train_protos.json`), or if its nearest-neighbour distances deviate from the
   training-set medians of the same element pairs by more than 0.08 r.m.s. in log units (`bond_prior`,
   `bond_priors.json`; all three files are per-element / per-element-pair / per-prototype statistics of
   `train.csv`);
5. compute the bond-valence mismatch of the structure (`bvs_prior`, `bvs_priors.json`; a descriptor only, the
   structure is not changed): with the oxidation states of step 1, every atom's bond-valence sum
   Σ exp((R0 − d)/b) over its counter-ions within 6 Å (b = 0.37 Å, the usual universal constant) is compared
   with its formal charge; the mismatch is the r.m.s. deviation over the atoms (the "global instability index"
   of bond-valence theory, in valence units). The R0 table is fitted on `train.csv` only: for every training
   structure with a charge-neutral assignment and every cation site with one kind of anion around it, the R0
   that makes the site's sum exact; the table holds the median per (cation, oxidation state, anion) with at
   least five sites (839 entries; e.g. Ti4+–O 1.825 Å, Sr2+–O 2.155 Å). An atom with a counter-ion closer than
   3.2 Å that has no table entry is left out; the mismatch is undefined if fewer than half of the atoms are
   covered. A large mismatch means that the proposed bond lengths cannot satisfy the valences of the proposed
   cations, i.e. a strained arrangement. The value decides the acceptance class below;
6. write cells of at most 10 atoms as their most compact two-fold supercell (`supercell_max_atoms: 20`) and
   displace every atom by Gaussian noise of σ = 0.05 Å (`rattle_sigma`). Sampled cells are exactly symmetric;
   a symmetric starting point keeps a downstream relaxation on a saddle point, and a one-formula-unit cell
   cannot express cell-doubling distortions such as octahedral tilts.

**Acceptance classes (`fill_rounds`, `conc_first`, `conc_fill`, `bvs_prior`, `spot_proto_min`, `held_rank`,
`held_again`).**
The formulas that pass all of the above form a small set that a 2,500-sample request nearly exhausts, and two
requests with different seeds share about 60 % of their formulas. The request is therefore filled in order of
confidence. Three conditions are checked on every structure that passes steps 3–4:
(a) its share in step 3 is at least 0.6 (10 of 16 samples; `conc_first`, `conc_fill`);
(b) its prototype has at least 31 training entries (`spot_proto_min`);
(c) its bond-valence mismatch is defined and at most 0.45 (`gii_first`) if the composition passes step 1
in full, or at most 0.25 (`gii_fill`) if it only reaches the score 0.8 and misses the raised
element-dependent value: a less typical chemistry has to be made up for by a tighter structure.
- During the first 3,000 rounds of 32,768 proposals (or 30 % of the time budget,
  `fill_after_frac`) the compositions that pass step 1 in full are examined, and a structure that meets all
  three conditions is accepted on the spot; compositions that miss only the raised oxidation value are set
  aside unexamined.
- Then all set-aside compositions are examined in order of smallest shortfall (steps 2–5 unchanged) and
  accepted on the spot under the same three conditions (with the tighter mismatch limit).
- Every structure that passes steps 3–4 but misses a condition is held back. One examination (16 samples) is
  a noisy measurement of a composition: the same formula examined in two requests meets all three conditions
  in one and misses one in the other about one time in six, and such formulas turned out as good as those
  that met them at once. If the request is still incomplete after the set-aside compositions, two things
  happen. First (`drop_again`), the compositions that pass step 1 in full and whose first examination found a
  crystal with the required share but no sample of it that passes step 4 are examined up to 2 more
  times; as soon as an examination yields a structure the composition joins the held-back ones, with each
  earlier examination counted as one without a structure. Then every held-back
  composition is examined 7 more times (`held_again`; steps 2–5 with 16 fresh samples each
  time). Each examination gets the value (number of missed conditions) + 5 × (excess of the mismatch
  over the limit of the class, in valence units; the excess counts 0.5-fold for set-aside compositions,
  whose limit is tighter) (`held_rank: flags`, `held_excess_weight`, `held_fill_weight`); an examination that
  yields no structure in steps 3–4 counts as 2 (`held_again_miss`), values are capped at 3
  (`held_again_cap`). A structure whose mismatch is undefined (no tabulated bond-valence parameters) is valued
  as if it exceeded its limit by 0.1 (`held_untested_excess`) if its composition passes step 1 in full;
  if the composition was set aside it is used last of all: an untested structure cannot make up for a less
  typical chemistry. The held-back compositions are then used in this order: first those with at least one
  examination that meets all three conditions, then the others; within both groups by the mean value of all their
  examinations (8, or more for those that joined later), ties in the order of first examination. The structure written is the one from
  the examination with the lowest value. Only then do further rounds of new proposals follow.
In the development request below 800 of the 2,500 structures were accepted in the first stage (524 after 50 rounds, 614 after 100 rounds, 719 after 300 rounds, 764 after 600 rounds, 783 after 1,000 rounds, 797 after 2,000 rounds and 800 after 3,000 rounds),
131 came from the set-aside compositions (230,808 of 230,808 examined), 0 from later
rounds and 1,569 from the held-back structures (5,432 were held, 703 of them after one of
35,471 further examinations of 17,961 compositions without a structure; 488 met all three
conditions in at least one of their examinations; at the first examination that gave a structure 2,405 of them miss one condition, 1,710 two and 883 three, 115 none (all found by `drop_again`), 319 are untested structures of set-aside compositions).

Every requested structure is written as a CIF. No relaxer, no scorer assets, no network, no training or weight
change at inference; all selection uses only the model's own samples and training-set statistics (no rule is
fitted to energies or to any reference database; the handful of thresholds above were chosen on development
requests scored with the task's evaluation tools and confirmed on a fresh seed, see below). Steps 3–5 run in
forked CPU worker processes (`workers`, at most 16; results are consumed in order, so the output is
deterministic for a seed on the same hardware; the workers are joined before `generate.py` exits; if the GPU runs
out of memory a batch is sampled in halves, which changes the random stream but not the distribution). A request of 2,500 structures
takes about 152 minutes on one H100 (3,000 rounds); a wall-clock guard (`time_budget_s`, 14 h for the
whole run) starts the second stage early, later relaxes steps 1 and 3–5 and finally falls back to plain model
draws so that every requested structure is always written.

**Files.** `generate.sh`, `generate.py`, `model.py`, `sample.py`, `symm.py`, `tokens.py`, `filters.py`,
`config.json` (architecture, sampling settings, space-group → Hall-number map and element list seen in
training), `wyckoff_tables.json` (Wyckoff multiplicities of the 230 space groups, generic crystallography),
`train_formulas.json`, `train_protos.json`, `geom_priors.json`, `bond_priors.json`, `oxi_priors.json`,
`bvs_priors.json` (training-set statistics for `filters.py`), `model.safetensors`, `model_manifest.json`.

**Scope of the samples.** The generator is deliberately narrow, and the narrowing is done by the rules above,
not by the model alone. Five or more elements is 2.7 % of the model's composition distribution; of the distinct
five-element proposals inside the two log-probability windows about one in 41 pass the oxidation-state rule
in full or within the allowed shortfall, and about one in 130 of the compositions examined in steps 2–5
ends up in the request (a long request digs into less probable formulas: mean log p(composition) falls from −16.4 for the
first 250 accepted to −20.7 for the last 250 of the first stage). The result is multi-cation oxides
(59 % contain O) and halides (40 % contain F, Cl, Br or I); ordered double perovskites AA'BB'X6 are by
far the largest family (76 % of a request is in space group 216), with cuprate-, pyrochlore-, elpasolite-
and layered-perovskite-like cells behind them; sulfides, nitrides and all intermetallics are rare or absent.
Because the accepted set is small, different seeds return many of the same formulas (with re-sampled
structures). In development batches the model's five-element compositions were novel far more often (84 %) than
those with two to four elements (45–57 %) at a similar rate of ending within 0.1 eV/atom of the hull. About half
of the doubled double-perovskite cells relax into a genuinely cell-doubled (tilted) structure that is
5–20 meV/atom lower than the one-formula-unit cell; such a distorted polymorph counts as different from the
undistorted aristotype of the same formula when a reference database only holds the latter.

**Development scores** (unseen seeds, UMA relaxation with the grader's recipe, installed LeMat-GenBench scorer;
reward = share of the request that is unique, novel and within 0.1 eV/atom of the hull).
This package: **0.9328** on a 2,500-sample request (seed 555): SUN 297, MetaSUN 2,035; 98.8 % of the structures novel, 95.0 % within 0.1 eV/atom of the hull, 0.6 % lost as duplicates of another structure of the request.
By class: accepted on the spot in the first stage 0.978 (n = 800), set-aside compositions accepted on the spot 0.901 (n = 131), held-back structures 0.913 (n = 1,569): 0.955 for the 488 with at least one examination that meets all three conditions (0.968 for the 155 of them found by `drop_again`), 0.894 for the 1,081 others (0.909 for the 99 found by `drop_again`; by missed condition of the written structure: share only 0.955 (n = 134), prototype count only 0.909 (n = 253), mismatch only 0.876 (n = 694, of which 40 with an undefined mismatch: 0.775)).
The request uses the seed of the previous package's request on purpose, so that the comparison is not blurred by the difference between seeds: the two packages differ only in the treatment of the held-back compositions. The two requests share 2,094 formulas (same space group in 99.9 %; hit rate 0.932 and 0.934); the 406 held-back formulas that only the previous package used scored 0.778, the 406 that only this package uses 0.929. No scored sample of seed 555 entered the design of the repeated examinations: it was derived from formulas shared by three earlier requests (other seeds) before the previous package was scored, and the settings (7, 2, 3, 2) were not tuned on scores.
Fresh seed: a 5,000-sample request of this package with seed 777. Its first 2,500 structures are what a 2,500-sample request with that seed writes (the request size enters only the final cut); relaxed and scored in full they give **0.9208** (SUN 298, MetaSUN 2,004; on the spot 0.976 (n = 799) / 0.964 (n = 137), held-back 0.889 (n = 1,564): 0.946 for the 502 with an examination meeting all three conditions, 0.862 for the 1,062 others). A random half of the 2,500 held-back structures that the 2,500-sample request does not use was scored as well: 0.661 (n = 1,250) — the order uses the held-back structures down to about where they turn bad. The two seeds differ mainly in the held-back structures without an examination meeting all three conditions (0.894 against 0.862); expect about 0.92–0.93 on a new seed. One variant of the order was tested on seed 555 and not adopted: mean value plus 4 × the lowest value within both groups replaces 264 of the 2,500 structures, and these score 0.845 against 0.837 for the 264 they replace (2 hits). A second variant, more examinations (`drop_again` 6 and `held_again` 15 instead of 2 and 7), was generated, relaxed and scored in full on seed 555 and not adopted either: 0.9280 (SUN 299, MetaSUN 2,021). It uses 700 held-back structures with an examination meeting all three conditions instead of 488 (0.941 against 0.955) and 869 others instead of 1,081 (0.876 against 0.894); the 223 formulas it adds score 0.888, the 223 it replaces 0.906, so further examinations bring nothing. The same package without `drop_again` (seed 666): 0.9044 (SUN 271, MetaSUN 1,990; on the spot 0.978 / 0.930, held-back 0.864, 328 of them with an examination meeting all three conditions).
Previous package (same model and steps; one examination per composition, held-back structures in order of the value of that examination; seed 555): 0.9072 (SUN 260, MetaSUN 2,008; on the spot 0.976 / 0.893, held-back 0.873).
Package before that (on the spot a share of at least 0.5 and a mismatch of at most 0.5 / 0.25, no prototype-count condition, held-back structures in order of mismatch excess only, 1,500 first-stage rounds; seed 333): 0.8968 (SUN 262, MetaSUN 1,980; on the spot 0.953 / 0.958, held-back 0.833). The three conditions and the form of the value were read off the scored samples of that request and of the two before it (structures meeting all three conditions 0.985, one missed 0.87–0.92, two missed 0.78–0.84).
Earlier (same model and steps 1–4, no bond-valence step: every structure with a share of at least 5 of 16 was accepted, first class first; seed 111): 0.8472 (SUN 256, MetaSUN 1,862; first stage 0.871, set-aside compositions 0.746).
Rule development: two 5,000-sample pools without the element-dependent threshold, the −13 cap and with a
confidence cap (arrangement share ≤ 0.9), 1,750 scored each: 0.723 (element temperature 1) and 0.717 (1.3); a
250-sample request of compositions above that confidence cap scored 0.888, so the cap was removed.
Previous packages (model without the number-of-elements token, so that five-element compositions had to be
found by rejection): 0.6716 on a 2,500-sample request (SUN 164, MetaSUN 1,515; oxidation prior ≥ 0.7, no
prototype / stoichiometry / lower-confidence rules); 0.4856 without the oxidation-state prior, the
log-probability cap and the one-examination rule; steps 1–2 and the distance checks only 0.424 and 0.376 on two
250-sample seeds; at least 10 atoms instead of five elements 0.280 (n = 300), no restriction 0.167; structure-first
model 0.1825.
Reference rows: smoke generator 0.106, OMatG starter 0.208 documented (0.195 with the installed scorer).
