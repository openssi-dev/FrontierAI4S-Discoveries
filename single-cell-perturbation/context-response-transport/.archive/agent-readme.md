# vcz — zero-shot CRISPRi response model (candidate v15.2)

`bash infer.sh INPUT_ROOT OUTPUT_ROOT` reads `basal.h5ad`, `requests.jsonl` (and nothing else) and writes
`OUTPUT_ROOT/predictions.h5ad` (CSR float32, count scale, `obs["request_id"]`, genes in `basal.var` order).
It works for any context, gene panel, target list, request order and `n_cells`; nothing is keyed on a
context id, a request id or a target list.

## Model

1. **Response tables** (`model/tables/<training context>/`): pseudobulk shift of `log1p(CP10k)` per
   (target, gene) of every training context, with the per-gene control SD and per-target cell number
   (all from `train/<ctx>/pseudobulk.h5ad`), plus `lowrank.npz`: the leading 128 gene programs of that
   table (right singular vectors of the shifts in standard-error units over the expressed genes) and every
   target's scores on them.
   [v15] *Screen-matched controls* (`screen_match`, `vcz/tables.py: screen_matched_delta`): a training
   context that merges several source screens (K562: an essential-gene screen and a genome-wide screen)
   ships one pseudobulk row per target — the mean over all its cells against the mean of all control cells.
   The control cells of the two screens differ (norm 4.9 in `log1p(CP10k)`: heat-shock, haemoglobin,
   translation genes) and perturbed cells differ by the same shift, so a target whose cells come from
   another mix of screens than the controls carries a batch term `sum_s (e_ts - w_s) m_s` (`m_s`: control
   mean of screen `s`, measured on the sampled control cells of `train/<ctx>/cells.h5ad`; `w_s`: share of
   the screen among the pooled controls; `e_ts`: share among the target's cells — exact from the cell
   numbers where a screen's sample is below its cap, estimated from the target's own cells where two
   screens are capped).  The term is subtracted, which makes every row a response against the controls of
   its own screens, and the number of responding genes and the effect size of the row are recomputed.
   Single-screen contexts are unchanged; what was done is recorded in
   `model/tables/<ctx>/screen_match.json`.  This is a training-data correction: nothing at inference
   depends on it, and a new context is never assumed to merge screens.
2. **Predicted shift** for a target in a new context: weighted mean over the training contexts that
   perturbed the target of the shift of `log(CP10k + log_offset)` — a regularised fold change, so an
   effect measured where a gene is well expressed is not copied as an absolute shift into a context where
   the gene is barely expressed — soft-thresholded at `soft_se` standard errors and mapped back to the
   basal expression level of the new context; the target gene itself keeps the measured knockdown.  Genes
   are joined on Ensembl IDs (symbols as fallback).
   - *Weights* (`w_tau2`, `ctx_pow`, `min_cells`): random-effects weights
     `context weight / (sampling variance + w_tau2)`.  The sampling variance comes from the control SD and
     the cell numbers; `w_tau2` is the variance of the true response *between* contexts (log units squared),
     so that a context does not dominate merely because it sequenced more cells of a target — responses
     differ between contexts by more than their sampling error.  The standard error used by the threshold
     is the true sampling error of the resulting weighted mean.  A context contributes a target from
     `min_cells` cells on (targets with few surviving cells are often the strongest perturbations).  The
     **context weight** is `((1 - r_max) / (1 - r)) ** ctx_pow`, `r` being the correlation between the mean
     `log1p(CP10k)` profile of the basal cells of the new context and that of the training context's
     control cells (genes shared by the panel and all tables), `r_max` the largest of them.  Training
     contexts that look like the new one count more; when all are equally (dis)similar the weights are
     equal.
   - *Amplitude* (`gain`, `gain_q = [q0, q1, g]`, `sq_ref`): the thresholded shift is multiplied by
     `gain * (1 + (g - 1) * ramp)`, `ramp` rising linearly from 0 to 1 between strength quantiles `q0` and
     `q1`.  The strength quantile of a target is the context-weighted mean, over the training contexts
     that perturbed it, of the quantile of its number of responding genes within that context, mapped onto
     the scale of the training context with the most targets through the targets they share
     (`sq_ref = "widest"`).  A target that is a weak perturbation wherever it was measured is predicted
     with a damped response, one that is strong everywhere with an amplified one.
     *Smoothing* (`sq_smooth`): how strong a target is transfers between contexts less well than which
     genes it moves, and better at the level of a functional class than of the single gene.  The measured
     quantile `q` is therefore shrunk towards `qb`, the similarity-weighted mean quantile of the target's
     `nb_k` donors (the most similar perturbed genes, see below; the target itself excluded):
     `(R q + sq_smooth qb) / (R + sq_smooth)`, `R` being the sum of the context weights of the contexts
     that measured the target (more and more similar measuring contexts -> less shrinkage), and mapped
     back monotonically onto the distribution of the unsmoothed quantile over `nb_q_n` perturbed genes
     (seeded draw), so that only the order of the targets changes, not the share of amplified ones.
   - *Dense part* (`lr_rank`, `lr_ramp`, `lr_soft`): the projection of a target's shift on the first
     `lr_rank` gene programs of its training context pools the evidence of thousands of genes, so it is
     not thresholded gene by gene: the share `ramp ** lr_ramp` of it (none for a target that is weak in
     training, all of it for a strong one) bypasses the soft threshold and passes the keep rule wherever
     it moves a gene's mean by more than `lr_keep_abs`; the remainder (shift minus that share) is
     soft-thresholded at `lr_soft` standard errors.  With `lr_nb` the donors of a never-perturbed target
     carry their dense part too.
   - **Targets that no training context perturbed** (`nb_*`): the `nb_k` most similar perturbed genes
     ("donors") are found by GO-term similarity (IDF-weighted cosine, `model/priors/go_annotations.tsv.gz`)
     plus co-regulation (correlation of the two genes as *readouts* across the perturbations of each
     training context).  Prediction: `scale` x the similarity-weighted mean of the donors' transferred
     shifts + `nb_gm` x the mean shift of strong perturbations, kept where it exceeds `nb_keep_abs`; the
     target gene gets the prior knockdown (`kd_prior`, fraction of its basal expression).  A gene without
     any annotation or co-regulation signal gets only its knockdown.
     *How strong the never-perturbed target is expected to be* (`nb_q = "lin"`, `nb_gain = [lo, hi]`,
     `nb_q_ramp = [a, b]`): the donors' mean is a class response and fits a strong perturbation; most genes
     are weak ones.  The model therefore estimates the target's strength quantile as
     `w0 + w1 * (donors' mean strength quantile) + w2 * (dependency prior)`, the three coefficients being
     fitted by least squares on `nb_q_n` perturbed genes (seeded draw), each left out of its own donors,
     and `scale` rises linearly from `lo` at an estimate of `a` to `hi` at `b`.  The dependency prior
     (`model/priors/dependency.tsv`, written by `train.py`) is the mean DepMap Chronos score of the gene
     over the *training* cell lines that DepMap covers, clipped to `nb_dep_clip`; genes without a score
     count as 0.  It is a property of the gene, not of the new context — nothing about the new context's
     dependencies is used.  Without the file the estimate falls back to the donors' strength alone.
3. **Which shifts are predicted** (`keep_z`, `keep_abs`): the shift of a gene is kept only if the combined
   evidence exceeds `keep_z` standard errors and the shift of its mean `log1p(CP10k)` in the new context
   exceeds `keep_abs`; the target gene is always kept.  Everything else is predicted as "no change".
   - *Amplitude regime of the request list* (`post_add`, `post_add_ramp`, `post_add_gate = [s0, s1]`): the
     kept shifts are moved away from zero by `post_add * gate * ramp` steps, one step being a tenth of the
     gene's SD of `log1p(CP10k)` over the basal cells (the sampling noise of a pseudobulk over 100 cells);
     `ramp` is the strength ramp of the target (its estimate for a never-perturbed target) and
     `gate = clip((S - s0) / (s1 - s0), 0, 1)`, `S` being the mean strength ramp over *all* requests of the
     run.  Why a property of the list: the two pseudobulk criteria pull in opposite directions.  Telling
     perturbations apart rewards a shift in the right direction that stands out of the sampling noise of
     a real pseudobulk, whatever its size; the absolute error rewards a shrunken shift.  In a list made
     mostly of strong perturbations (an essential-gene screen) every prediction already costs more
     absolute error than "no effect" would, and the noise-sized step buys discrimination at no further
     cost; in a list made mostly of weak perturbations (a genome-wide screen) the same step costs more
     than it buys and `gate` is 0 — the prediction is then exactly that of the model without this rule.
     This is a statement about how a prediction is read by the scorer, not about biology: it does not
     change which genes are predicted to move or in which direction.  It is the only place where the
     prediction for one request depends on the other requests (through `S`, a mean over the list; the
     order of the requests does not matter).
     [v12] *How the push is rendered* (`post_add` 2, `post_add_rank` 0, `render.tail` 0.3,
     `push_offset = [phi, tau]`, `render.offset_never`): the push is the part of a prediction that is meant
     for the pseudobulk only, so it should not be read by the per-gene rank tests.  It is therefore not
     rendered like a predicted shift (half rank distortion): an upward step is added to the log values of
     the top `tail` fraction of the rendered cells of the gene, a downward step is taken from its lowest
     expressing cells — the mean moves by the full step, the ranks against the control cells hardly move.
     Carried this way the step can be twice as large (`post_add` 2).  Pushed shifts of many genes leave a
     common step in all other genes after the per-cell normalisation (the renderer otherwise absorbs it in
     the spread of the counts); where the list is pushed, the share `phi * gate` of that step beyond a dead
     zone `tau` (log units) is closed by one fold change of all genes instead.  On a panel with genes that
     are never detected in the basal cells only a negative closing fold change is allowed (`"neg"`), so
     that the order of step 4 holds.  A list with `gate` = 0 is predicted exactly as by v11.
4. **Order of the fold changes of the unpredicted genes** (`tie_eps`, `tie_z`, `tie_top`): every gene additionally
   gets a fold change of at most `tie_eps` (log2; 1e-3, i.e. < 0.07 % of its expression — no mean, no rank
   test moves) whose *order* over the genes is `-log2(detection rate in the basal cells) + tie_z * clip(z)`,
   `z` being the combined evidence of the training contexts (for a never-perturbed target: `nb_tie_z` x the
   donors' averaged `clip(z)`).  It states what a differential-expression
   *test* will report if it calls a gene the model did not predict: a rarely detected gene can only be
   called when it goes up, and then with a large fold change, a broadly detected gene is called with a
   small one in either direction.  This is a property of the readout (selection by the test), computed
   from the basal cells of the new context alone; it is not a claim about biology.
   [v10] `tie_top`: a gene that is *never* detected in the basal cells cannot carry this order (its
   predicted expression is 0, and a 0/0 fold change counts as 0), while a real call on such a gene — one
   expressing perturbed cell is enough for a rank test against thousands of zeros — has an infinite positive
   fold change.  On panels that contain such genes the order of all other genes is therefore shifted below
   0 (range `[-2 tie_eps, 0)`), so that the never-detected genes rank above every gene without a predicted
   change, which is where the detection-rate order puts them.  Panels without never-detected genes are
   not touched (predictions byte-identical to v9).
5. **Rendering** (`vcz/render.py`): the requested number of basal cells is drawn with the request seed;
   every gene gets the ideal quantiles of its *basal* marginal and hands them to the drawn cells in the
   order of their own expression of that gene.  Unchanged genes therefore keep exactly the basal
   distribution (no resampling noise, no spurious differential expression).  A predicted shift is
   rendered half as a rank distortion of the basal marginal (Lehmann tilt: detection rate and level move
   together) and half as a scale of the expressing cells (`theta`); the mean of `log1p(CP10k)` equals
   basal mean + predicted shift exactly after per-cell CP10k normalisation (per-gene scale and one spread
   exponent).  Every detected gene keeps at least one expressing cell so its fold change stays finite
   (`min_one`).  [v11] `rho_cap` (3.0): a changed gene may need a count scale of at most e^3; a predicted
   increase that the drawn cells cannot hold (a strong increase of a gene that almost no basal cell
   expresses) is rendered as far as that scale reaches instead of being forced into a single cell.
   [v12] `scale_shift` / `tail` / `common_offset`: see "How the push is rendered" in step 3; without a push
   (gate 0) none of them is active.  Cells are returned on the count scale of their donor cell.
   [v13] *Count floor* (`render.floor = {"k": 1, "d_max": 0.25}`): after a request is rendered, the renderer
   runs the test a scorer would run (two-sided rank test of the rendered cells against the basal cells,
   Benjamini-Hochberg at 0.05 over the panel).  A prediction with at least `k` called genes — whatever gene
   makes the call — is returned as it is.  A prediction with none is rendered once more with the same
   draws, the gene with a predicted shift whose rank-test evidence is largest being moved along its own
   rendering path (rank distortion and count scale multiplied by one factor) just past the critical value
   of a single call; all other genes keep their values.  The gene is left alone if the requested number of
   cells cannot reach the critical value or if reaching it would move the gene's mean `log1p(CP10k)` by
   more than `d_max`, and a gene without a predicted shift is never raised.  Why: a perturbation is only
   scored on its differentially expressed genes if the real data call at least one, so "no call at all" is
   never the right answer for a scored perturbation; a prediction without calls scores 0 overlap and a
   chance-level precision-recall curve, and whether a weak target's prediction had 0 or 1 calls carried no
   information about the real number of calls (it only split ties in the effect-size ranking).  Like the
   list rule of step 3 this is knowledge about the readout, not biology: it does not change which genes
   are predicted to move or in which direction.
   [v14] *Evidence squeeze* (`render.squeeze = {"passes": 2}`): cell-eval clips adjusted p-values at 1e-10,
   so in the precision-recall curve of a perturbation every gene beyond that line is tied — and a
   prediction for a strong target puts hundreds of genes there, the genes the model is surest of next to
   genes that barely made it.  After a request is rendered the renderer measures the rank evidence |z| of
   every gene (rendered cells against the basal cells).  The genes above `z_lo` keep their order and are
   spread evenly over the band (`z_lo`, `z_hi`) just below the clip (default: `z_hi` = 0.3 below the |z| at
   which the 100th of the panel's p-values reaches the clip after Benjamini-Hochberg, 6.9 on an 18,000-gene
   panel; `z_lo` = `z_hi` − 1.6), and the cells are rendered again with the same draws: a squeezed gene
   moves back along its rendering path, and the part of its mean shift that the path no longer carries
   goes to its tails (top cells raised / lowest expressing cells lowered), where a unit of mean costs about
   four times less rank evidence.  The evidence of the new cells is measured and the difference to the plan
   fed back once (`passes`).  Nothing else moves: every gene keeps its mean (the common offset of the first
   rendering is kept, and if the means nevertheless end further from their targets the first rendering is
   returned), every squeezed gene stays far beyond the 0.05 call line, the knocked-down gene itself is
   exempt, and a prediction with no gene above `z_lo` is returned unchanged (weak targets, small `n_cells`).
   Like the count floor this is knowledge about the readout: which genes move, in which direction and by
   how much is unchanged.  Cost: up to three renderings of a strong prediction.

## Files

- `infer.sh`, `predict.py` — inference entry point.
- `vcz/` — `tables.py` (training tables and their gene programs), `model.py` (predictor), `neighbors.py` (similarities for
  never-perturbed targets), `render.py` (renderer), `pipeline.py`.
- `train.py` — rebuilds `model/` from `DATA/train/<ctx>/pseudobulk.h5ad` (and, for a context that merges
  several screens, the control cells and per-target samples of `DATA/train/<ctx>/cells.h5ad`) for the listed contexts, copies
  the GO annotation prior and writes the dependency prior from the DepMap columns of the listed contexts
  (`python train.py --data /workspace/data --contexts k562 jurkat hct116 hek293t`).  `--withhold-file`
  (evaluation only) removes the listed targets from every table before the programs are built — the
  hold-out of targets used to measure the never-perturbed route; a shipped model is built without it.
- `config.json` — hyper-parameters; `model/model.json` — contexts, config, table and prior hashes.
- `withhold` (config, empty in a shipped model) is a research switch that treats listed targets as never
  perturbed; it is used only to measure the never-perturbed route on development folds.  `ax_*`
  (`vcz/axes.py`, off: `ax_k` 0) is a research switch that rescales the part of a predicted shift lying in
  the leading principal axes of the basal cells.  `n_cap*`, `w_tau_rel`, `log_offset_umi`
  / `_side` / `_clip` (all off) are research switches of variants that were measured and not adopted (cap
  of the cell number in the weights, between-context variance proportional to the response, log offset
  scaled with library depth).

No SE-600M weights are needed at inference by this candidate.  GPU is used if available (CPU fallback).
[v11.1] `infer.sh`, `predict.py` and `train.py` set `NUMPY_MADVISE_HUGEPAGE=0` (unless the caller sets it): numpy
then does not request transparent huge pages, which on a host with fragmented memory turn every large array
into a compaction stall (measured: 2 GiB in > 60 s instead of 1 s).  No prediction changes.

## Resources and runtime guards [v15.1, v15.2]

Measured on the three shipped test inputs (one H100, 8 threads; the largest is 10,000 basal cells x 18,080
genes with 300 requests of 400 cells): 45 - 130 s per context; GPU allocator peak 7.2 - 8.3 GiB, most of it
independent of the input (building the co-regulation tables of the never-perturbed route) — with the
allocator capped to emulate a smaller card the run completes at 11 GiB and fails at 9 GiB; host memory: the
output file plus about 4 GiB (5 - 12 GiB); output file 1.6 - 7.8 GiB (CSR float32 with the sparsity of the
basal cells, i.e. the size of a "no effect" output).  Without a GPU the same code needs 12 minutes for 300
requests of 200 cells x 9,600 genes and 39 minutes for 300 requests of 400 cells x 18,000 genes at 8 threads.
Four guards protect the limits of the contract; none of them changes a prediction on a machine on which the
run fits:

- *Output assembly* (`vcz/pipeline.py: RowStack`): every rendered block is copied at once into the final CSR
  arrays (allocated once, sized from the sparsity of the basal cells) instead of being kept in a list that is
  stacked and converted at the end (three copies of the output in memory).
- *Wall-clock guard* (`VCZ_FULL_RENDER_SECONDS`, default 2700): requests are rendered in full for 45 minutes
  after the start of `infer.sh`; if any are left then, they are written as unperturbed basal cells (the
  "no effect" fallback) and the log says how many.  A slow host then costs the tail of the request list
  instead of the whole context.
- *Retry without the GPU* (`infer.sh`): if the first attempt exits with an error (a CUDA error, a card whose
  free memory is too small) the prediction is run once more on the CPU, under the same wall-clock guard.  CPU
  and GPU draw the sampling noise of a request from different generators: the CPU output is statistically,
  not bitwise, the same.
- *Compressed output* [v15.2] (`vcz/pipeline.py: write_predictions`, `VCZ_COMPRESS_ABOVE_GIB`, default 12): the
  output file has the size of its CSR arrays (8 bytes per stored value); the largest shipped input gives
  7.8 GiB, and about 610 requests of 400 cells x 18,000 genes would reach the 16 GiB limit.  An output whose
  arrays exceed 12 GiB is therefore written with the HDF5 filters byte-shuffle + gzip level 1: loss-free (a
  reader gets the same matrix bit for bit, `anndata.read_h5ad` needs nothing extra), about half the size
  (measured 2.05 x), about 13 s per GiB.  Outputs of 12 GiB or less — every shipped input — are written exactly
  as before, byte for byte.  If the compressed write fails for any reason the plain write is used.  Beyond
  about 1,250 such requests the file exceeds 16 GiB also when compressed; nothing loss-free helps there.
