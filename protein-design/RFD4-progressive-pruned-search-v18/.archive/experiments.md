# RFD4-Proteina Unified Inference-Time Search — Experiment Log

Hardware: 8 x NVIDIA RTX A6000 (48 GB). Calibrated budget parity with 8 x H100 `25 s/slot`: `90 s/slot` on A6000.

## Reference Baselines (12-target `dev` panel)

| Method | K | PPI cl% | SM cl% | Enzyme cl% | DNA cl% | Macro cl% (reward) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Paper `High` (dev archive) | 200 | 12.17% | 20.00% | 27.33% | 3.50% | **16.17%** | Author 200-attempt archive |
| Paper `Search` (dev archive) | 200 | 18.83% | 28.50% | 37.17% | 4.83% | **22.33%** | Author 200-attempt archive (17–47x High compute) |
| `v0_compiled_high` (`dev32_diag`) | 32 | 28.12% (33.3%p) | 32.29% (42.7%p) | 29.17% (34.4%p) | 4.17% (4.2%p) | **23.44%** | Compiled bf16 High (2.2–3.1x speedup over eager, 0 pre-oracle fails) |

## Ablations & Non-Oracle Scorer Benchmarks (`dev32_diag`, N=384 AF3 designs)

- **Ablation 3A (`nsteps=40` under `vf_tsr`)**: `0/240` pass — stiff `gt * tsr_ratio * dt` violates Euler stability.
- **Ablation 3B (Globular CATH Classes 1–3 conditioning)**:
  - SM: `C+A` 40.0% pass, `C+A+T` 36.7% pass, **18/23 (78%) brand-new Foldseek clusters**.
  - PPI: `C+A` 33.3% pass (= uncond), 100% distinct; `C+A+T` 10.0% (too tight -> use `C+A` only).
  - Enzyme: multi-res motif (`n_in_ctx >= 2`) conflicts (`0–5%` -> 0% CATH); single-res (`n_in_ctx <= 1`) thrives (`30–40%`, 100% new clusters).
- **Ablation 3C (`invfold` vs `partial_b65_l0` at `nsteps=30`)**: `partial_b65_l0` collapsed (`0/12` everywhere); `invfold` at `nsteps=30` regressed (`3/12` PD1, `2/12` M0157, `1/12` 7m5w). Ruled out short-step refinement.
- **Ablation 4 (`abl4`, 8-arm AF3 N=24 unranked)**:
  - `dna_hot_hb` (central DNA major-groove `C_HOT + C_HB` on `7n5u`): median AF3 `min_ipae` slashed to `3.21`, `ipae<=2.5: 8/24 (33%)`, `brmsd<=5: 5/24 (21%)`, `1/24` unranked pass.
  - `ppi_ode40_fast` (`nsteps=40` under `ode-tsr`): `0/24` -> RFD4 always requires `nsteps=60`.
  - `dna_ode60_k24_hot` (`tsr_k=24/6`): `0/24` (`ptm=24`) -> keep default `tsr_k=16/4`.
  - `ode-tsr` (`nsteps=60`) on PPI/Enzyme/SM underperformed `stochastic-tsr` -> keep `stochastic-tsr`.
- **Non-Oracle Scorers (LOTO / fixed-prior AUROC on 384 dev32 + 120 v1+v2 DNA designs)**:
  - PPI: decoupled `d1_b40_l0` + physics = **0.9084** AUROC (top-12% = 91.7%).
  - SM: decoupled `d1_b40_l0` + physics = **0.7531** AUROC (top-12% = 75.0%).
  - Enzyme: structure-adaptive (`n_in_ctx>=2`: `d75_mot_aa + c35_mot_aa + p30 + seq_nll`; `n_in_ctx<=1`: `p30_b_part + d75_b_part + d40`) = **0.74–0.85** AUROC across targets.
  - DNA (216 AF3 designs): `p30` (`cpx/dist_mae/tgt_b/b_part/seed_cpx`) + physics + `p30_bb_rmsd > 1.55` anti-spaghetti gate (NO `rg_norm` penalty — passing clamps have `rg_norm = 2.68–3.33`!) = **0.8095** raw AUROC and **0.7357** AUROC even among top-5% pre-filtered survivors.

## Full 12-Target `dev-20` Unified Search Progression (`90 s/slot` A6000 $\approx 25$ s/slot H100)

| Version | K | PPI cl% (pass%) | SM cl% (pass%) | Enzyme cl% (pass%) | DNA cl% (pass%) | Macro cl% (`reward`) | Published? | Key findings |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`v1_unified_search`** | 20 | 46.7% (50.0%) | 68.3% (81.7%) | 35.0% (40.0%) | 8.3% (8.3%) | **39.58%** (`0.3958`) | Prev | +16.1pp over High; `easy-cluster` lost 9 clusters on SM/PPI; unfolded hairballs stole DNA slot #0 |
| **`v2_unified_search`** | 20 | **51.7%** (51.7%) | 55.0% (73.3%) | 45.0% (50.0%) | 0.0% (0.0%) | **37.92%** (`0.3792`) | No | PPI +5pp (`31/31` distinct!), Enzyme +10pp (all 3 targets up!); SM Foldseek timed out at 55s -> `_fast_ca_tm_graph`; `rg_norm > 2.35` gate accidentally killed elongated DNA clamps |
| **`v3_unified_search`** | 20 | 45.0% (46.7%) | 61.7% (**83.3%**) | 45.0% (50.0%) | 6.7% (6.7%) | **39.58%** (`0.3958`) | No | Record SM pass (`BODIPY 19/20`, `biotin 16/20`, `retinal 15/20`) & DNA `33%` right-register (`brmsd<=5: 20/60`); `18s` Foldseek prefilter timed out & `max_keep=110` truncated `rfd3_pdl1` |
| **`v4_unified_search`** | 20 | 50.0% (50.0%) | 63.3% (81.7%) | 45.0% (50.0%) | 8.3% (8.3%) | **41.67%** (`0.4167`) | Prev | `30/30` PPI distinct, `retinal 14/14` distinct, `7m5w 4/20` (0 hairballs); `--threads 4` thrashed 4-CPU cgroup hitting `36s` `clu50` timeout on `BODIPY`/`biotin`/`M0630`/DNA |
| **`v5_unified_search`** | 20 | **50.0%** (50.0%) | **83.3%** (**83.3%**) | **53.3%** (**53.3%**) | **10.0%** (**10.0%**) | **49.17%** (`0.4917`) | **Yes (`submission/`)** | **ZERO Foldseek warnings, `118/118 = 100.0%` distinct passing clusters across all 12/12 targets!** SM `+20.0pp` (`BODIPY 19/20, biotin 17/20, retinal 14/20`), Enzyme `+8.3pp` (`M0097 13/20, M0157 6/20, M0630 13/20`), DNA `3/3` targets covered (`7m5w 4/20, 7n5u 1/20, 7rte 1/20`)! |

## Paper-Matched `K = 200` Validation (`dev-200`, `25 s/slot` on 3.5x slower A6000 — lower bound for H100 `25 s/slot`)

| Method | K | PPI cl% (pass%) | SM cl% (pass%) | Enzyme cl% (pass%) | DNA cl% (pass%) | Macro cl% (`reward`) | vs Paper `High` (16.17%) | vs Paper `Search` (22.33%) | Key `K=200` Diagnostics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Paper `High` (dev archive) | 200 | 12.17% | 20.00% | 27.33% | 3.50% | **16.17%** | `0.00 pp` | `-6.16 pp` | Author archive |
| Paper `Search` (dev archive) | 200 | 18.83% | 28.50% | 37.17% | 4.83% | **22.33%** | `+6.16 pp` | `0.00 pp` | Author archive (17–47x High compute) |
| **`v5_unified_search`** (`v5_dev200`, A6000 `25 s/slot`) | 200 | **19.50%** (28.7%) | **45.33%** (51.2%) | **33.67%** (41.8%) | **4.33%** (4.5%) | **25.71%** (`0.2571`) | **`+9.54 pp`** | **`+3.38 pp`** | Already beats Paper `Search` on 3.5x slower A6000 (`0` timeouts)! Bottlenecks exposed: (1) `clu50` timed out at `81-91s` on ALL 3 Enzymes & ALL 3 DNAs (losing 49 Enzyme passers to duplicates!); (2) PPI saturated folds (`SubCl = 59, 84, 105`, losing 55 passers!) + left `480-530s` unused; (3) SM `BODIPY 59.0%`, `biotin 43.0%`, `retinal 34.0%`, `biotin` lost 14 clusters from design->AF3 TM jitter (`0.45-0.49 -> >=0.50`) |
| **`v6_unified_search`** (`v6_dev200`, A6000 `25 s/slot`) | 200 | 19.50% (27.7%) | 41.17% (**56.2%!**) | **38.17%** (38.8%) | 2.83% (2.8%) | **25.42%** (`0.2542`) | `+9.25 pp` | `+3.09 pp` | **ZERO Foldseek warnings & ZERO timeouts across all 12 targets!** Massive wins: **Enzyme `+4.50 pp` (`M0097 42.5%->52.5%`, `M0630 37%->41%`, `98.3%` distinct, beats Paper Search!)**, **SM raw pass `+5.00 pp` (`51.2%->56.2%`, `biotin +8pp`, `retinal +6.5pp`!)**, **PPI Q1 `01_PD1 34%->50%`!** Two exact regressions diagnosed: (1) `max_ver_rounds=2` capped SM at `SubCl=130-148` with `300s` unused (`-4.2 pp`); (2) global `rho_hard=0.65` over-penalized rare-hit DNA clamps (`-1.5 pp`) & PPI Q2/Q3 (`4%, 0%`). Both fixed in `v7`! |
| **`v7_unified_search`** (`v7_dev200`, A6000 `25 s/slot`, **PUBLISHED**) | 200 | **21.00%** (29.5%) | **46.67%** (53.8%) | **38.33%** (39.3%) | **4.33%** (4.3%) | **27.58%** (`0.2758`) | **`+11.41 pp`** | **`+5.25 pp`** | **NEW K=200 RECORD ON ALL 4 TRACKS! ZERO warnings, ZERO timeouts!** `max_ver_rounds=6` + regime-adaptive `rho_hard` (`DNA 0.0, PPI 0.30, SM/Enz 0.55`) + dynamic PPI `C+A+T` + `gen_frac=0.87`. `M0097 52.5%`, `M0630 42.0%`, `rfd3_pdl1 27.5%`, `15_DerF7 23.0%`, `BODIPY 59.0%`, `biotin 48.0%`, `DNA 26/26 = 100%` distinct (`7m5w 5.5%, 7n5u 4.5%, 7rte 3.0%`)! |
| **`v8_unified_search`** (`v8_dev200`, A6000 `25 s/slot`) | 200 | 19.33% (26.0%) | **49.17%** (**59.2%!**) | **38.33%** (39.5%) | 3.67% (3.7%) | **27.62%** (`0.27625`) | **`+11.46 pp`** | **`+5.30 pp`** | **NEW ALL-TIME K=200 RECORD! SM shattered `49.17%` cl / `59.2%` pass (`retinal +7.0 pp -> 40.0%`, `biotin 48.5%`, `BODIPY 152/200 = 76%` pass!)**, Enzyme repeatable **`38.33%`**, `01_PD1 +2.5 pp -> 15.0%` (`MaxC 57->30`), `7n5u 5.5%`! Two clean fixes for `v9`: (1) `15_DerF7` (`l_max=377`) dropped `-5.5 pp` from removing `p75` cap -> gate full length at `l_max <= 304`; (2) `m_s4=950` hit 95s timeout on SM -> cap `m_s4=600` (~40s) so SM hits `SubCl 190+`! |
| **`v9_unified_search`** (`v9_dev200`, A6000 `25 s/slot`, **PUBLISHED**) | 200 | 20.67% (28.8%) | **48.83%** (50.5%; **`96.7%` dist!**) | **39.17%** (39.8%) | 4.00% (4.0%) | **28.17%** (`0.28167`) | **`+12.00 pp`** | **`+5.83 pp`** | **NEW ALL-TIME K=200 RECORD (`+5.83 pp` above Paper Search, `+12.00 pp` / 1.74x above Paper High)! ZERO timeouts, ZERO Foldseek warnings.** New records: `BODIPY 60.5%` (`121/128`, `SubCl=189`), `biotin 51.0%` (`102/103`, `SubCl=199`!), **`M0630 44.0%`** (`88/90`, Enzyme **`39.17%`** beats Paper Search by `+2.00 pp`!), `15_DerF7` restored to `22.5%` (`+5.0 pp` over v8), `rfd3_pdl1 26.0%`, `7m5w 5.0%`, `7n5u 4.0%`, `7rte 3.0%` (`24/24 = 100%` distinct). Verified all 7 holdouts + `monomer-short/long` + exit-64 + `_T_BOOT` strict wall-time tracking. |
| **`v10_unified_search`** (`v10_dev200`, A6000 `25 s/slot`) | 200 | **21.67%** (30.3%) | 47.83% (**52.5%**) | 35.33% (**40.3%**) | **4.83%** (**4.8%**) | 27.42% (`0.27417`) | `+11.25 pp` | `+5.08 pp` | **NEW ALL-TIME PPI (`21.67%`, `+2.84 pp` > Paper Search; `01_PD1` shattered `18.0%` `+4.5 pp`, `SubCl 69->98`!) AND DNA (`4.83%`, matches Paper Search on 3.5x slower A6000; `7m5w 8.0%` `16/200`!) RECORDS! ZERO timeouts, ZERO warnings.** SM raw pass jumped `+2.0 pp` (`biotin 59.5%`, `retinal 37.5%`), Enzyme raw pass hit record `40.3%`, BUT `noise=0.50` on Enzyme collapsed `SubCl` (`M0097 191->148`, `M0157 195->162`, `-3.84 pp` cl) and `biotin` `m_s4=600` timeout left `17` dup passers. Clean synthesis for `v11`: keep `v10` PPI + `v10` DNA + `v10` `SA_CRDSRC` motif fix, revert Enzyme to `v9` `medium/midpeak noise=1.0`, fix `m_s4=550/85s` + transitive `ver` + `occ>=4` cap! |
| **`v11_unified_search`** (`v11_dev200`, A6000 `25 s/slot`) | 200 | 20.67% (29.8%) | 44.50% (46.5%) | **39.83%** (**40.7%**) | 3.83% (3.8%) | 27.21% (`0.27208`) | `+11.04 pp` | `+4.88 pp` | **NEW ALL-TIME ENZYME (`39.83%`, `+2.66 pp` > Paper Search; `M0630` shattered `48.0%` `+4.0 pp`, `M0097 52.5%`, `SubCl 193–198`!) AND `01_PD1` (`19.5%`, `+6.0 pp` > v9!) RECORDS! ZERO timeouts, ZERO warnings.** Root cause of SM (`44.5%`) & `rfd3_pdl1` (`22.0%`) drop cleanly isolated: 1-hop transitive propagation in `ver_groups` chained non-transitive TM>=0.50 edges into fake cliques, discarding top passers on `biotin` (`119->93`) & `retinal` (`80->68`), while over-boosting DNA physics (`+1.7/+0.8`) diluted `p30+p30b`. Clean `v12` fix: remove transitive propagation, restore SM `rho_hard=0.55` & exact `v10` DNA weights/`gen_frac=0.75`, keep `m_s4=550/85s` + `v10` PPI + `v11` Enzyme (`39.83%`) + `v10` DNA (`4.83%`)! |
| **`v12_unified_search`** (`v12_dev200`, A6000 `25 s/slot`, **PUBLISHED**) | 200 | **23.50%** (31.3%) | 47.83% (50.5%) | **41.33%** (**42.3%**) | **5.00%** (5.0%) | **29.42%** (**`0.29417`**) | **`+13.25 pp`** | **`+7.08 pp`** | **NEW ALL-TIME MACRO RECORD (`29.42%`, `+1.25 pp` > v9, `+7.08 pp` > Paper Search `22.33%`!) AND BEATS PAPER SEARCH ON ALL 4 TRACKS SIMULTANEOUSLY ON A6000! ZERO timeouts, ZERO warnings!** New records on ALL 3 PPI (`01_PD1 20.0%`, `15_DerF7 23.5%`, `rfd3_pdl1 27.0%`), ALL 3 Enzyme (`M0097 53.5%`, `M0157 21.5%` 0 dups, `M0630 49.0%` 50% pass!), and DNA (`5.00%`: `7m5w 7.5%`, `7n5u 4.5%`, `7rte 3.0%` record!); SM `47.83%` (`BODIPY 58.5%`, `biotin 49.0%` 0 dups `SubCl=192`, `retinal 36.0%`). Published atomically to `submission/`. |
| **`v13_unified_search`** (`v13_dev200`, A6000 `25 s/slot`) | 200 | 21.17% (29.3%) | **51.83%** (**55.7%!**) | 38.83% (40.7%) | **5.17%** (5.2%) | 29.25% (`0.29250`) | `+13.08 pp` | `+6.92 pp` | **MASSIVE ALL-TIME SM (`51.83%` cl / `55.7%` pass, `+4.00 pp` > v12, `+23.33 pp` > Paper Search! `biotin 58.0%` `+9.0 pp`, `BODIPY 60.5%`, `retinal 37.0%`) & DNA (`5.17%` record; `7m5w 8.5%`, `7rte 3.5%`, `ipae<=1.5` up on ALL 3!) & `rfd3_pdl1` (`28.5%`, `SubCl=105`) & `M0157` (`22.0%`, 0 dups) RECORDS! ZERO timeouts, ZERO warnings.** Two clean regressions isolated: (1) `M0630` (`49.0->41.5%`) dropped purely on `ipae<1.5` (`52->45%`) because double-counting `mot_aa` + `mot_cwi` gave 50% weight to already-100%-passing motif RMSD; (2) `15_DerF7` (`23.5->18.0%`) & `01_PD1` (`20.0->17.0%`) — testing bb-only vs all-atom target + `15_DerF7` CATH mix in Ablation 7! Combined best of `v12` + `v13` already `>= 30.46%`! |
| **`v14_unified_search`** (`v14_dev200`, A6000 `25 s/slot`, Prev Pub) | 200 | **24.00%** (30.7%) | **52.33%** (**53.8%!**) | **40.00%** (41.5%) | **4.83%** (**4.8%**) | **30.29%** (**`0.30292`**) | **`+14.12 pp`** | **`+7.96 pp`** | **SHATTERED 30% BARRIER (`30.29%`, `+0.88 pp` > v12, `+7.96 pp` > Paper Search `22.33%`, `1.87x` Paper High `16.17%`) ON 3.5x SLOWER A6000! ZERO timeouts, ZERO Foldseek warnings!** NEW ALL-TIME RECORDS on **PPI (`24.00%`: `rfd3_pdl1 35.0%` `+8.0pp` > v12!)**, **SM (`52.33%`: `BODIPY 63.0%`, `biotin 54.0%` 0 dups, `retinal 40.0%`!)**, and **`M0097` (`55.5%` `+2.0pp` > v12!)**; `M0157 21.5%` (0 dups), `M0630 43.0%`; DNA `29/29 = 100%` distinct (`7m5w 8.0%, 7n5u 3.5%, 7rte 3.0%`, `0` skipped by `ValidateBatchInvariants`!). |
| **`v15_unified_search`** (`v15_dev200`, A6000 `25 s/slot`, Prev Pub) | 200 | 23.33% (**37.2%!**) | **56.67%** (**59.0%!**) | 38.33% (39.5%) | 4.83% (4.8%) | 30.79% (`0.30792`) | `+14.62 pp` | `+8.46 pp` | Mid-diffusion `step=20` pruning + FREE `x1_drift` + multi-ligand fix (`heme_b+NAD 5%->20%`): **ALL-TIME SM RECORD `56.67%` (`BODIPY 66.5%`, `biotin 55.0%`, `retinal 48.5%`)**, `M0157 24.5%` record, `7rte 4.0%` record, PPI raw pass `37.2%`. |
| **`v16_unified_search`** (`v16_dev200`, A6000 `25 s/slot`, Prev Pub) | 200 | 26.00% (35.0%) | 53.17% (56.8%) | 40.00% (40.0%, 0 dups) | 5.67% (5.7%, 0 dups) | 31.21% (`0.31208`) | `+15.04 pp` | `+8.88 pp` | Prev published (`01_PD1 25.5%`, `15_DerF7 21.0%`, `M0097 51.0%`, `M0630 46.5%`, `7m5w 8.5%`, `7n5u 5.5%`). |
| **`v17_unified_search`** (`v17_dev200`, A6000 `25 s/slot`) | 200 | **26.17%** (32.2%) | 51.17% (54.8%) | 38.50% (39.3%) | 5.33% (5.3%) | 30.29% (`0.30292`) | `+14.12 pp` | `+7.96 pp` | **4 NEW ALL-TIME RECORDS: PPI `26.17%` (`01_PD1 29.5%` `+4.0pp`! `dup=4, SubCl=131, AUC=0.775`), `M0157 25.0%` (`+2.5pp`), `7m5w 10.0%` (`20/200` cl, `+1.5pp`!), `retinal` bounced `+4.0pp` (`42->46%`)!** Diagnosed `m_s4=650` timeout & SM zero-decode/`+helix` hurting polar `biotin`. |
| **`v18_unified_search`** (`v18_dev200`, A6000 `25 s/slot`, **PUBLISHED**) | 200 | 25.83% (32.2%) | **55.33%** (**59.5%!**) | **40.83%** (**42.2%!**) | **6.33%** (**6.3%**, **0 dups!**) | **32.08%** (**`0.32083`**) | **`+15.92 pp`** | **`+9.75 pp`** | **SHATTERED 32% BARRIER (`32.08%`, `+0.88 pp` > v16, `+9.75 pp` > Paper Search `22.33%`, `1.984x` Paper High `16.17%`)! ZERO timeouts across all 12 targets (`4797–4949s/5000s`)!** **NEW ALL-TIME DNA RECORD `6.33%` (`38/38` distinct! `7m5w 10.5%` record `21/200`!, `7n5u 4.5%`, `7rte 4.0%` record!)**, **NEW ALL-TIME `biotin` RECORD `60.5%` (`121/200` cl, `62.5%` pass, `SubCl=193`, `+5.5pp` > v15 via Ablation 11 `C_RAS=BURIED` + `C_HB/C_HPHOB`!)**, **`BODIPY 63.0%`**, **`retinal 42.5%`**, **Enzyme `40.83%` (`M0097 49.5%` `53.5%` pass, `M0157 24.0%` `0 dups`, `M0630 49.0%` tied record `0 dups`!)**, **PPI `25.83%` (`01_PD1 28.0%`, `15_DerF7 19.0%`, `rfd3_pdl1 30.5%`)**! |
| **`v19_unified_search`** (`v19_dev200`, A6000 `25 s/slot`) | 200 | **26.00%** (**37.0%!**) | **55.83%** (**60.8%!**) | 40.33% (40.8%, **3 dups/600!**) | 5.50% (5.5%, **0 dups!**) | 31.92% (`0.31917`) | `+15.75 pp` | `+9.58 pp` | **ZERO timeouts (`4881–4966s/5000s`), 4 HUGE NEW PER-TARGET RECORDS!** **`BODIPY 67.5%` cl (`78.5%` pass!, `+4.5pp` > v18)**, **`retinal 51.5%` cl (`53.5%` pass!, `+9.0pp` > v18, 4 dups)**, **`rfd3_pdl1 32.0%` cl (`51.5%` pass!)**, **`M0097 52.0%` cl (`+2.5pp` > v18, `SubCl=196/200`, 2 dups, 0 clusters >=3!)**, **`M0630 SubCl=200/200` (100% distinct!)**, **`15_DerF7` Q1 `42->58%` (`28.5%` pass)**, **DNA Q1 `7m5w 10->16%`, `7rte 6->8%`**! Kept `v18` (`32.08%`) published while diagnosing exact 4 fixes for `v20`: (1) Polar SM `biotin` (`frac_NO=0.312`) dropped `60.5->48.5%` under lower `p_ras` + higher `if_hphob` -> polarity-adaptive SM (`frac_NO>=0.24` uses v18 polar recipe, `<0.24` uses v19 hydrophobic recipe -> projects `59.8%` SM!); (2) `BODIPY` star-decomp up to `sz<=15` peeled giant clusters 1 node/round (`22` dups) -> cap star-decomp/banning to `3<=|G|<=6`; (3) `15_DerF7` (`pad=352`) only had `264` unpruned pool (`21` dups) -> test `medium/midpeak` (150p) + `3->2` pruning; (4) DNA `step=20` keep v18 `-ca_loop` + v19 Stage-2 scorer! |

## Ablation 6A & 6B: `v13_unified_search` Evidence Base

- **Offline Residual Audit (`v10 + v11`, 4,800 AF3 evals)**:
  - **Hyperedge Cluster Bug**: `_add_group_edges(..., max_clique=60/100)` leaked members beyond `max_clique` on giant clusters (`01_PD1` `MaxC=37`, `2/37` pass; `occ >= 4` yielded `0/52` on `01_PD1`, `1/53` on `15_DerF7`, `0/35` on `rfd3_pdl1`). Replaced with exact $O(|G|)$ hyperedge group tracking (`occ>=3: 0.10x, occ>=4: 0.005x`).
  - **Zero-Cost Residual Biophysical Composites (ALL 12/12 targets positive)**: PPI `mean AUC = 0.784` (`n_atom_c_4p0 0.760`, `n_contacts_4p5A 0.740`, `n_iface_res 0.729`, `all-beta` suppression `6.9–9.1%` pass vs `25–47%`), DNA `mean AUC = 0.732` (`inter_hbonds_pair 0.671`, `-val_frac 0.655`, `if_n_asn_gln 0.610`, `-if_hphob 0.611`, `polar_frac 0.601`, `dna_n_bases_hit 0.593`), SM `mean AUC = 0.649` (`n_iface_res 0.596`, `n_unique_aa 0.578`, `if_hphob 0.570`), Enzyme (`M0157 0.632`: omitted `loop/helix/sheet` on `n_in_ctx > 1` + exact `SA_CWI` refold-vs-template `mot_cwi_aa_rmsd`).
- **Ablation 6A (RFD4 Scoring Audit on 2,400 AF3-labeled `v12`/`v10` designs)**:
  - **PPI All-Atom Target Conditioning (`keep_mask = (~coi_mask) & is_prot`)**: `v12` masked all target side chains (`orig_crd_on_tgt_sc = 0`); fixing all target atoms gave **`c35_tgt_b_rmsd` residual AUROC = `0.748` ALL (`0.716` Q1!)** (`01_PD1 0.748`, `15_DerF7 0.833`, `rfd3_pdl1 0.663`) + `d75` `0.690` (`0.631` Q1) at 5.4x lower cost than `p30`.
  - **SM**: `d75_dist_mae` (`0.676` ALL-3, `0.18 s/des`) + omitted `c35_dist_mae` (`0.666`), `c35_cpx_rmsd` (`0.646`), `c35_seed_cpx_rmsd` (`0.593`, Q1 `0.573`) beat 5.4x slower `p30` (`0.607`).
  - **DNA**: `c35_dist_mae` (`0.636` ALL / **`0.755` Q1**, `0.22 s/des`) + `d75_seed_cpx_rmsd` (`0.651` ALL / **`0.888` on `7rte`**, `0.18 s/des`) enable fast Stage 2A `c35+d75` on 100% of pool -> Stage 2B 4-seed `p30` on top survivors; `p00_denovo` ruled out (anti-correlated `0.345` on `7n5u`).
  - **Enzyme**: omitted `p30_bb_rmsd` (`0.576` ALL-3, `0.639` on `M0157`), `p30_seed_cpx_rmsd` (`0.560`), `p30_dist_mae` (`0.551`), `c35_dist_mae` (`0.546`, `0.601` on `M0630`).
- **Ablation 6B (Paired AF3+Foldseek Generation Screen, `N = 64`/arm)**:
  - **PPI `P_cat75 (10/15/75, Class 1+3)`** swept `P_v12 (15/45/40)` and `P_cat85 (05/10/85)`: **`28/128` clusters (`21.9%`, `+40.0%`!)** & `SubCl = 67` vs `P_v12` `20/128` (`15.6%`, `SubCl = 60`) and `P_cat85` `23/128` (`18.0%`). Adopted in `v13`.
  - **SM & Enzyme mixed-temp (`67% noise=1.00 + 33% noise=0.55`)**: regressed `SubCl` on `retinal` (`15->12` cl) and `M0097` (`21->12` cl); rejected (kept `100% noise=1.00` on SM & Enzyme).

## Ablation 7A & 7B + Unbiased Audits: `v14_unified_search` Evidence Base

- **Ablation 7A (PPI `bb_only` vs `all_atom` Target Conditioning, 600 AF3 designs across all 3 PPI targets)**:
  - Input-matched `bb_only` (`orig_crd`) beat `all_atom` target on ALL key metrics: `d40_tgt_b` (`0.718` vs `0.709`), `c35_b_part` (`0.694` vs `0.682`), `d75_tgt_b` (`0.690` vs `0.680`), eliminating a `-0.065` crash on `rfd3_pdl1`.
  - Unbiased full-pool PPI scorer audit (`01_PD1`, `rfd3_pdl1`, `15_DerF7`): `v14_ppi_clean` (`bb_only` target, balanced `d40+c35+d75` + `n_atom_c_4p0` + `hotspot_obedience` + `-loop`, NO `-0.85` all-beta hard penalty because `15_DerF7` all-beta passes `36.4%`) beat both `v12` and `v13` on `15_DerF7` (`AUC 0.802` vs `0.778`/`0.797`, Top64 `37.5%`) and `+0.02` AUC over `v12` on `01_PD1` (`0.851` vs `0.832`) & `rfd3_pdl1` (`0.796` vs `0.774`).
- **Ablation 7B (Paired AF3+Foldseek Generation Screen)**:
  - **PPI `15_DerF7` (`N=64`/arm)**: `P_v13_15_20_65` matched `P_v12_20_45_35` (`14/64 = 21.9%` pass, `12/64 = 18.8%` cl) with **`+5` higher `SubCl` (`45/64` vs `40/64`)**, decisively beating `P_mid_20_30_50` (`12/64` pass, `9/64` cl, `SubCl=37/64`). Kept `(0.15, 0.20, 0.65)` for `pad>=320` and `(0.10, 0.15, 0.75)` for `pad<320`.
  - **DNA 3-target conditioning (`N=192`/arm)**: `D_v13_75_hb55_s50` (`12/192 = 6.25%` unranked cl: `7m5w 6/64 = 9.4%`, `7n5u 4/64 = 6.2%`, `7rte 2/64 = 3.1%`) crushed `D_dense_90_hb80_s70` (`3/192 = 1.6%`) and `D_bothgr_90_hb75_s65` (`5/192 = 2.6%`).
- **Unbiased DNA Audit & Stage-2 `ValidateBatchInvariants` Bug Discovery**:
  - `build_design_validation_pipeline` includes `ValidateBatchInvariants`, which threw `bond_length > 2.0 A` on slightly stretched DNA `O3'--P` bonds (`2.13 A`) and minor Enzyme bond deviations, silently skipping `73` DNA designs (`45` on `7n5u`, including `17%` of passers!) and `35` Enzyme designs (`24` on `M0097`, `11` on `M0630`). Stripping `ValidateBatchInvariants` from Stage-2 `score_pipeline` (`_strip_invariant_checks`) recovered `100%` (`pool == scored` verified on all 4 tracks in `v14` smoke test).
  - DNA Stage 2 ordering: `p30` MUST run FIRST in Stage 2A (`0.825` on `7n5u` vs `c35+d75+phys = 0.433`), THEN `c35+d75` (`0.887` on `7rte`, `0.713` on `7m5w`) in Stage 2B, THEN `p30b` (2 extra seeds) in Stage 2C, with clean `v12` DNA H-bond/base-contact physics (`phys_v13_only` was `0.379` on `7n5u`).
- **Enzyme `M0630` & SM `retinal` Fixes**:
  - Enzyme `n_in_ctx > 1`: removed `mot_aa_rmsd` double-counting (kept single `SA_CWI` `mot_cwi_aa_rmsd` + restored ligand `b_part`/`cpx`/`dist_mae` weights + universal soft hinge `> 1.15 A` for `M0157`).
  - SM: increased `reserve_s` to `275s` and set `t2b_cap = 4*K` so Foldseek finishes all `ver` rounds (`SubCl 158 -> ~190`, eliminating `retinal`'s 10 duplicate passers).

## H100-Parity Deep-Pool Scaling & Ablation 8 (`v15` Evidence Base)

- **141-Target Benchmark Pipeline Audit (CPU)**: `141/141 = 100.0%` exact chemistry-inferred regime detection across all 4 Figure 2 datasets (`24/24` PPI, `77/77` SM, `37/37` Enzyme, `3/3` DNA; ZERO anomalies). Discovered `M0630_1j79` is the ONLY `n_in_ctx == 1` enzyme (`36/37` have `n_in_ctx in [2..7]`).
- **Unseen 12-Target Holdout Suite (`v14_holdout20`, `K=20`, `25 s/slot`, paired `native-high`, zero overlap on PPI/SM/Enzyme)**:
  - **`v14_unified_search` = `23.33%` macro clustered pass rate** vs **`native-high` = `12.92%`** (`14.58%` excluding 2 `native-high` PPI timeouts) — **1.6–1.8x better out-of-dev!**
  - Unseen PPI (`33_TrkA 40% vs 10%`, `30_SC2RBD 20%`, `12_Claudin1 10%`): `23.33%` vs `3.33%`/`10.00%`; Unseen SM (`Cu_ideal 65% vs 25%` 100% dist!, `apixaban 50% vs 40%`, `heme_b+NAD 5% vs 30%`): `40.00%` vs `31.67%`; Unseen Enzyme (`M0040 15% vs 0%`, `M0555 25% vs 25%`, `M0636 40% vs 15%`): `26.67%` vs `13.33%`; DNA (`7n5u 10% vs 5%`, `7m5w 0% vs 5%`, `7rte 0% vs 0%`): `3.33%` vs `3.33%`.
  - **Key Generalization Fix for `v15`**: Diagnosed `heme_b + NAD` (`n_lig_chains = 2, n_lig_atoms = 87`): `v14` nailed `heme_b` (`min_ipae = 1.06`) while neglecting `NAD` (`min_ipae = 3.69`) under `low/midpeak` + 85% CATH. Added pure-chemistry multi-ligand/macrocycle handling (`n_lig_chains >= 2 or n_lig_atoms >= 65` -> `medium/midpeak`, `(0.55, 0.30, 0.15)` CATH, `min_lig_chain_burial_4p5A`, and `{d40,c35,d75}_worst_chain_b_part`).
- **H100-Parity Scaling (`90 s/slot` A6000 $\approx 25$ s/slot H100, `K=20, wall=1800s`)**:
  - `01_PD1`: **`65.0%` (`13/20` cl, `100%` distinct)**, `pool=168 scored=168 ver_cl=20/168`, `1636s/1800s` (0 warnings).
  - `retinal_final_0`: **`70.0%` (`14/20` cl, `100%` distinct)**, `pool=400 scored=400 ver_cl=20/400`, `1609s/1800s` (0 warnings).
  - `7m5w`: **`10.0%` (`2/20` cl, `100%` distinct)**, `pool=264 scored=264 ver_cl=20/264`, `1674s/1800s` (0 warnings).
- **Ablation 8 (Mid-Diffusion Clean-State Pruning at `step = 20/60` & FREE `x1_drift -> step 59` Probe, `N = 64`/track)**:
  - **Mid-Diffusion `step = 20` Progressive Pruning (ZERO extra compile shapes, ZERO fold duplication, `SubCl/N` INCREASES on all tracks!)**:
    - **PPI (`01_PD1`, `s=20` cost `55.6%`)**: composite `contact_ms_binder + partner_burial_frac_4p5A + n_iface_res - loop - vel_15_20_dist_mae` achieves **`AUC = 0.889`**, **2-to-1 passing-cluster recall = `100.0%` (`6/6`)**, `SubCl/N: 50.0% -> 71.9%`, **NET `+29%` passing clusters/GPU-sec** (+`2.0x` richer Stage-2 pool!).
    - **Enzyme (`M0157`, `s=20` cost `30.0%`)**: composite `contact_ms_binder - loop - design_motif_allatom_rmsd - clash - vel_15_20_b_part` achieves **`AUC = 0.816`**, **2-to-1 passing-cluster recall = `87.5%` (`7/8`)** (`3->2`: `100.0%`!), `SubCl/N: 85.9% -> 87.5%`, **NET `+35%` passing clusters/GPU-sec** (+`2.0x` richer Stage-2 pool!).
    - **SM (`retinal`, `s=20` cost `29.2%`)**: non-helix composite `contact_ms_binder + n_iface_res - loop + inter_hbonds` achieves **`AUC = 0.781`**, **3-to-2 passing-cluster recall = `90.0%` (`18/20`)**, `SubCl/N: 67.2% -> 76.7%`, **NET `+17%` passing clusters/GPU-sec** (+`1.5x` richer Stage-2 pool!).
    - **DNA (`7n5u`, `s=20` cost `30.6%`)**: `-vel_15_20_tgt_b` (`0.719`), `-vel_15_20_b_part` (`0.711`), `+s20_n_iface_res` (`0.705`) strongly separate right-register `brmsd<=5 & ipae<=3` binders!
  - **FREE Trajectory-Convergence (`x1_drift -> step 59`, 0 extra neural passes)**:
    - SM `drift_40_59_tgt_b`: **`0.773` AUROC**, boosting `v14` **`0.8423 -> 0.8740 (+0.0317)`**!
    - Enzyme `drift_15_59_b_part`: **`0.715` AUROC**, boosting `v14` **`0.7576 -> 0.7758 (+0.0182)`**!
    - DNA `drift_15_59_tgt_b` (`0.756` on `brmsd<=5 & ipae<=3`) & `drift_55_59_tgt_b` (`0.695` on `min_ipae_coi`)!
    - PPI `drift_55_59_dist_mae`: **`0.653` AUROC**, boosting `v14` **`0.8869 -> 0.8929 (+0.0061)`**!

## Ablation 9 (`v16` Evidence Base, 7 GPUs, `1,216` AF3 Evals)

- **DNA Base-Specificity vs Phosphate-Sliding (`N = 192`/arm across `7m5w`, `7n5u`, `7rte`)**:
  - `D_v15_hb55_s50_n50`: `7/192` (`3.65%`) cl (`7m5w 3`, `7n5u 2`, `7rte 2`).
  - **`D_spec_hb65_s25_n50` (higher base-edge H-bond `0.65`, half nonspecific phosphate salt-bridge `0.25`)**: **`15/192` (`7.81%`) pass, `14/192` (`7.29%`) cl — 2.0x MORE UNRANKED CLUSTERS!** Tripled `7m5w` (`4.7% -> 12.5%`, `90.5` cl/hr) & `7n5u` (`3.1% -> 10.9%`, `68.2` cl/hr), while `7rte` (`0/64` at `p_salt=0.25` vs `2/64` at `0.50`) still benefits from `p_salt=0.50` -> adopt **55% `D_spec` + 25% `D_v15` + 20% unconditional** mixture in `v16`!
  - `D_cool_hb60_s35_n40` (`noise=0.40`): `8/192` (`4.17%`) cl -> keep `noise=0.50`.
  - Pooled `v13+v14` DNA top-200 (`N=1,200`) residual audit: `hbond_atom_pair_count_coi` (`0.694` ALL-3), `hbond_atom_count_coi` (`0.671` ALL-3), `-val_fraction` (`0.612` ALL-3) -> boosted in `v16` DNA scorer!
- **PPI Schedule (`N = 192`/arm across `01_PD1`, `15_DerF7`, `rfd3_pdl1`)**:
  - `P_med_midpk_150p` (`150p`, step-20 cost ONLY `30%`!): beat `P_med_front_180p` (`180p`, step-20 cost `56%`) on **BOTH `01_PD1` (`74.9` vs `41.6` cl/hr, `+80%`!) AND `rfd3_pdl1` (`160.7` vs `154.3` cl/hr)** (`mean 91.8 vs 79.7 cl/hr, +15.2%`), while `P_med_front_180p` won large `15_DerF7` (`43.1` vs `39.9` cl/hr, `13` vs `10` cl). Adopt **`medium/midpeak` for `pad < 320` + `medium/front_loaded` for `pad >= 320`**, switch PPI pruning `2->1 -> 3->2`, `gen_frac = 0.88`, `sel_rho = 0.42`, `+1.8 hotspot_obedience`!
- **`M0097_1ctt` Mid-Step Probe (`N = 64`, `pass = 26/64 = 40.6%`)**:
  - Confirmed ALL `v15` `s=20` & `drift_15_59` signs are positive (`90.0%` cl recall, `1.17x` net cl/GPU-s at `3->2`), and isolated `v15`'s `1.25x` vs `1.15x` throughput overhead to mid-step autoencoder decoding + CMS -> replaced with **zero-decode pure-CA `s=20` pruning** (`vel_15_20` + CA contacts + CA `P-SEA` loop fraction in `< 0.05s`) on Enzyme & DNA, plus `-num_ss_elements_coi` (`0.553` ALL-3 residual in `v14`)!

## Ablation 10 / 10B & Zero-Decode SM/PPI Benchmark (`v17` Evidence Base, 7 GPUs, `2,352` AF3 Evals)

- **Ablation 10 / 10B (Stage 2.5 Backbone-Preserving Sequence/Sidechain Refinement across 7 Targets / All 4 Tracks)**:
  - `inv_bb_crd` & `part_bb80` (`nsteps=20`) failed (`0–3/48` pass), whereas official RFD4 `resample_target_backbone=True` (`ca_rmsd = 0.00 A`, exact cluster preservation) rescued `+30/81` failing parents (`01_PD1 15->21cl`, `15_DerF7 13->17cl`, `biotin 15->19cl`, `M0630 15->20cl`, `M0157 11->16cl`, `7n5u 5->9cl`) even under `nsteps=20` (`clash=7.3%`).
  - Proper compiled `nsteps=60` (`Ablation 10B`, `clash = 0.0000`, `hf = 0`, `1.44–4.62 s/des`) verified real selection lifts on `retinal` (`+3 cl`), `M0630` (`+2 cl`), and `7n5u` (`+1 cl`), yet pooled bottom-50% selection netted only `+2 cl` (`74->76`) across 6 targets because within-backbone RFD4 discrimination caps at `~61%` (`-d75_dist_mae 61.5%`, `+cms 61.5%`, `+hb_pair 61.7%`, `-p30_mot_cwi 69.4%` vs leaky `t_lat=0.35` `-c35_mot_cwi 41.7%`!). Conclusion: do NOT burn 15% of generation time on same-backbone resampling; DO downweight leaky `c35_mot_cwi` (`-1.0 -> -0.5`) and boost clean `p30_mot_cwi` (`-1.5`) + `d75_mot_cwi` (`-1.2`) + `design_prot_motif_allatom_rmsd` (`-0.9`, `0.62` residual AUC on `M0157`)!
- **Universal Zero-Decode Pure-CA `step=20` Pruning Benchmark (SM & PPI)**:
  - Compiled superbatch benchmark proved decoded `step=20` (`sample_formatting + CMS + add_hydrogens`) wasted **`20.5s/superbatch` (`14.2%` of total SM generation: `1.340x -> 1.149x`!)** on `retinal` and **`20.2s/superbatch` (`8.5%` on PPI: `1.235x -> 1.130x`!)** on `01_PD1`!
  - On unbiased `ablation8` sets, pure-CA composite (`ca_n_iface_res + ca_part_burial_7A - ca_loop_fraction - ca_num_ss_elements`) achieved **`AUC = 0.795` on SM** (beating decoded `0.781`!) and **`AUC = 0.832` on PPI** (+ `ca_hotspot_obedience` in `0.1 ms`!). Adopted across ALL 4 tracks in `v17`!
- **Unseen 12-Target Holdout + `v15`/`v16` Residual Audits**:
  - `-num_ss_elements_coi` validated across ALL 4 tracks (`Cu_ideal 0.73`, `apixaban 0.69`, `12_Claudin1 0.81`, `33_TrkA 0.64`, `M0040 0.71`, `M0555 0.74`, `7m5w/7n5u/7rte 0.54/0.58/0.78`!).
  - Single-ligand SM `-binder_len` validated **5/5** (`Cu_ideal 0.71`, `apixaban 0.67`, `BODIPY/biotin/retinal 0.53–0.58`).
  - DNA `-sheet_fraction_coi` (`2.3x` higher pass at `sheet == 0`, `0.60/0.57/0.54` in `v16`), `+helix_fraction_coi` (`0.56/0.57/0.54`), `-loop_fraction_coi` (`0.52/0.55/0.61`), plus Class `1+3` DNA CATH (`ca_codes_ab`) and balanced H-bonds (`+1.6/+0.5`).

## Ablation 11 (`v18` Evidence Base, 7 GPUs, `1,344` AF3 Evals)

- **Untapped Trained RFD4 Atom-Level Conditioning Heads (`C_RAS = RasaEnum.BURIED`, `C_HB`, `C_HPHOB`) — MASSIVE ZERO-COST SMALL-MOLECULE BREAKTHROUGH**:
  - **`biotin_final_0` (Polar SM)**: `base 20/64 (31.2% cl, 39.1% pass, SubCl=39)` -> **`ras_buried 24/64 (37.5% cl, 48.4% pass, SubCl=44, +20% cl!)`**, **`ras_hb_pol 22/64 (34.4% cl, 53.1% pass! +14.0 pp!)`**.
  - **`retinal_final_0` (Hydrophobic SM)**: `base 13/64 (20.3% cl, 35.9% pass, SubCl=40)` -> **`ras_buried 17/64 (26.6% cl, 43.8% pass, +31% cl!)`**, **`ras_hb_pol 21/64 (32.8% cl, 46.9% pass, SubCl=42, +62% cl!!)`**.
  - **Pooled Single-Ligand SM (`N=128`/arm)**: `base 33/128 (25.8% cl)` -> `ras_buried 41/128 (32.0% cl, +24.2%)` -> **`ras_hb_pol 43/128 (33.6% cl, +30.3%!)`**! Adopted **`45% ras_buried + 40% ras_hb_pol + 15% base`** mixture in `v18`!
  - **`heme_b + NAD` (Unseen Dual-Cofactor SM)**: `base 9/64 (14.1% cl, SubCl=36)` -> **`ras_buried 10/64 (15.6% cl, SubCl=47! +31% more distinct folds!)`** (`ras_hb_pol` `6/64`) -> adopted **`60% ras_buried + 40% base`** for multi-ligand/macrocycle SM!
  - **Enzyme (`M0097`, `M0157`)**: `C_RAS=BURIED` crashed `M0157` (`13/64 -> 1/64`) by pushing scaffold atoms onto the 7-residue catalytic motif -> strictly DO NOT inject `C_RAS` on Enzyme!
  - **DNA (`7n5u`, `7rte`)**: `D_v17_mix` (`55% D_spec + 25% D_v15 + 20% uncond`, Class `1+3` CATH) won (`7/128 = 5.47%` unranked cl, including `4/64 = 6.2%` on `7rte`!) vs `D_spec_ras` (`6/128`) and `D_spec2_hi` (`4/128`) -> kept exact `D_v17_mix` in `v18`!

## Unseen SM Holdout Verification (`v18_holdout_sm`) & Ablation 12 (`v19` Evidence Base, `1,344` AF3 Evals)

- **Unseen 4-Target SM Holdout (`v18_unified_search`, `K=20, 25 s/slot`, `SubCl=20/20` on ALL 4!)**:
  - **`Cu_ideal`** (single metal ion): **`80%` (`16/20` cl)** vs `v14 65%` & `native-high 25%`!
  - **`apixaban_final_0`** (unseen FDA drug): **`85%` (`17/20` cl)** vs `v14 50%` (`+35 pp`!) & `native-high 40%`!
  - **`heme_b + NAD`** (unseen dual cofactor): **`25%` (`5/20` cl)** vs `v14 5%` (`5x`!) & `v15 20%`!
  - **`vitamin_b12_final_0`** (unseen 91-atom macrocycle): **`25%` (`5/20` cl)**!
  - **3-target unseen SM holdout average jumped `native-high 31.7% -> v14 40.0% -> v18 63.33%` (`+23.33 pp` out-of-dev gain!)**; 4-target average **`53.75%` (`65.1` cl/hr)**!
- **Ablation 12 (PPI Hotspot Conditioning, Enzyme Light CATH, DNA Hydrophobic `C7`, 7 GPUs, `N=64`/arm)**:
  - **Sparse-Hotspot PPI Breakthrough (`15_DerF7`, `n_hot_res=1`)**: `ppi_base 12/64 (18.8% cl, SubCl=36)` -> **`hot_ras 19/64 (29.7% cl, +58% clusters!, SubCl=46 +10!)`** (`hot_ras_chem 12/64`), while `rfd3_pdl1 (n_hot_res=3)` tied `20/64` (`SubCl 31->35`) and dense `01_PD1 (n_hot_res=4)` dropped (`13->8/64`). Census shows **8/24 PPI targets (33%!) have `n_hot_res in {1, 2}`** — validating on 3 unseen sparse-hotspot PPI targets in Ablation 13!
  - **Ruled out cleanly**: Class `1+3` `C+A` CATH on `n_in_ctx > 1` Enzymes (`M0097 25->13/19`, `M0157 9->3`); `C_HPHOB` on DNA (`D_v18_mix 7/128` vs `D_hphob_c7 1/128` & `D_wide_hphob 1/128`).





## Ablation 13 & `v18_dev200` Deep Residual + Foldseek Hub-Collapse Audit (`v19` Evidence Base)

- **Ablation 13 (`research/ablation13_v19_levers.py`, 7 GPUs, `N=64`/arm, `1,344` AF3 Evals, all `rc=0`)**:
  - **UNSEEN Sparse-Hotspot PPI Validation (`1 <= n_hot_res <= 2`, 8/24 PPI targets = 33%!) — 3/3 NONZERO TARGETS CRUSHED BY `hot_ras100`**:
    - `15_DerF7` (`n_hot=1`, Abl 12): `ppi_base 12/64 (18.8%)` -> **`hot_ras 19/64 (29.7%, +58%, SubCl 36->46)`**.
    - **`18_DerF21`** (`n_hot=1`, UNSEEN): `ppi_base 7/64 (10.9%)` -> **`hot_ras100 12/64 (18.8%, +71%!, SubCl 49->50, 69.9 vs 41.1 cl/hr)`** (`hot_ras50mix 5/64`).
    - **`23_BetV1`** (`n_hot=2`, UNSEEN): `ppi_base 3/64 (4.7%)` -> **`hot_ras100 5/64 (7.8%, +67%!)`** (`hot_ras50mix 4/64`).
    - `28_HER2_AAV` (`n_hot=2`, UNSEEN ultra-hard): `0/64` all arms.
    - **Pooled 3 nonzero sparse-hotspot PPI targets (`N=192`/arm)**: `ppi_base 22/192 (11.46%)` -> **`hot_ras100 36/192 (18.75%, +63.6% passing clusters at ZERO extra GPU time!)`**! Adopted `90%` `C_RAS=BURIED (p_atom=0.80)` for `1<=n_hot<=2` and `30%` for `n_hot==3` (`SubCl +13%` on `rfd3_pdl1`), `0%` for dense `n_hot>=4`.
  - **Small-Molecule `C_RAS` + `CATH` Optimization (`BODIPY`, `retinal`)**:
    - `sm_v18` (`45/40/15`, CATH `15/35/50`, `p_ras=0.75`): `BODIPY 35/64 pass / 20 cl (SubCl=36)`, `retinal 28/64 pass / 22 cl (SubCl=41)` -> pooled `63/128 (49.2%) pass, 42/128 (32.8%) cl`.
    - `sm_cat60` (`35/35/30`, CATH `10/30/60`, `p_ras=0.75`): `BODIPY 38 pass / 25 cl (SubCl=42)`, `retinal 20 pass / 15 cl (SubCl=44)` -> pooled `58/128 pass, 40/128 cl, SubCl=86`.
    - **`sm_soft_ras` (`40/40/20`, CATH `10/30/60`, `p_ras=0.55`)**: **`BODIPY 38 pass (59.4%) / 27 cl (42.2%, +35%!, SubCl=44, 469.2 cl/hr)`**, **`retinal 31 pass (48.4%, #1!) / 17 cl`** -> **pooled #1 `69/128 (53.9%, +4.7 pp!) pass, 44/128 (34.4%) cl`**! Adopted `40/40/20` + `CATH (10/30/60)` + dynamic pocket depth `p_ras ~ U(0.50, 0.72)` in `v19`.
  - **Enzyme Schedule/Temp (`M0097`, `M0157`)**:
    - **`enz_med_n100` (`medium/midpeak, noise=1.00`)** won pooled clusters **`33/128` (`M0097 19, M0157 14`, `SubCl=98`)** vs `enz_med_n085` (`30/128`: `M0097 22 / SubCl 39`, `M0157 8`) and `enz_low_n100` (`23/128`: `M0097 16`, `M0157 7`) -> keep `medium/midpeak, noise=1.00`.
- **Foldseek Greedy-Set-Cover "Poison Bridge-Hub" & Unclustered-Tail Breakthrough (`v19` `diversity.py`)**:
  - Diagnosed why `v18_dev200` lost `67` passing designs to Foldseek duplicates (`biotin sz=6 rep=slot-199(pass=0)` swallowed 4 distinct top passers `[1, 3, 13, 55]`; `retinal` late hubs `slot-145/185/187/198` swallowed 7 passing clusters; `BODIPY` & `retinal` candidates `550..863` had ZERO edges because `clu50_s25` was skipped whenever `clu50_s4` ran!).
  - Live Foldseek proof: removing **1 single failing hub `slot-199`** on `biotin` jumped **`121 -> 124` (+3 passing clusters before even replacing the slot!)**; removing 7 late hubs on `retinal` jumped **`85 -> 87` (+2 before replacing!)**.
  - Implemented 4-part exact fix in `v19/diversity.py`: (1) ALWAYS run fast `clu50_s25` (`~7s` on `m=864`) on 100% of `m` PLUS `clu50_s4` on top `550`; (2) Step-1 star-edge decomposition for low-ranked bridge reps (`3<=|G|<=15`, `rep not in top-2`, `p[rep]<=0.92*p_best`); (3) `-c 0.65` in `exh`; (4) Step-3 Poison Bridge-Hub Banning (`banned.add(rep)` when `n_distinct_verified >= 0.75*K`) + always re-select on final `ver` round + `sel_rho=0.72` on SM/Enzyme! Unit-tested on real `biotin`: `has_199=False`, `has_1_3_13_55=[True, True, True, True]`, `ver_cl=179/180`!
- **`v18_dev200` + Unseen Holdout (`v18_holdout_sm`, `v14_holdout20`) Residual Audit (`v19` `scoring.py`)**:
  - **DNA (ALL-3 residual on top-200)**: `+inter_hbonds_pair (0.639)`, **`+dna_mg_contacts_4p5A (0.590)`**, **`+inter_saltbridge (0.579)`**, **`-asp_glu_frac (0.572)`**, removed over-pushed DNA `+helix/-loop/-n_sse` (ALL-3 inverted in `v18`), enabled zero-cost DNA `ca_hotspot_obedience` at `step=20`.
  - **Enzyme (6/6 dev + unseen `M0040/M0555/M0636`)**: boosted `+helix (0.582 dev / 0.691 unseen)`, `-sheet (0.427 / 0.284)`, `-loop (0.428 / 0.352)`.
  - **PPI (6/6 dev + unseen `12_Claudin1/30_SC2RBD/33_TrkA`)**: boosted `+helix/-sheet/-loop`, added `-0.30 gly_frac`, `+0.35 n_unique_aa`.
  - **SM**: chemistry-safe `+0.70 if_hphob` for organic ligands (`n_lig_atoms>=4`, `0.0` for metal ions like `Cu_ideal`), `-0.60 loop`, `gen_frac 0.84 -> 0.865` (converts `~150s` idle Stage-2 GPU time into `+48` more pruned SM candidates!), plus `NaN`-safe `cdist` filtering across all physics.

## Ablation 14 (`v20` Evidence Base, 7 GPUs, `N=64`/arm, `1,344` AF3 Evals, all `rc=0`)

- **DNA Schedule & Diversity (`7m5w`, `7n5u`) — HUGE `+50%` CLUSTERS & `+24%` DIVERSITY BREAKTHROUGH**:
  - `dna_v18` (`high/midpeak, noise=0.50, CATH 85/15/0`): `7m5w 0/64 (SubCl=48)`, `7n5u 4/64 (SubCl=44)` -> pooled `4/128 (3.12% cl), SubCl=92`.
  - `dna_med150` (`medium/midpeak 150p, noise=0.50`): `7m5w 3/64 (SubCl=51)`, `7n5u 0/64 (SubCl=53)` -> pooled `3/128 (2.34% cl), SubCl=104`.
  - **`dna_n060_c25` (`high/midpeak, noise=0.60, CATH 75/25/0`)**: **`7m5w 3/64 (SubCl=60!)`, `7n5u 3/64 (SubCl=54!)`** -> **pooled `6/128 (4.69% cl, +50%!)` & `SubCl=114 (+24%!)`**! Combined in `v20` with the `+0.105` AUROC `v19` DNA Stage-2 scorer (`7m5w +0.117, 7n5u +0.019, 7rte +0.179`) + clean `v18` DNA `step=20` pruning!
- **Pure-Chemistry Polar SM Validation (`lig_polar_frac = count(N,O)/n_heavy >= 0.24`, median `0.241` across all 77 SM targets — 3/3 UNANIMOUS!)**:
  - **`biotin_final_0` (`0.312`)**: `sm_v18_polar 23/64 (35.9% cl)` vs `sm_v19_soft 18/64` vs `sm_polar_cat60 14/64` (`+27.8%`!).
  - **Unseen `apixaban_final_0` (`0.265`)**: `sm_v18_polar 28/64 (43.8% cl, SubCl=44)` vs `sm_v19_soft 27/64 (SubCl=37)` (`sm_polar_cat60 30/64`).
  - **Unseen `caffeine_final_0` (`0.429`)**: `sm_v18_polar 11/64 (17.2% cl)` vs `sm_v19_soft 9/64` vs `sm_polar_cat60 10/64` (`+22.2%`!).
  - **Pooled 3 polar SM targets (`N=192`/arm)**: **`sm_v18_polar 62/192 (32.3% cl, 45.8% pass)`** vs `sm_v19_soft 54/192 (28.1%)` vs `sm_polar_cat60 54/192 (28.1%)` (**`+14.8%` clusters**)! Adopted exact polarity split at `lig_polar_frac >= 0.24` in `v20`!
- **PPI `pad >= 320` Schedule (`15_DerF7`) & Compact PPI Class `1+2+3` (`rfd3_pdl1`)**:
  - `15_DerF7` (`pad=352`): **`mid150_ras75` (`medium/midpeak` 150p, `75% hot_ras`)** measured **`18.1%` faster** (`12.93` vs `15.27 s/d`), higher raw pass (`23.4%` vs `21.9%`), higher `gen_cl/hr` (`52.2` vs `47.9`, `+9.0%`), AND unlocks `3->2` zero-decode pruning at `K=200` (`~420` screened vs `264`)!
  - `rfd3_pdl1` (`pad=240`): **`pdl1_all3` (all-3 CATH classes `1+2+3`, `10/15/75`)** beat Class `1+3` only (`17/64` vs `16/64`, **`SubCl 36` vs `30` = `+20%`**, `158.2` vs `148.4 cl/hr`)! Adopted all-3 CATH classes on compact PPI (`pad_len <= 256`) and Class `1+3` on `pad_len > 256`!
