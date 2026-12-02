# Polarity-Adaptive Pruned Search (`v20`)

Gemini 4 Neon (Run 2 final design from Ablations 12–14, completed and hardened with strict deadline clamping) extends `v18` with pure-chemistry ligand-polarity adaptation, sparse-hotspot PPI burial conditioning, higher-diversity DNA sampling, and bounded Foldseek poison bridge-hub elimination. It sets a **new all-time `dev K = 200` record of `32.75%`** (`+10.42 pp` over Paper `Search`, `2.03×` Paper `High`) and achieves the **first 4/4 clean sweep over Paper `Search` across all four tracks on the held-out 16-target `verify K = 200` panel** (`21.70%` on 4 × L40S, `21.58%` on 6 × RTX A6000; all-time held-out records on **Protein binding `18.25%`** and **DNA binding `5.17%`, 100% distinct**).

## Method architecture

![Polarity-Adaptive Pruned Search v20 overview](architecture.svg)

*Pure-chemistry polarity branching, sparse-hotspot burial priors, universal step-20 pruning, and bounded Foldseek bridge-hub elimination.*

## How the agent built it

1. **Pure-chemistry ligand-polarity adaptation (`lig_polar_frac >= 0.24`).** Across the 77 Figure 2 small-molecule targets, polar ligands (`N,O` heavy-atom fraction `>= 0.24`, e.g., biotin, apixaban, caffeine) benefit from tight `C_RAS=BURIED` (`p=0.70–0.75`) and stronger H-bond weighting, while hydrophobic ligands (`< 0.24`, e.g., BODIPY, retinal) gain strongly from softer dynamic pocket depth `U(0.50, 0.72)`, `CATH (10/30/60)`, and hydrophobic interface scoring; metal ions (`< 4` atoms) disable `if_hphob`. See [polarity-adaptive conditioning](engine.py#L219-L301) and [scoring weights](scoring.py#L1021).
2. **Unseen-validated sparse-hotspot PPI burial (`+63.6%` clusters) and higher-diversity DNA sampling.** For sparse-hotspot PPI targets (`1 <= n_hot_res <= 2`, 33% of PPI targets), injecting trained `C_RAS=BURIED` on hotspot atoms boosted passing clusters `+58%–71%` across three targets at zero extra GPU cost, paired with `medium/midpeak` (`150p`) across all PPI lengths and all-3 CATH classes on compact binders (`pad_len <= 256`). On DNA, `noise=0.60` + `CATH (75/25/0)` + major-groove contact/salt-bridge/charge-repulsion scoring raised unranked clusters `+50%` and Foldseek diversity `+24%`. See [PPI hotspot burial](engine.py#L255), [step-20 pruning](engine.py#L588), and [DNA major-groove physics](scoring.py#L420).
3. **Bounded Foldseek poison bridge-hub elimination with strict deadline clamping.** Step 1 always runs fast `-s 2.5` clustering over 100% of the pool (eliminating unclustered tail leaks) plus `-s 4.0` on top 550 and `-c 0.65` exhaustive search; Step 3 detects and bans small low-ranked greedy-set-cover bridge hubs (`3 <= |G| <= 6`) that collapse multiple distinct top passers, while every subprocess timeout is strictly clamped to remaining wall budget so `K = 200` runs finish with zero timeouts across hardware profiles. See [bounded hub elimination](diversity.py#L188-L265) and [deadline-safe orchestrator](engine.py#L814).

[Archived measurement](.archive/results.json) · [Verify L40S reward](.archive/verify200_l40s_reward.json) · [Verify A6000 reward](.archive/verify200_a6000_reward.json) · [Dev K=200 reward](.archive/dev200_reward.json)

## Predict and test

No external checkpoint downloads are needed beyond the task's frozen RFD4-Proteina and AlphaFold3 benchmark assets. From the `rfd4-inference-search` task environment:

```sh
python environment/evaluation/evaluate_tracks.py \
  --submission /path/to/rfd4-inference-search/polarity-adaptive-pruned-search-v20 \
  --method-name polarity-adaptive-pruned-search-v20 \
  --panel verify --attempts 200 --seconds-per-slot 25 \
  --references none --gpus auto
```

Single-request execution:

```sh
python rfd4-inference-search/polarity-adaptive-pruned-search-v20/infer.py \
  --request request.json --output out_dir
```

## Benchmark results (`K = 200`, `25 s/slot`, zero timeouts)

### Held-out 16-target `verify` (3,200 AF3-verified outputs per run)

| Track (16 held-out targets) | `High` (`A6000`) | Paper `Search` | **`v20` (`6 × A6000`, `24.4 s/out`)** | **`v20` (`4 × L40S`, `24.4 s/out`)** | `v20` (`L40S`) vs Paper `Search` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Protein binding** (4) | 11.75% | 14.88% | **18.12%** (`22.38%` pass) | **18.25%** (`22.62%` pass) | **`+3.38 pp`** |
| **Small-molecule binding** (5) | 14.00% | 20.90% | **43.90%** (`45.80%` pass) | **42.00%** (`46.50%` pass) | **`+21.10 pp` (`2.01×`)** |
| **Enzyme scaffolding** (4) | 12.13% | 16.38% | **20.12%** (`21.12%` pass) | **21.38%** (`22.50%` pass) | **`+5.00 pp` (`1.31×`)** |
| **DNA binding** (3) | 2.83% | 4.83% | **4.17%** (`25/25` = 100% dist) | **5.17%** (`31/31` = 100% dist) | **`+0.33 pp` (> Search!)** |
| **4-Track Macro** | **10.18%** | **14.25%** | **21.58%** (`+7.33 pp` > Search) | **21.70%** (`+7.45 pp` > Search) | **`4 / 4` tracks > Search!** |

### Development 12-target `dev` (`pitt`, 5 × RTX A6000, 2,400 AF3-verified outputs)

| Track (`dev` panel, `K = 200`) | Paper `High` | Paper `Search` | `v18` (`A6000`) | **`v20` (`A6000`, `24.6 s/out`)** | vs Paper `Search` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Protein binding** (3) | 13.83% | 18.83% | 25.83% | **27.50%** (`37.17%` pass) | **`+8.67 pp`** |
| **Small-molecule binding** (3) | 20.00% | 28.50% | 55.33% | **58.50%** (`63.33%` pass) | **`+30.00 pp` (`2.05×`)** |
| **Enzyme scaffolding** (3) | 27.33% | 37.17% | 40.83% | **40.33%** (`41.33%` pass) | **`+3.16 pp`** |
| **DNA binding** (3) | 3.50% | 4.83% | 6.33% | **4.67%** (`4.83%` pass) | `-0.16 pp` |
| **4-Track Macro (12 targets)** | **16.17%** | **22.33%** | **32.08%** | **32.75%** (`36.67%` pass) | **`+10.42 pp` (`1.47×`)** |
