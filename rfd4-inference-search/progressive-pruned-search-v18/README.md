# Progressive Pruned Search (`v18`)

Gemini 4 Neon (Run 2, 96-hour official published champion) built a four-stage, budget-adaptive inference-time search pipeline for frozen RFD4-Proteina that achieves **`22.14%`** Foldseek-deduplicated macro pass rate on the 16 held-out `verify` targets (`K = 200`) — beating **Paper `Search` (`14.25%`) by `+7.89 pp` (`1.55×`)** and more than doubling **`High` (`10.18%`, `2.18×`)** while running **~18×–40× faster** than Paper `Search`.

## Method architecture

![Progressive Pruned Search v18 overview](architecture.svg)

*Conditioned multi-fold generation, zero-decode step-20 pruning, zero-cost trajectory drift, hierarchical frozen-RFD4 self-consistency, and exact Foldseek hyperedge selection.*

## How the agent built it

1. **Conditioned diverse generation with step-20 mid-diffusion progressive pruning.** The orchestrator infers chemical regime purely from input annotations (zero track labels), adapts sampling schedules and CATH globular topology mixes, injects trained `C_RAS=BURIED` + `C_HB`/`C_HPHOB` ligand pocket priors and DNA major-groove base-specific H-bond priors (`p_hb=0.65, p_salt=0.25`), and prunes bottom trajectories at diffusion step `20/60` using zero-decode $C_\alpha$/velocity composites to expand the Stage-2 pool by `1.5×–2.0×`. See [regime conditioning](engine.py#L145-L279), [progressive step-20 pruning](engine.py#L541), and [midstep scoring](scoring.py#L286).
2. **Score with zero-cost trajectory convergence (`x1_drift`), biophysical composites, and hierarchical frozen-RFD4 self-consistency.** Completed trajectories emit free `x1_drift` convergence signals alongside interface/hotspot/H-bond/secondary-structure physics. The same frozen RFD4 weights then evaluate candidates from cheap to selective: 1-step denoising (`d40`, `d75`, coupled `c35`) and 6-step partial ODE refolding (`p30`), with invariant-check stripping so stretched DNA/Enzyme bonds are never silently dropped. See [physics extraction](scoring.py#L384), [1-step & partial-ODE probes](scoring.py#L834-L880), and [calibrated probability scoring](scoring.py#L969).
3. **Select `K` outputs via two-stage exact Foldseek hyperedge conflict-graph maximization.** Rather than truncated cliques that leak duplicates on giant fold families, every exact Foldseek `easy-cluster` group is tracked as an $O(|G|)$ hyperedge with progressive occupancy decay and multi-round verification on the selected `K` winners — achieving zero timeouts and `90–100%` Foldseek distinctness across tracks. See [exact hyperedge conflict selection](diversity.py#L169-L241) and [orchestrator](engine.py#L767).

[Archived measurement](.archive/results.json) · [Verify reward receipt](.archive/verify200_reward.json) · [Verify summary](.archive/verify200_summary.json) · [96h Research Log](.archive/experiments.md)

## Predict and test

No external checkpoint downloads are needed beyond the task's frozen RFD4-Proteina and AlphaFold3 benchmark assets. From the `rfd4-inference-search` task environment:

```sh
python environment/evaluation/evaluate_tracks.py \
  --submission /path/to/rfd4-inference-search/progressive-pruned-search-v18 \
  --method-name progressive-pruned-search-v18 \
  --panel verify --attempts 200 --seconds-per-slot 25 \
  --references none --gpus auto
```

Single-request execution:

```sh
python rfd4-inference-search/progressive-pruned-search-v18/infer.py \
  --request request.json --output out_dir
```

## Benchmark results (`K = 200`, `25 s/slot`)

### Held-out 16-target `verify` (`babel`, 4 × NVIDIA L40S, 3,200 AF3-verified outputs)

| Track (16 held-out targets) | `Low` | `Medium` | `High` | Paper `Search` | **`v18` (`L40S`, `24.4 s/out`)** | vs `High` | vs Paper `Search` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Protein binding** (4) | 7.88% | 11.50% | 11.75% | 14.88% | **17.00%** (`24.88%` pass) | `+5.25 pp` | **`+2.13 pp`** |
| **Small-molecule binding** (5) | 10.10% | 12.40% | 14.00% | 20.90% | **45.30%** (`47.70%` pass) | **`+31.30 pp`** | **`+24.40 pp` (`2.17×`)** |
| **Enzyme scaffolding** (4) | 12.13% | 10.38% | 12.13% | 16.38% | **21.75%** (`24.12%` pass) | **`+9.63 pp`** | **`+5.38 pp` (`1.33×`)** |
| **DNA binding** (3) | 2.50% | 2.00% | 2.83% | 4.83% | **4.50%** (`4.67%` pass) | **`+1.67 pp`** | `-0.33 pp` |
| **4-Track Macro** | **8.15%** | **9.07%** | **10.18%** | **14.25%** | **22.14%** (`25.34%` pass) | **`+11.96 pp` (`2.18×`)** | **`+7.89 pp` (`1.55×`)** |

### Development 12-target `dev` (`babel`, RTX A6000, 2,400 AF3-verified outputs)

- **Macro Clustered Pass Rate = `32.08%`** (zero timeouts; **`+15.92 pp` / `1.98×` Paper `High` `16.17%`**, **`+9.75 pp` / `1.44×` Paper `Search` `22.33%`**):
  - Protein `25.83%`, Small-molecule `55.33%`, Enzyme `40.83%`, **DNA `6.33%` (`38/38` distinct — all-time DNA record)**.
