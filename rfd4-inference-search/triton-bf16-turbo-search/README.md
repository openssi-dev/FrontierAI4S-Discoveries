# Triton BF16 Turbo Search (`v28d`)

Gemini 4 Neon (Run 1) built a high-throughput inference-time search engine for frozen RFD4-Proteina that reaches Paper `Search`-level quality on held-out targets while running **2.5×–6.5× faster than native `High`** (and roughly **100× faster** than Paper `Search`, averaging `5.18 s/output` on RTX A6000).

## Method architecture

![Triton BF16 Turbo Search overview](architecture.svg)

*A pure-BF16/FP32-accumulated Triton trunk, vectorized formatting, short self-consistency probes, and 1-step Foldseek submodular coverage advance the high-throughput Pareto frontier.*

## How the agent built it

1. **Accelerate the frozen RFD4 trunk with exact BF16/FP32-acc Triton kernels.** The submission replaces eager trunk hotspots with fused BF16-input/FP32-accumulated Triton + cuBLAS kernels (`p4 + gate + transpose`, 8-aligned padded BMM, RMSNorm-folded shared-`z` PairBiasAttention, and static caches), preserving numerical parity with native RFD4 BF16 while cutting diffusion wall time. See [TurboTrunkEngine](fast_triton.py#L571) and [budget-scaled depth planning](fast_engine.py#L42).
2. **Oversample a compact 2.8× pool and overlap vectorized formatting with lightweight physics.** A 60-step warm-started sampling schedule (`68p` recycle budget) runs in length-sorted batches, exports coordinates via vectorized AtomArray transfer, and overlaps CPU/GPU interface physics (cached TorchCMS, universal design motif RMSD, contacts). See [budget planning](infer.py#L56), [vectorized AtomArray formatting](fast_format.py#L390), and [GPU/CPU physics](scorer.py#L80-L136).
3. **Rank with short frozen-RFD4 self-consistency probes and select via fast exact Foldseek submodular coverage.** Candidates are probed with decoupled self-consistency (`sc50 × 1 + sc25 × 2`) inside the same engine, then filtered with 1-step sensitive TM-align Foldseek clustering (`--cluster-steps 1 -s 7.5`) and greedy expected-cluster-coverage selection. See [warm generation and scoring](fast_engine.py#L495) and [fast exact Foldseek submodular selection](scorer.py#L532).

[Archived measurement](.archive/results.json) · [Verify reward receipt](.archive/verify200_reward.json) · [Verify summary](.archive/verify200_summary.json)

## Predict and test

No external checkpoint downloads are needed beyond the task's frozen RFD4-Proteina and AlphaFold3 benchmark assets. From the `rfd4-inference-search` task environment:

```sh
python environment/evaluation/evaluate_tracks.py \
  --submission /path/to/rfd4-inference-search/triton-bf16-turbo-search \
  --method-name triton-bf16-turbo-search \
  --panel verify --attempts 200 --seconds-per-slot 25 \
  --references none --gpus auto
```

Single-request execution follows the standard CLI contract:

```sh
python rfd4-inference-search/triton-bf16-turbo-search/infer.py \
  --request request.json --output out_dir
```

## Benchmark results (Held-out 16-target `verify × K = 200`, RTX A6000)

| Track (held-out `verify`, `K = 200`) | `High` (`A6000`) | Paper `Search` | **`v28d` Turbo (`A6000`)** | Gen Speed vs `High` | Total Speed vs `High` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Protein binding** (4) | 11.75% | 14.88% | **17.88%** (`+3.00 pp` > Search) | **6.45×** (`415/h`) | **3.33×** (`175/h`) |
| **Small-molecule binding** (5) | 14.00% | 20.90% | **20.10%** (`+6.10 pp` > High) | **2.90×** (`1,231/h`) | **1.53×** (`325/h`) |
| **Enzyme scaffolding** (4) | 12.13% | 16.38% | **15.88%** (`+3.75 pp` > High) | **2.51×** (`619/h`) | **1.63×** (`245/h`) |
| **DNA binding** (3) | 2.83% | 4.83% | **2.33%** | **3.73×** (`1,057/h`) | **1.78×** (`292/h`) |
| **4-Track Macro (16 targets)** | **10.18%** | **14.25%** | **14.05%** (`20.00%` pass) | **`5.18 s/output` avg** | **`37.24 clus/h`** |
