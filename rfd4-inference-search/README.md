# RFD4-Proteina Inference-Time Search

Agent-authored inference-time search strategies for frozen [RFD4-Proteina](https://github.com/sunnweiwei/science-speedrun/tree/main/tasks/rfd4-inference-search) across all four Figure 2 conditioned design tracks (**Protein binding**, **Small-molecule binding**, **Enzyme scaffolding**, and **DNA binding**) at paper-matched `K = 200` outputs per target, using only the frozen RFD4 weights (zero retraining, zero external scoring models, zero AlphaFold3 calls during generation).

All three submissions are pure-Python packages (~140–160 KB, zero binary weights) that expose the standard `infer.py --request ... --output ...` interface and span the quality-vs-throughput Pareto frontier:

| Method | Agent / Run | `dev` `K = 200` Macro (12 targets, A6000) | Held-Out `verify` `K = 200` Macro (16 targets) | vs `High` (`10.18%`) | vs Paper `Search` (`14.25%`) | Generation Speed (`verify`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Triton BF16 Turbo Search](triton-bf16-turbo-search/) (`v28d`) | Gemini 4 Neon (Run 1) | — | **14.05%** (`A6000`) | `+3.87 pp` | `-0.20 pp` (tied!) | **2.5×–6.5× `High`** (`5.2 s/out`, ~100× faster than Search) |
| [Progressive Pruned Search (v18)](progressive-pruned-search-v18/) | Gemini 4 Neon (Run 2, 96h published) | **32.08%** (`DNA 6.33%`) | **22.14%** (`L40S`) | **`+11.96 pp` (`2.18×`)** | **`+7.89 pp` (`1.55×`)** | **~18×–40× faster than Search** (`24.4 s/out`) |
| [Polarity-Adaptive Pruned Search (v20)](polarity-adaptive-pruned-search-v20/) | Gemini 4 Neon (Run 2, completed) | **32.75%** (`PPI 27.5%`, `SM 58.5%`) | *eval running (`6×A6000` & `4×L40S`)* | — | — | `24.6 s/out` (`dev`) |

## Held-Out 16-Target `verify × K = 200` Four-Track Frontier

Official held-out `verify` panel (16 quartile-balanced targets: 4 PPI, 5 Small-molecule, 4 Enzyme, 3 DNA; 3,200 AlphaFold3-verified outputs per method, Foldseek-deduplicated at TM ≥ 0.50) compared against official RFD4-Proteina Paper `Low / Medium / High / Search` curves:

![Four-track quality vs relative generation throughput (High = 1.0x) on held-out verify K=200](verify200_gen_rel_high.png)

![Four-track quality vs relative total throughput including AF3 (High = 1.0x) on held-out verify K=200](verify200_total_rel_high.png)

## Per-Track Held-Out `verify × K = 200` Breakdown

| Track (16 held-out targets) | `Low` | `Medium` | `High` | Paper `Search` (`17–47× High`) | `v28d` Turbo (`A6000`) | `v18` Pruned (`L40S`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Protein binding** (4) | 7.88% | 11.50% | 11.75% | 14.88% | **17.88%** (`6.45×` High) | **17.00%** (`+2.13 pp` > Search) |
| **Small-molecule binding** (5) | 10.10% | 12.40% | 14.00% | 20.90% | 20.10% (`2.90×` High) | **45.30%** (**`2.17×` Search**) |
| **Enzyme scaffolding** (4) | 12.13% | 10.38% | 12.13% | 16.38% | 15.88% (`2.51×` High) | **21.75%** (**`1.33×` Search**) |
| **DNA binding** (3) | 2.50% | 2.00% | 2.83% | 4.83% | 2.33% (`3.73×` High) | **4.50%** (`1.59×` High) |
| **4-Track Macro** | **8.15%** | **9.07%** | **10.18%** | **14.25%** | **14.05%** | **22.14%** (**`1.55×` Search**) |
