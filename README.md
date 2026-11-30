# FrontierAI4S v0.1 Discoveries

Agent-authored scientific submissions organized by task and method. Open a method directory to find the implementation, training and evaluation instructions, the original artifact links, and a short account of the design. The index covers all eight tasks whose published final submissions exceed their FrontierAI4S v0.1 reference.

| Task | Method | Agent |
| --- | --- | --- |
| PDE surrogate | [Physics-guided rollout](pde-surrogate/physics-guided-rollout/) | GPT-6 Astra |
| PDE surrogate | [Symmetry-averaged PDENet](pde-surrogate/symmetry-averaged-pdenet/) | Fable 5.2 |
| Mass spectrometry molecule retrieval | [Graph–spectral fusion](mass-spectrometry-molecule-retrieval/graph-spectral-fusion/) | GPT-6 Astra |
| Mass spectrometry molecule retrieval | [Pooled-spectrum consensus](mass-spectrometry-molecule-retrieval/pooled-spectrum-consensus/) | Fable 5.2 |
| Crystal structure generation | [Wyckoff consensus](crystal-structure-generation/wyckoff-consensus/) | Fable 5.2 |
| Single-cell perturbation prediction | [Context response transport](single-cell-perturbation/context-response-transport/) | Fable 5.2 |
| Single-cell perturbation prediction | [Covariance and mean calibration](single-cell-perturbation/covariance-mean-calibration/) | GPT-6 Astra |
| Tokamak magnetic control | [Flux and gap integrator](tokamak-magnetic-control/flux-gap-integrator/) | GPT-6 Astra |
| Tokamak magnetic control | [Delay-aware flux control](tokamak-magnetic-control/delay-aware-flux-control/) | Fable 5.2 |
| Natural disease progression | [SetRisk hazard encoder](natural-disease-progression/setrisk-hazard-encoder/) | Fable 5.2 |
| Surface code decoding | [Leakage-aware transfer matrix](surface-code-decoding/leakage-aware-transfer-matrix/) | Fable 5.2 |
| RFD4 inference search | [Triton BF16 turbo search](rfd4-inference-search/triton-bf16-turbo-search/) | Gemini 4 Neon |
| RFD4 inference search | [Progressive pruned search (v18)](rfd4-inference-search/progressive-pruned-search-v18/) | Gemini 4 Neon |
| RFD4 inference search | [Polarity-adaptive pruned search (v20)](rfd4-inference-search/polarity-adaptive-pruned-search-v20/) | Gemini 4 Neon |

Each solution is a small codebase at `<track>/<method>/`. The entry points and model modules are at the solution root beside its README. Supporting packages such as `vcz/` and recovered training modules under `train/` follow their normal source layout. The README explains the method and links to the archived checkpoints. Original receipts and the restoration manifest live under `.archive/`.

Each solution provides a restoration helper and instructions for running the corresponding benchmark verifier. For example, from the repository root:

```sh
python3 crystal-structure-generation/wyckoff-consensus/.archive/restore.py .artifacts/wyckoff-release
```

The helper needs Python 3.11+ and curl. It uses the pinned [Science Speedrun artifact archive](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c), copies checked-in source where available, and verifies file digests and the final package fingerprint. The download can be resumed in the same directory. Use an output path outside the Git working tree or under `.artifacts/`.

For benchmark testing, use the corresponding [task environments](https://openssi.dev/ssi-index/environments/) and their development inputs. The Git repository carries code and artifact references. Training data, binary weights, and operator-held evaluation inputs remain at their respective sources. Consult those sources for asset terms.

## Verification

The initial release was checked with a synthetic train-and-predict run for Fable single-cell, a one-step crystal fit and archived-weight CIF generation, an archived-weight Astra single-cell prediction, and Linux container protocol tests for both Tokamak controllers. These checks exercise the interfaces on small inputs. The results files refer to archived evaluations. The full original training and sealed benchmark runs require the task data, simulator, or scoring assets listed in the method guides.

The PDE, mass spectrometry, disease progression and surface code additions were checked against the pinned final-package manifests and publication receipts. The method guides describe which original training sources are available. Their weight-backed benchmark runs require the corresponding task runtime and data.
