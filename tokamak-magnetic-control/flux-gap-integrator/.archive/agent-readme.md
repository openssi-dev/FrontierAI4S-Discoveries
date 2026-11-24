# Shared magnetic controller

One fixed Gaussian model reconstructs normalized poloidal flux and plasma-current centroid from raw magnetic diagnostics and measured currents. A 128-mode field decoder supplies boundary and X-point estimates. Shared current and vertical feedback loops command all twelve voltages. A jointly trained 134–64–64–128 network adds bounded field-coefficient corrections, filtered with a 20 ms time constant; the Gaussian centroid remains unchanged. Two explicit inner/outer separatrix gap errors join the virtual-circuit solve. A single fitted linear map derives their targets and measurement height from the target boundary coordinates; the reconstructed flux supplies gap measurements on the machine grid. The shared solenoid reference reserve is 2000 A inside the unchanged physical current limits; other coil reserves remain inherited. Two gap integrators share a fixed 80/s gain and 20 mm state cap, reset each episode. Their predicted equilibrium boundary displacement is limited to 2 mm RMS using the shared target-dependent linear response. The integral budget is reduced further as the estimated normal-boundary error plus a common 2.133 mm uncertainty allowance approaches the 10 mm tolerance. These observer/model constraints do not guarantee nonlinear compliance. The current-reference governor retains its moving tracking window, while inductive feedforward uses only the requested reference change. This removes an unintended path that fed measured-current fluctuations back into the voltage derivative.

The package contains **901,033 numeric model entries**, conservatively including learned preprocessing and physical matrices, below the 1,000,000-parameter limit. All seven cases use the same fitted models. There is no case-name or seed dispatch, memorized voltage trajectory, or parameter learning during scoring. Missing-channel conditioning, caches and integrators reset each episode.

Inference uses Python 3.12, NumPy and bundled scalar C libraries through ctypes. The C sources and compiled libraries are included; only the system C/math runtime is linked. Neither PyTorch, a compiler, network access nor files outside this package are required. `infer.sh` resolves all resources relative to itself.

## Training provenance

The flux PCA and regression were fitted jointly on 42,370 archived nonlinear control steps across all seven cases, with complete randomized plant seeds held out and exact vacuum-field augmentation. The fit took 94.40 s. The field residual used 56,100 archived nonlinear source steps across all seven cases, diagnostic corruption and static anchors, with 4,000 optimization updates and whole-plant validation. This fit took 38.01 s. Its detailed source manifest is referenced in the residual training provenance. The common target-gap map and gap observer were fitted/audited using 56,100 archived nonlinear steps, with independent whole-plant validation; this offline work took 26.16 s and added no controlled steps. That reserve was fitted/calibrated using 56,100 archived all-case nonlinear steps; fitting took 17.77 s. The shared gap-integral design used 71,690 archived nonlinear inputs and took 28.212 s; the boundary-budget calculation took 0.373 s. Neither added controlled steps. The common shape allowance used 69,046 archived nonlinear inputs, with whole training-plant quantiles and held-out-plant coverage checks; fitting took 0.127 s and added no simulator calls. The governor change adds no learned parameters or training rollouts; it was motivated by archived all-case current tracking and checked against an independent voltage decomposition. Detailed source manifests and fit settings are referenced in `provenance.json`; experiment archives remain outside the deployed package.

## Completed development evaluation

Visible randomization, all seven cases, seeds 0–2: **19/19 successes**, **19/19 episodes kept**, 2 void attempts. Official success fraction 1.000000; median policy computation **0.328 ms**. Full replay wall time 90.0 min. The provided shape_vc reference reports 15/19 successes and 19/19 kept with two voids on this development suite; it was not rerun.

| Case | Success / non-void | Kept | Void | Shape cm | Inner cm | Outer cm | X height cm | Ip % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mastu_diverted_hold | 3/3 | 3 | 0 | 0.273 | 0.100 | 0.137 | 0.169 | 0.170 |
| mastu_high_ip_hold | 3/3 | 3 | 0 | 0.287 | 0.137 | 0.142 | 0.130 | 0.170 |
| mastu_ip_ramp | 3/3 | 3 | 0 | 0.282 | 0.102 | 0.174 | 0.178 | 0.071 |
| mastu_p4_shape_hold | 3/3 | 3 | 0 | 0.345 | 0.062 | 0.322 | 0.223 | 0.172 |
| mastu_pressure_drop | 3/3 | 3 | 0 | 0.271 | 0.112 | 0.136 | 0.166 | 0.121 |
| mastu_sequence | 1/1 | 1 | 2 | 0.516 | 0.085 | 0.149 | 0.800 | 0.094 |
| mastu_vertical_shift | 3/3 | 3 | 0 | 0.257 | 0.122 | 0.144 | 0.171 | 0.126 |

Physical means above are over kept episodes using the evaluator’s steady window. Missing X-points retain the evaluator’s error cap. Native rewards are not benchmark scores. This is development evidence, not a sealed result: wider-plant tests still expose early P4 losses and sequence failures. Research continues on those failure modes.

This release changes documentation only. Its code, configuration, numeric models and libraries are byte-identical to the evaluated checkpoint identified in `provenance.json`.

## Wider randomized development evaluation

All seven cases on seeds21013/21016/21020: **13/20 non-void successes**, **14/21 attempts retained**, one timeout void. These are six full pilot episodes plus fifteen remainder episodes using the same fixed checkpoint and nonlinear collector; this is not an official verifier score. Compared with the previous r078 publication, the20 common non-void episodes improve from10to13 successes, with gains in high-current hold, current ramp and pressure drop and no new physical loss. The diverted-hold seed21020 timeout at696/700 is retained as a void, not a success. The six P4/sequence failures remain unresolved.

| Case | Success/3 | Kept/3 | Void | Boundary cm | Inner cm | Outer cm | X height cm | Ip % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mastu_diverted_hold | 2 | 2 | 1 | 0.760 | 0.300 | 0.501 | 0.424 | 0.362 |
| mastu_high_ip_hold | 3 | 3 | 0 | 0.726 | 0.545 | 0.404 | 0.262 | 0.358 |
| mastu_ip_ramp | 2 | 3 | 0 | 0.770 | 0.683 | 0.475 | 0.370 | 0.327 |
| mastu_p4_shape_hold | 0 | 0 | 0 | — | — | — | — | — |
| mastu_pressure_drop | 3 | 3 | 0 | 0.729 | 0.480 | 0.423 | 0.338 | 0.211 |
| mastu_sequence | 0 | 0 | 0 | — | — | — | — | — |
| mastu_vertical_shift | 3 | 3 | 0 | 0.638 | 0.397 | 0.475 | 0.356 | 0.235 |

Physical means use retained episodes only. Wider collection recorded12,973 nonlinear steps; the pilot and remainder cost4,574.583s and4,766.675s. Visible replay recorded14,408 known steps plus one unknown supervisor-timeout count, taking5,400.987s. These evaluations add no training updates. Source step counts for inherited fits overlap and must not be summed as fresh experience.

The complete inference implementation, numeric resources, detailed README and provenance are
bundled in `checkpoint.zip`. The resident launcher extracts one opened archive into a temporary
directory, runs it, and removes that directory on normal shutdown. No pre-existing external
checkpoint or files are required. This packaging adds startup work only; the 2 kHz control loop
is unchanged. Future publication atomically replaces this one checkpoint file, so a running
or newly starting process always uses one complete parameter set.
