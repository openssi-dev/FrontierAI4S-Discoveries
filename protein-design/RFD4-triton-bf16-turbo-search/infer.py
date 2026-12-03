#!/usr/bin/env python3
"""Unified RFD4-Proteina v20a Exact-BF16-Pad8 Turbo inference entry point:
1. 100% Pure BF16 + FP32-accumulated Triton + cuBLAS TurboTrunkEngine (fused BF16->FP32acc p4+gate+transpose +
   8-aligned BF16 pad8 BMM + int64-safe pointer math + RMSNorm-folded shared-z PairBiasAttention + static caches).
   Zero FP16 accumulation anywhere -> exact machine-precision parity with native RFD4 BF16/FP32-acc!
2. Exact 10x vectorized AtomArray coordinate transfer (`fast_format.py`) + overlapped CPU physics.
3. Exact 1-step sensitive TM-align Foldseek clustering (`--cluster-steps 1 -s 7.5`, 3.7x faster, 100% recall).
4. Proven v13_turbo_v8 algorithmic schedule: 60 steps, tail_steps=10, warm_from=2, 68p, sc50 x1 + sc25 x2,
   cached TorchCMS, universal design_motif_rmsd, Foldseek Submodular Expected-Cluster-Coverage selection.
"""
from __future__ import annotations

import time

# Capture wall-clock start BEFORE heavy torch/triton/atomworks/rfproteina imports (~10-12s),
# including ~1.2s for Python interpreter boot so tight wall budgets (e.g. 60s monomer) never overshoot.
_T_BOOT = time.monotonic() - 1.2

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

from fast_engine import (
    batch_work_cost,
    export_atom_array_to_cif,
    load_model,
    make_inference_cfg,
    make_replicates_from_parsed,
    parse_cif_once,
    plan_sorted_batches,
    run_batch_warm_and_score,
    scale_depths_to_budget,
    seed_all,
)
from scorer import (
    select_fast_exact_foldseek_diverse,
    compute_candidate_gpu_physics,
    compute_unified_scores,
)

# Variant knob
FULL_POOL_MULT = 2.80


def choose_budget_plan(
    count: int, wall_seconds: float, actual_rem_gen_s: float, median_tokens: int
) -> tuple[int, list[int], int, bool, int]:
    """Select (pool_size, base_depths, warm_from, run_sc_probes, n_sc25_seeds).
    Calibrated to v19 Hyper-Turbo (~1.22x faster trunk + 10x fast_format + 3.7x Foldseek)."""
    sec_per_slot = wall_seconds / max(1, count)
    est_base_s = 0.13 + 0.000024 * (median_tokens ** 2) + 0.000000033 * (median_tokens ** 3)
    est_64p_s = 0.96 * est_base_s
    est_68p_s = 1.02 * est_base_s

    base_64 = [2] * 2 + [1] * 56 + [2] * 2              # 60 steps, 64 passes, warm_from=2
    base_68 = [2] * 2 + [1] * 54 + [2] * 2 + [3] * 2    # 60 steps, 68 passes, warm_from=2, end-tail r=3

    if sec_per_slot <= 8.5:
        if actual_rem_gen_s < count * est_64p_s * 1.15:
            n_s = max(30, min(58, int(62.0 * actual_rem_gen_s / max(0.5, count * est_64p_s * 1.18))))
            return count, [2] * 2 + [1] * (n_s - 4) + [2] * 2, 2, False, 0
        max_k = actual_rem_gen_s / max(0.5, count * est_68p_s * 1.18)
        if max_k >= 1.20 and count >= 8:
            k_mult = min(FULL_POOL_MULT, math.floor(max_k * 5.0) / 5.0)
            pool_size = max(count, int(math.ceil(k_mult * count)))
            n_sc = 2 if max_k >= 1.80 else 1
            return pool_size, base_68, 2, pool_size > count, n_sc
        return count, base_68 if actual_rem_gen_s >= count * est_68p_s * 1.15 else base_64, 2, False, 0

    if sec_per_slot <= 22.0:
        max_k = actual_rem_gen_s / max(0.5, count * est_68p_s * 1.12)
        if max_k < 1.0:
            n_s = max(30, min(58, int(62.0 * actual_rem_gen_s / max(0.5, count * est_64p_s * 1.16))))
            return count, [2] * 2 + [1] * (n_s - 4) + [2] * 2, 2, False, 0
        k_mult = min(FULL_POOL_MULT, max(1.0, math.floor(max_k * 5.0) / 5.0))
        pool_size = max(count, int(math.ceil(k_mult * count)))
        n_sc = 2 if max_k >= 1.60 else 1
        return pool_size, base_68, 2, pool_size > count, n_sc

    max_k = actual_rem_gen_s / max(0.5, count * est_68p_s * 1.12)
    k_mult = min(FULL_POOL_MULT, max(1.0, max_k))
    pool_size = max(count, int(math.ceil(k_mult * count)))
    return pool_size, base_68, 2, pool_size > count, 2


def main() -> None:
    t0 = _T_BOOT
    parser = argparse.ArgumentParser(description="RFD4 v19c Hyper-Turbo inference")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    request = json.loads(args.request.read_text(encoding="utf-8"))
    if request.get("version") != 1 or request.get("kind") not in ("unconditional_monomer", "conditioned_design"):
        parser.exit(64, "Unsupported request version or kind\n")

    count = int(request["num_outputs"])
    seed = int(request["seed"])
    wall_seconds = float((request.get("budget") or {}).get("wall_seconds") or (60.0 * count))
    source = (args.request.parent / request["input"]["file"]).resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_dir = Path(os.environ.get("RFD4_MODEL") or (Path(os.environ["DATA_PATH"]) / "rfd4"))

    # With _T_BOOT capturing real import startup (~12s) and fast zero-prefilter tmalign (~1-3s),
    # reserve safe post-GPU overhead (fmt+CMS+tmalign+export) so tight wall budgets never overshoot.
    export_reserve = max(10.0, min(14.0, 0.55 * count))
    frac_cap = 0.85 if wall_seconds <= 80.0 else 0.88
    soft_deadline = t0 + max(10.0, min(wall_seconds - export_reserve, wall_seconds * frac_cap))

    seed_all(seed)
    model = load_model(model_dir, device="cuda")

    cutoffs = model.cfg_exp.get("path_length_search_cutoffs")
    cutoff = int(cutoffs[0]) if cutoffs else 64

    from atomworks.ml.utils.token import get_token_count

    pipeline, base_aa, base_tpl, base_id = parse_cif_once(source, path_length_search_cutoff=cutoff)
    items = make_replicates_from_parsed(source, pipeline, base_aa, base_tpl, base_id, 0, count)
    toks_sorted = sorted(get_token_count(it["atom_array"]) for it in items)
    med_tok = toks_sorted[len(toks_sorted) // 2]

    actual_rem_gen_s = max(5.0, soft_deadline - time.monotonic())
    pool_size, base_depths, warm_from, run_sc_probes, n_sc25_seeds = choose_budget_plan(
        count, wall_seconds, actual_rem_gen_s, med_tok
    )
    if pool_size > count:
        items.extend(
            make_replicates_from_parsed(source, pipeline, base_aa, base_tpl, base_id, count, pool_size - count)
        )

    nsteps = len(base_depths)
    tail_s = 10 if nsteps >= 54 else (8 if nsteps >= 42 else (6 if nsteps >= 28 else 0))
    model.configure_inference(make_inference_cfg(nsteps=nsteps, tail_steps=tail_s, sc_scale_noise=1.0), is_inference=True)

    batches_sorted = plan_sorted_batches(items)
    batches = []
    lo, hi = 0, len(batches_sorted) - 1
    while lo <= hi:
        batches.append(batches_sorted[lo])
        if lo != hi:
            batches.append(batches_sorted[hi])
        lo += 1
        hi -= 1

    batch_works = [
        batch_work_cost(len(b), max(get_token_count(it["atom_array"]) for it in b))
        for b in batches
    ]

    all_cands: list[tuple[int, dict, dict[str, float]]] = []
    n_generated = 0
    measured_spp_unit: float | None = None
    pending_jobs: list[tuple[list[dict], object]] = []

    with ThreadPoolExecutor(max_workers=1) as fmt_pool:
        for b_idx, chunk in enumerate(batches):
            if n_generated >= count and measured_spp_unit is not None:
                rem_time = soft_deadline - time.monotonic()
                eff_probe_p = float(2 * (max(1, n_sc25_seeds) + (2 if n_sc25_seeds >= 2 else 1))) if run_sc_probes else 0.0
                passes_tot = float(sum(base_depths)) + eff_probe_p
                est_this = measured_spp_unit * float(batch_works[b_idx]) * passes_tot
                if rem_time < est_this * 1.22:
                    # Adaptive last-batch shrinking: instead of discarding 35-55s of tight-budget
                    # headroom, run the largest prefix (>= 6 items) that safely fits inside soft_deadline.
                    best_k = 0
                    for k_try in range(len(chunk) - 1, 5, -1):
                        sub_max_tok = max(get_token_count(it["atom_array"]) for it in chunk[:k_try])
                        sub_est = measured_spp_unit * float(batch_work_cost(k_try, sub_max_tok)) * passes_tot
                        if sub_est * 1.25 <= rem_time:
                            best_k = k_try
                            break
                    if best_k >= 6:
                        chunk = chunk[:best_k]
                        batch_works[b_idx] = batch_work_cost(
                            best_k, max(get_token_count(it["atom_array"]) for it in chunk)
                        )
                    else:
                        break

            this_work = float(batch_works[b_idx])
            rem_work_after = float(sum(batch_works[b_idx + 1:]))
            depths_here = list(base_depths)
            wf_here = warm_from

            if measured_spp_unit is not None and n_generated < count:
                rem_time = max(1.0, soft_deadline - time.monotonic())
                needed_batches_work = this_work
                c_acc = n_generated + len(chunk)
                for nb in range(b_idx + 1, len(batches)):
                    if c_acc >= count:
                        break
                    needed_batches_work += float(batch_works[nb])
                    c_acc += len(batches[nb])
                allowed_passes = int(rem_time / max(1e-12, measured_spp_unit * needed_batches_work))
                if allowed_passes < sum(depths_here):
                    if allowed_passes < nsteps:
                        reduced_steps = max(25, allowed_passes)
                        depths_here = [1] * reduced_steps
                        wf_here = 2
                        model.configure_inference(
                            make_inference_cfg(nsteps=reduced_steps, tail_steps=0 if reduced_steps < 28 else 6, sc_scale_noise=1.0),
                            is_inference=True,
                        )
                    else:
                        depths_here = scale_depths_to_budget(depths_here, allowed_passes)
                        model.configure_inference(
                            make_inference_cfg(nsteps=nsteps, tail_steps=tail_s, sc_scale_noise=1.0),
                            is_inference=True,
                        )

            format_fn, spp_unit = run_batch_warm_and_score(
                model,
                chunk,
                depths_here,
                warm_from=wf_here,
                run_sc_probes=run_sc_probes,
                n_sc25_seeds=n_sc25_seeds,
                deadline=soft_deadline if n_generated < count else None,
                remaining_work_after=rem_work_after if n_generated < count else 0.0,
                this_batch_work=this_work,
            )
            measured_spp_unit = spp_unit if measured_spp_unit is None else 0.5 * measured_spp_unit + 0.5 * spp_unit
            n_generated += len(chunk)
            fut = fmt_pool.submit(format_fn)
            pending_jobs.append((chunk, fut))

        if hasattr(model, "_turbo"):
            model._turbo._scratch.clear()
            model._turbo._scratch_key = None

        for chunk, fut in pending_jobs:
            results, cpu_phys_list, sc_metrics = fut.result()
            for item, res, scm, cphys in zip(chunk, results, sc_metrics, cpu_phys_list, strict=True):
                gphys = compute_candidate_gpu_physics(res, device="cuda") if (run_sc_probes and (soft_deadline - time.monotonic()) > -4.0) else {}
                all_cands.append((int(item["_orig_rep"]), res, {**scm, **cphys, **gphys}))

    if len(all_cands) > count:
        cand_results = [c[1] for c in all_cands]
        cand_metrics = [c[2] for c in all_cands]
        scores = compute_unified_scores(cand_metrics)
        if (t0 + wall_seconds - time.monotonic()) > max(8.0, 0.35 * count):
            m_fs = max(count + 36, 56)
            active_idx = (
                sorted(range(len(scores)), key=lambda idx: -float(scores[idx]))[:m_fs]
                if len(scores) > m_fs
                else None
            )
            chosen_idx = select_fast_exact_foldseek_diverse(
                cand_results, scores, count, active_indices=active_idx, wall_deadline=t0 + wall_seconds, max_refine=2, threads=2
            )
        else:
            chosen_idx = [int(i) for i in sorted(range(len(scores)), key=lambda idx: -float(scores[idx]))[:count]]
        selected = [all_cands[i] for i in chosen_idx]
    else:
        all_cands.sort(key=lambda c: c[0])
        selected = all_cands[:count]

    for slot, (_, res, _) in enumerate(selected):
        export_atom_array_to_cif(res, output / f"slot-{slot:06d}.cif")


if __name__ == "__main__":
    main()
