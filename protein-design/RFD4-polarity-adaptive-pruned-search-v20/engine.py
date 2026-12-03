"""Compiled, budget-adaptive RFD4 conditioning + mid-diffusion progressive pruning + multi-stage search orchestrator (v20_unified_search)."""

from __future__ import annotations

import os
import pickle
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import rfproteina
import torch
from atomworks.io.utils.io_utils import to_cif_file
from atomworks.ml.transforms.base import Compose
from atomworks.ml.utils.token import get_token_starts
from omegaconf import OmegaConf

from rfproteina.conditions import C_CATH, C_HB, C_HOT, C_HPHOB, C_RAS, C_SALT, HBondEnum, RasaEnum, SaltBridgeEnum
from rfproteina.datapipes.collate import collate_batch
from rfproteina.datapipes.pipeline import build_design_validation_pipeline
from rfproteina.flow_matching.product_space_flow_matcher import extract_groups
from rfproteina.inference_utils.datasets import DesignProblemDataset
from rfproteina.model_masks import compute_flow_emit_masks
from rfproteina.proteina import Proteina
from rfproteina.transforms.unindexing import annotate_unindexed_insertion
from rfproteina.transforms.utils.conditioning_utils import align_atom_array_to_input_frame
from rfproteina.utils.chain import get_chain_of_interest
from rfproteina.utils.hydra import training_path_length_search_cutoffs
from rfproteina.utils.torch_compile import setup_run_compile

from diversity import select_diverse_conflict_graph
from scoring import (
    compute_ca_pair_metrics,
    compute_calibrated_probabilities,
    compute_candidate_physics,
    compute_midstep_ca_features,
    compute_midstep_prune_features,
    detect_regime_from_sample,
    prepare_folding_item,
    prepare_invfold_item,
    run_1step_denoise_chunk,
    run_partial_ode_chunk,
    run_seq_nll_chunk,
    score_midstep_candidates,
)

# Always use nsteps=60 (empirically verified: nsteps<60 breaks both stochastic-tsr & ode-tsr!)
SCHEDULES_60: dict[str, list[list[int]]] = {
    "high/front_loaded": [[10, 9], [10, 8], [10, 5], [20, 3], [10, 2]],          # 300p
    "medium/front_loaded": [[5, 6], [10, 5], [5, 4], [10, 3], [20, 2], [10, 1]], # 180p
    "low/front_loaded": [[10, 4], [10, 3], [10, 2], [30, 1]],                    # 120p
    "ultralow/flat": [[60, 1]],                                                   # 60p (emergency tiny-budget fallback)
    "high/midpeak": [[5, 1], [5, 2], [5, 3], [5, 5], [10, 6], [5, 5], [5, 3], [5, 2], [15, 1]],    # 180p
    "medium/midpeak": [[5, 1], [5, 2], [5, 2], [5, 4], [10, 5], [5, 4], [5, 2], [5, 2], [15, 1]],  # 150p
    "low/midpeak": [[10, 1], [5, 2], [5, 3], [10, 4], [5, 3], [5, 2], [20, 1]],                     # 120p
    "high/flat": [[60, 5]],                                                       # 300p
}

DNA_MAJOR_GROOVE_HB = {
    "DA": [(14, int(HBondEnum.ACCEPTOR)), (21, int(HBondEnum.DONOR))],
    "DG": [(14, int(HBondEnum.ACCEPTOR)), (23, int(HBondEnum.ACCEPTOR))],
    "DC": [(31, int(HBondEnum.DONOR))],
    "DT": [(32, int(HBondEnum.ACCEPTOR))],
}


def build_gen_inf_cfg(sched_name: str, *, sc_scale_noise: float = 1.0, t_lim_ode: float = 0.95) -> Any:
    return OmegaConf.create({
        "n_recycle": 0,
        "n_recycle_schedule": SCHEDULES_60[sched_name],
        "condition_on_recycle_remaining": True,
        "val_set_name_override": None,
        "args": {
            "nsteps": 60,
            "condition_decoder_on_sequence_prediction": True,
            "guidance_w": 1.0,
            "partial_trajectory_fraction_steps": None,
            "partial_t_backbone": None,
            "partial_t_latent": None,
            "couple_partial_t": False,
            "inverse_folding": False,
            "inverse_folding_method": "resampled_forward_marginal",
            "save_trajectory_every": 0,
            "bb_ca_only_trajectories": True,
            "dump_noisy_trajectories": False,
        },
        "model": {
            "bb_ca": {
                "schedule": {"mode": "log", "p": 2.0, "tail_steps": 10, "tail_step_multiplier": 2},
                "gt": {"mode": "1/t", "p": 1.0, "clamp_val": None},
                "simulation_step_params": {
                    "sampling_mode": "vf_tsr", "sc_scale_noise": float(sc_scale_noise),
                    "t_lim_ode": float(t_lim_ode), "t_lim_ode_below": 0.02, "center_every_step": False,
                    "tsr_k": 16.0, "tsr_sigma": 3.0,
                },
            },
            "local_latents": {
                "schedule": {"mode": "power", "p": 2.0, "tail_steps": 10, "tail_step_multiplier": 2},
                "gt": {"mode": "tan", "p": 1.0, "clamp_val": None},
                "simulation_step_params": {
                    "sampling_mode": "vf_tsr", "sc_scale_noise": float(sc_scale_noise),
                    "t_lim_ode": float(t_lim_ode), "t_lim_ode_below": 0.02, "center_every_step": False,
                    "tsr_k": 4.0, "tsr_sigma": 12.0,
                },
            },
        },
    })


def load_globular_cath_catalog(
    rng: np.random.Generator,
    allowed_classes: tuple[str, ...] = ("1", "2", "3"),
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    cath_pkl = Path(rfproteina.__file__).parent / "data" / "cath_label_mapping.pkl"
    with open(cath_pkl, "rb") as f:
        cm = pickle.load(f)
    by_arch: dict[tuple[int, int], list[int]] = {}
    for t_str, t_idx in cm["T"].items():
        parts = t_str.split(".")
        if len(parts) != 3 or parts[0] not in allowed_classes:
            continue
        c_idx = cm["C"][parts[0]]
        a_key = f"{parts[0]}.{parts[1]}"
        if a_key not in cm["A"]:
            continue
        by_arch.setdefault((c_idx, cm["A"][a_key]), []).append(int(t_idx))
    archs = sorted(by_arch.keys())
    rng.shuffle(archs)
    ca_codes = [(c, a, -1) for c, a in archs]
    for k in by_arch:
        rng.shuffle(by_arch[k])
    cat_codes: list[tuple[int, int, int]] = []
    max_len = max(len(v) for v in by_arch.values())
    for r in range(max_len):
        for c, a in archs:
            if r < len(by_arch[(c, a)]):
                cat_codes.append((c, a, by_arch[(c, a)][r]))
    return ca_codes, cat_codes


def inject_cath_code(sample: dict, code: tuple[int, int, int]) -> None:
    aa = sample["atom_array"]
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    t_starts = get_token_starts(aa)
    coi_tok = np.asarray(aa.get_annotation(chain_attr)[t_starts] == coi_id, dtype=bool)
    feats = sample["feats"]
    target_toks = coi_tok & np.asarray(feats["supports_local_latent"], dtype=bool) & (~np.asarray(feats["is_in_context_conditioning"], dtype=bool))
    cath_t = feats[C_CATH.full_name].clone() if torch.is_tensor(feats[C_CATH.full_name]) else torch.as_tensor(feats[C_CATH.full_name]).clone()
    mask_t = torch.from_numpy(target_toks)
    cath_t[mask_t, 0] = int(code[0])
    cath_t[mask_t, 1] = int(code[1])
    cath_t[mask_t, 2] = int(code[2])
    feats[C_CATH.full_name] = cath_t


def inject_dna_major_groove_cond(
    sample: dict,
    rng: np.random.Generator,
    *,
    p_hb: float = 0.55,
    p_salt: float = 0.50,
) -> None:
    """Inject wider-window (7-10 bp) DNA major-groove C_HOT + base-edge C_HB + phosphate C_SALT into neural feats only."""
    aa = sample["atom_array"]
    t_starts = get_token_starts(aa)
    feats = sample["feats"]
    tok_type = feats["token_type"].numpy()
    dna_idxs = [i for i in range(len(t_starts)) if tok_type[i] == 2]
    if not dna_idxs:
        return
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    by_chain: dict[str, list[int]] = {}
    for i in dna_idxs:
        by_chain.setdefault(str(aa.get_annotation(chain_attr)[t_starts[i]]), []).append(i)

    selected_toks: list[int] = []
    chains = list(by_chain.values())
    if len(chains) >= 2 and len(chains[0]) == len(chains[1]) and len(chains[0]) >= 8:
        L = len(chains[0])
        w_lo = min(7, L - 2)
        w_hi = min(11, L - 1)
        w = int(rng.integers(w_lo, max(w_lo + 1, w_hi)))
        s0 = int(rng.integers(1, max(2, L - w)))
        for k in range(s0, s0 + w):
            selected_toks.append(chains[0][k])
            selected_toks.append(chains[1][L - 1 - k])
    else:
        for ch in chains:
            lo = min(1, len(ch) // 4)
            hi = max(lo + 1, len(ch) - lo)
            selected_toks.extend(ch[lo:hi])

    a37_mask = feats["atom37_mask"]
    hot = feats[C_HOT.full_name].clone()
    hb = feats[C_HB.full_name].clone()
    salt = feats[C_SALT.full_name].clone()
    for ti in selected_toks:
        rname = str(aa.res_name[t_starts[ti]])
        mg_atoms = DNA_MAJOR_GROOVE_HB.get(rname, [])
        for slot, role in mg_atoms:
            if a37_mask[ti, slot]:
                hot[ti, slot] = True
                if rng.random() < p_hb:
                    hb[ti, slot] = role
        for p_slot in (10, 11):
            if a37_mask[ti, p_slot] and rng.random() < p_salt:
                salt[ti, p_slot] = int(SaltBridgeEnum.NEGATIVE)
                hot[ti, p_slot] = True
    feats[C_HOT.full_name] = hot
    feats[C_HB.full_name] = hb
    feats[C_SALT.full_name] = salt


def inject_ligand_burial_cond(
    sample: dict,
    rng: np.random.Generator,
    *,
    mode: str,
    p_ras_range: tuple[float, float] = (0.50, 0.72),
) -> None:
    """Inject trained C_RAS=BURIED (and optional C_HB/C_HPHOB) onto SM ligand tokens (feats only; Ablations 11+13)."""
    aa = sample["atom_array"]
    t_starts = get_token_starts(aa)
    feats = sample["feats"]
    tok_type = feats["token_type"].numpy()
    a37_mask = feats["atom37_mask"]
    lig_idxs = [i for i in range(len(t_starts)) if tok_type[i] == 3]
    if not lig_idxs:
        return
    ras = feats[C_RAS.full_name].clone()
    hb = feats[C_HB.full_name].clone()
    hph = feats[C_HPHOB.full_name].clone()
    p_ras = float(rng.uniform(p_ras_range[0], p_ras_range[1]))
    for ti in lig_idxs:
        if not a37_mask[ti, 1]:
            continue
        if rng.random() < p_ras:
            ras[ti, 1] = int(RasaEnum.BURIED)
        if mode == "ras_hb_pol":
            el = str(aa.element[t_starts[ti]]).upper()
            if el in ("N", "O") and rng.random() < 0.60:
                hb[ti, 1] = int(HBondEnum.BOTH)
            elif el in ("C", "S", "F", "CL", "BR", "I") and rng.random() < 0.50:
                hph[ti, 1] = True
    feats[C_RAS.full_name] = ras
    feats[C_HB.full_name] = hb
    feats[C_HPHOB.full_name] = hph


def inject_ppi_hotspot_burial_cond(sample: dict, rng: np.random.Generator, *, p_atom: float = 0.80) -> None:
    """Inject trained C_RAS=BURIED onto input sparse PPI hotspot atoms (feats only; zero-cost burial prior)."""
    feats = sample["feats"]
    hot = feats[C_HOT.full_name]
    hot_toks = hot.any(dim=-1).nonzero().flatten().tolist()
    if not hot_toks:
        return
    a37_mask = feats["atom37_mask"]
    ras = feats[C_RAS.full_name].clone()
    for ti in hot_toks:
        for sl in hot[ti].nonzero().flatten().tolist():
            if a37_mask[ti, sl] and rng.random() < p_atom:
                ras[ti, sl] = int(RasaEnum.BURIED)
    feats[C_RAS.full_name] = ras


def ceil16(n: int) -> int:
    return ((n + 15) // 16) * 16


def choose_batch_size(pad_len: int, total_mem_gb: float = 48.0) -> int:
    scale = max(1.0, min(total_mem_gb / 48.0, 1.5))
    if pad_len <= 176:
        base = 24
    elif pad_len <= 240:
        base = 16
    elif pad_len <= 320:
        base = 12
    elif pad_len <= 432:
        base = 8
    elif pad_len <= 576:
        base = 4
    else:
        base = 2
    return max(1, int(base * scale))


def move_batch_to_device(batch: Any, device: torch.device) -> dict:
    out = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
    if "atom_array_batch" not in out:
        out["atom_array_batch"] = batch["atom_array_batch"]
    if "example_id_batch" not in out:
        out["example_id_batch"] = batch["example_id_batch"]
    return out


def choose_schedule_and_cath_mix(
    regime_info: dict[str, Any], sec_per_slot: float, pad_len: int, count: int, wall_seconds: float = 5000.0
) -> tuple[str, tuple[float, float, float], float]:
    regime = regime_info["regime"]
    n_in_ctx = regime_info["n_in_ctx"]

    tight = (
        (sec_per_slot < 10.0)
        or (pad_len >= 448 and sec_per_slot <= 45.0)
        or (pad_len >= 384 and sec_per_slot < 25.0)
        or (wall_seconds < 180.0)
    )
    very_tight = (
        (sec_per_slot < 5.0 and pad_len >= 256)
        or (sec_per_slot < 3.0)
        or (wall_seconds <= 60.0)
        or (wall_seconds < 180.0 and pad_len >= 288)
    )

    sc_scale_noise = 1.0
    if very_tight:
        sched = "ultralow/flat"
    elif regime == "ppi":
        # v20: Ablation 14 confirmed medium/midpeak (150p) beats front_loaded (180p) on pad>=320 too
        # (15_DerF7 +18.1% faster, 52.2 vs 47.9 gen_cl/hr, and unlocks 3->2 zero-decode pruning -> +59% screened pool!)
        sched = "low/front_loaded" if tight else "medium/midpeak"
    elif regime == "small_molecule":
        is_multi_or_macro = (int(regime_info.get("n_lig_chains", 0)) >= 2) or (int(regime_info.get("n_lig_atoms", 0)) >= 65)
        sched = "low/midpeak" if (tight or not is_multi_or_macro) else "medium/midpeak"
    elif regime == "motif_enzyme":
        sched = "low/midpeak" if tight else "medium/midpeak"
        sc_scale_noise = 1.0
    elif regime == "dna":
        sched = "low/front_loaded" if tight else "high/midpeak"
        # v20: Ablation 14 showed noise=0.60 + CATH 75/25/0 lifts DNA +50% clusters (6 vs 4/128) & +24% SubCl (114 vs 92)!
        sc_scale_noise = 0.60
    elif regime == "monomer":
        sched = "low/front_loaded" if tight else "medium/front_loaded"
    else:
        sched = "low/front_loaded" if tight else "medium/front_loaded"

    high_k = count >= 80
    if regime == "small_molecule":
        is_multi_or_macro = (int(regime_info.get("n_lig_chains", 0)) >= 2) or (int(regime_info.get("n_lig_atoms", 0)) >= 65)
        is_polar_lig = float(regime_info.get("lig_polar_frac", 0.0)) >= 0.24
        if is_multi_or_macro:
            cath_mix = (0.55, 0.30, 0.15)
        elif is_polar_lig:
            # v20: Ablation 14 validated 3/3 polar SM targets (biotin, unseen apixaban, unseen caffeine: +14.8% cl!)
            cath_mix = (0.15, 0.35, 0.50) if high_k else (0.25, 0.45, 0.30)
        else:
            # v20: Ablation 13 + v19_dev200 validated hydrophobic SM (BODIPY 67.5%, retinal 51.5%!)
            cath_mix = (0.10, 0.30, 0.60) if high_k else (0.20, 0.40, 0.40)
    elif regime == "ppi":
        # v20: medium/midpeak across all PPI + strong C+A+T (10/15/75)
        cath_mix = (0.10, 0.15, 0.75)
    elif regime == "motif_enzyme":
        if n_in_ctx <= 1:
            cath_mix = (0.45, 0.35, 0.20) if high_k else (0.55, 0.45, 0.00)
        else:
            cath_mix = (1.00, 0.00, 0.00)
    elif regime == "dna":
        cath_mix = (0.75, 0.25, 0.00)
    elif regime == "monomer":
        cath_mix = (0.20, 0.35, 0.45) if high_k else (0.25, 0.40, 0.35)
    else:
        cath_mix = (0.60, 0.40, 0.00)

    return sched, cath_mix, sc_scale_noise


def draw_length_biased_batch(
    dataset: DesignProblemDataset,
    batch_size: int,
    max_tok_cap: int,
    pad_len: int,
    len_floor: int | None,
    safe_fallbacks: list[dict],
) -> list[dict]:
    samples: list[dict] = []
    max_attempts = batch_size * 3 if (len_floor is not None or max_tok_cap < pad_len) else batch_size * 2
    fallback: list[dict] = []
    for _ in range(max_attempts):
        s = dataset[0]
        n_tok = int(s["feats"]["residue_type"].shape[0])
        if n_tok > pad_len:
            continue
        if n_tok <= max_tok_cap and (len_floor is None or n_tok >= len_floor):
            samples.append(s)
            if len(samples) >= batch_size:
                break
        else:
            fallback.append(s)
    fb_idx = 0
    while len(samples) < batch_size:
        if fallback:
            samples.append(fallback.pop())
        else:
            s = dataset[0]
            if int(s["feats"]["residue_type"].shape[0]) <= pad_len:
                samples.append(s)
            elif samples:
                samples.append(samples[-1])
            elif safe_fallbacks:
                samples.append(safe_fallbacks[fb_idx % len(safe_fallbacks)])
                fb_idx += 1
            else:
                samples.append(s)
    return samples


def _extract_coi_tok_mask(raw_sample: dict, n_real: int) -> np.ndarray:
    aa_raw = raw_sample["atom_array"]
    coi_id, _ = get_chain_of_interest(aa_raw)
    cattr = "chain_iid" if "chain_iid" in aa_raw.get_annotation_categories() else "chain_id"
    t_st = get_token_starts(aa_raw)
    return np.asarray(aa_raw.get_annotation(cattr)[t_st] == coi_id, dtype=bool)[:n_real]


def _extract_hot_part_mask(raw_sample: dict, coi_m: np.ndarray, n_real: int) -> np.ndarray | None:
    hot_f = raw_sample.get("feats", {}).get(C_HOT.full_name)
    if hot_f is None:
        return None
    if torch.is_tensor(hot_f):
        hot_tok = hot_f[:n_real].bool().any(dim=-1).cpu().numpy() if hot_f.ndim >= 2 else hot_f[:n_real].bool().cpu().numpy()
    else:
        arr = np.asarray(hot_f[:n_real], dtype=bool)
        hot_tok = arr.any(axis=-1) if arr.ndim >= 2 else arr
    hm = np.asarray(hot_tok, dtype=bool) & (~coi_m)
    return hm if hm.any() else None


def _attach_drift_features(
    pfeat: dict[str, Any],
    step_cas: dict[int, np.ndarray],
    fin_ca: np.ndarray,
    coi_m: np.ndarray,
) -> None:
    """Attach zero-cost trajectory-convergence (x1_pred[step] -> final) features."""
    for st_k in (15, 40, 45, 55):
        if st_k in step_cas:
            dm = compute_ca_pair_metrics(step_cas[st_k], fin_ca, coi_m)
            pfeat[f"drift_{st_k}_59_tgt_b"] = dm["tgt_b"]
            pfeat[f"drift_{st_k}_59_b_part"] = dm["b_part"]
            pfeat[f"drift_{st_k}_59_dist_mae"] = dm["dist_mae"]


def _draw_conditioned_batch(
    dataset: DesignProblemDataset,
    bs: int,
    max_tok_cap: int,
    pad_len: int,
    len_floor: int | None,
    safe_fallbacks: list[dict],
    *,
    regime: str,
    rng: np.random.Generator,
    f_uncond: float,
    f_ca: float,
    ca_codes: list[tuple[int, int, int]],
    cat_codes: list[tuple[int, int, int]],
    ptrs: list[int],
    is_multi_or_macro: bool = False,
    is_polar_lig: bool = False,
    n_hot_res: int = 0,
) -> list[dict]:
    raw_samples = draw_length_biased_batch(dataset, bs, max_tok_cap, pad_len, len_floor, safe_fallbacks)
    for s in raw_samples:
        if regime == "dna":
            u_dna = float(rng.random())
            if u_dna < 0.55:
                inject_dna_major_groove_cond(s, rng, p_hb=0.65, p_salt=0.25)
            elif u_dna < 0.80:
                inject_dna_major_groove_cond(s, rng, p_hb=0.55, p_salt=0.50)
        elif regime == "ppi":
            # v20: Ablations 12+13+14: 75% C_RAS=BURIED for sparse hotspots (1<=n_hot<=2) keeps +63% pass surge + 25% fold diversity;
            # 30% for moderate hotspots (n_hot==3, rfd3_pdl1 32.0% record!); 0% for dense hotspots (n_hot>=4).
            if 1 <= n_hot_res <= 2:
                if rng.random() < 0.75:
                    inject_ppi_hotspot_burial_cond(s, rng, p_atom=0.80)
            elif n_hot_res == 3:
                if rng.random() < 0.30:
                    inject_ppi_hotspot_burial_cond(s, rng, p_atom=0.80)
        elif regime == "small_molecule":
            u_sm = float(rng.random())
            if is_multi_or_macro:
                if u_sm < 0.60:
                    inject_ligand_burial_cond(s, rng, mode="ras_buried", p_ras_range=(0.65, 0.78))
            elif is_polar_lig:
                # v20 Polar SM (frac_NO>=0.24): exact v18 champion recipe (biotin 60.5%, apixaban 85%, +14.8% across 3/3 polar targets!)
                if u_sm < 0.45:
                    inject_ligand_burial_cond(s, rng, mode="ras_buried", p_ras_range=(0.75, 0.75))
                elif u_sm < 0.85:
                    inject_ligand_burial_cond(s, rng, mode="ras_hb_pol", p_ras_range=(0.70, 0.70))
            else:
                # v20 Hydrophobic SM (frac_NO<0.24): exact v19 record recipe (BODIPY 67.5%, retinal 51.5%!)
                if u_sm < 0.40:
                    inject_ligand_burial_cond(s, rng, mode="ras_buried", p_ras_range=(0.50, 0.72))
                elif u_sm < 0.80:
                    inject_ligand_burial_cond(s, rng, mode="ras_hb_pol", p_ras_range=(0.50, 0.72))
        u = float(rng.random())
        if u < f_uncond:
            pass
        elif u < f_uncond + f_ca:
            inject_cath_code(s, ca_codes[ptrs[0] % len(ca_codes)])
            ptrs[0] += 1
        else:
            inject_cath_code(s, cat_codes[ptrs[1] % len(cat_codes)])
            ptrs[1] += 1
    return raw_samples


def _run_full_batch_with_drift(
    model: Any,
    raw_samples: list[dict],
    pad_len: int,
    device: torch.device,
    regime_info: dict[str, Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Run full 0->60 diffusion capturing free trajectory-convergence drift features."""
    batch = collate_batch(
        raw_samples,
        schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample",
        fixed_dimensions={"I": [pad_len]},
    )
    batch = move_batch_to_device(batch, device)
    batch = model.preprocess_batch_for_generation(batch)
    batch = model.add_clean_samples(batch)
    nsamples = batch["coords"].shape[0]
    n = batch["padding_mask"].shape[1]
    nsteps = int(model.inf_cfg.args.nsteps)
    recycle_depths = model.recycle_depths(nsteps, full_nsteps=nsteps)

    gen_samples, extra_info = model.fm.full_simulation(
        batch=batch,
        predict_for_sampling=model.predict_for_sampling,
        recycle_depths=recycle_depths,
        nsteps=nsteps,
        nsamples=nsamples,
        n=n,
        sampling_model_args=model.inf_cfg.model,
        device=device,
        save_trajectory_every=5,
        dump_noisy_trajectories=False,
        guidance_w=1.0,
        guidance_model=None,
    )
    batch["sequence_logits"] = extra_info.get("sequence_logits")
    sample_prots = model.sample_formatting(x=gen_samples, ret_mode="coors37_n_aatype", batch=batch)
    gen_list = model.format_sample_prots_to_atom_arrays(
        sample_prots, batch, batch_idx=0, insertion_logits=extra_info.get("insertion_logits")
    )

    em_bb = compute_flow_emit_masks(batch)["bb_ca"].cpu().numpy()
    true_ca = (batch["x_1"]["bb_ca"].float() * 10.0).cpu().numpy()
    pad_np = batch["padding_mask"].cpu().numpy()
    fin_ca_all = (gen_samples["bb_ca"].float() * 10.0).cpu().numpy()
    snaps = {int(s["step"]): s for s in extra_info.get("trajectory_steps", [])}

    out_aas, out_phys = [], []
    for bi, res in enumerate(gen_list):
        arr_to_ann = res.get("full_array_with_unindexed") or res["generated_atom_array"]
        tok_map = res.get("predicted_insertion_mapping") or {}
        gen_arr = annotate_unindexed_insertion(arr_to_ann, tok_map)
        pfeat = compute_candidate_physics(
            gen_arr,
            regime_info=regime_info,
            full_array_with_unindexed=res.get("full_array_with_unindexed"),
            predicted_insertion_mapping=tok_map,
            device=str(device),
        )
        n_real = int(pad_np[bi].sum())
        coi_m = _extract_coi_tok_mask(raw_samples[bi], n_real)
        em_i = em_bb[bi, :n_real]
        ref_i = true_ca[bi, :n_real]
        fin_i = np.where(em_i[:, None], fin_ca_all[bi, :n_real], ref_i)
        step_cas = {}
        for st_k in (15, 40, 45, 55):
            if st_k in snaps:
                p_raw = (snaps[st_k]["x_1"]["bb_ca"][bi, :n_real].float() * 10.0).numpy()
                step_cas[st_k] = np.where(em_i[:, None], p_raw, ref_i)
        _attach_drift_features(pfeat, step_cas, fin_i, coi_m)
        out_aas.append(gen_arr)
        out_phys.append(pfeat)
    return out_aas, out_phys


def _run_pruned_superbatch(
    model: Any,
    raw_chunks: list[list[dict]],
    m_keep: int,
    mid_step: int,
    pad_len: int,
    device: torch.device,
    regime_info: dict[str, Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Run m_in independent [bs, pad_len] trajectories 0->mid_step, prune to top m_keep*bs, finish mid_step->60.

    Uses the exact same compiled [bs, pad_len] tensor shape on every forward pass (zero extra torch.compile overhead)
    and zero fold duplication (every candidate starts from independent noise and CATH code).
    """
    nsteps = int(model.inf_cfg.args.nsteps)
    recycle_depths = model.recycle_depths(nsteps, full_nsteps=nsteps)
    ts, gt = model.fm.sample_schedule(nsteps=nsteps, sampling_model_args=model.inf_cfg.model)
    sim_params = {dm: model.inf_cfg.model[dm]["simulation_step_params"] for dm in model.fm.data_modes}
    ts_a = {k: v[: mid_step + 1] for k, v in ts.items()}
    gt_a = {k: v[:mid_step] for k, v in gt.items()}
    ts_b = {k: v[mid_step:] for k, v in ts.items()}
    gt_b = {k: v[mid_step:] for k, v in gt.items()}
    bs = len(raw_chunks[0])

    # Stage 1A: run all m_in independent chunks 0 -> mid_step
    cand_raws: list[dict] = []
    cand_x_mid_cpu: list[dict[str, torch.Tensor]] = []
    cand_step15_ca: list[np.ndarray | None] = []
    cand_mid_feats: list[dict[str, float]] = []

    for raw_samples in raw_chunks:
        batch = collate_batch(
            raw_samples,
            schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample",
            fixed_dimensions={"I": [pad_len]},
        )
        batch = move_batch_to_device(batch, device)
        batch = model.preprocess_batch_for_generation(batch)
        batch = model.add_clean_samples(batch)
        nsamples = batch["coords"].shape[0]
        n = batch["padding_mask"].shape[1]
        flow_emit_masks = compute_flow_emit_masks(batch)
        x_0 = model.fm.sample_noise(
            n,
            shape=(nsamples,),
            device=device,
            emit_masks=flow_emit_masks,
            training=False,
            coord_cond_mask=batch.get("coord_cond_mask"),
            groups=extract_groups(batch),
        )
        x_0 = model.fm.apply_flow_emit_masks(x_0, batch)

        x_mid, x1_mid, info_a = model.fm.partial_simulation(
            batch=batch,
            x=x_0,
            predict_for_sampling=model.predict_for_sampling,
            recycle_depths=recycle_depths[:mid_step],
            nsteps=mid_step,
            ts=ts_a,
            gt=gt_a,
            simulation_step_params=sim_params,
            device=device,
            save_trajectory_every=5,
            dump_noisy_trajectories=False,
            guidance_w=1.0,
        )

        em_bb = flow_emit_masks["bb_ca"].cpu().numpy()
        true_ca = (batch["x_1"]["bb_ca"].float() * 10.0).cpu().numpy()
        pad_np = batch["padding_mask"].cpu().numpy()
        snaps_a = {int(s["step"]): s for s in info_a.get("trajectory_steps", [])}
        x1_mid_ca = (x1_mid["bb_ca"].float() * 10.0).cpu().numpy()

        # Zero-decode pure-CA mid-step pruning on PPI/Enzyme/DNA; decoded CMS+H-bond pruning on SM (essential for polar ligands like biotin!)
        need_mid_decode = regime_info["regime"] == "small_molecule"
        mid_gen_list: list[dict[str, Any]] | None = None
        if need_mid_decode:
            mid_batch = {**batch, "sequence_logits": info_a.get("sequence_logits")}
            mid_prots = model.sample_formatting(x=x1_mid, ret_mode="coors37_n_aatype", batch=mid_batch)
            mid_gen_list = model.format_sample_prots_to_atom_arrays(
                mid_prots, batch, batch_idx=0, insertion_logits=info_a.get("insertion_logits")
            )

        for bi in range(nsamples):
            n_real = int(pad_np[bi].sum())
            coi_m = _extract_coi_tok_mask(raw_samples[bi], n_real)
            hot_part_m = _extract_hot_part_mask(raw_samples[bi], coi_m, n_real) if regime_info["regime"] == "ppi" else None
            em_i = em_bb[bi, :n_real]
            ref_i = true_ca[bi, :n_real]
            s19_ca = np.where(em_i[:, None], x1_mid_ca[bi, :n_real], ref_i)
            if need_mid_decode and mid_gen_list is not None:
                res_m = mid_gen_list[bi]
                arr_m = res_m.get("full_array_with_unindexed") or res_m["generated_atom_array"]
                ga_m = annotate_unindexed_insertion(arr_m, res_m.get("predicted_insertion_mapping") or {})
                mfeat = compute_midstep_prune_features(ga_m, regime_info=regime_info, device=str(device))
            else:
                mfeat = compute_midstep_ca_features(s19_ca, coi_m, regime_info=regime_info, hot_part_m=hot_part_m)

            s15_ca = None
            if 15 in snaps_a:
                p15 = (snaps_a[15]["x_1"]["bb_ca"][bi, :n_real].float() * 10.0).numpy()
                s15_ca = np.where(em_i[:, None], p15, ref_i)
                vel = compute_ca_pair_metrics(s19_ca, s15_ca, coi_m)
                mfeat["vel_15_20_tgt_b"] = vel["tgt_b"]
                mfeat["vel_15_20_b_part"] = vel["b_part"]
                mfeat["vel_15_20_dist_mae"] = vel["dist_mae"]

            cand_raws.append(raw_samples[bi])
            cand_x_mid_cpu.append({dm: x_mid[dm][bi].detach().cpu() for dm in model.fm.data_modes})
            cand_step15_ca.append(s15_ca)
            cand_mid_feats.append(mfeat)

    # Prune m_in*bs -> m_keep*bs winners
    scores = score_midstep_candidates(cand_mid_feats, regime_info)
    n_keep_tot = m_keep * bs
    win_idxs = list(np.argsort(scores)[::-1][:n_keep_tot])

    # Stage 1B: pack winners into m_keep [bs, pad_len] batches and finish mid_step -> 60
    out_aas, out_phys = [], []
    for k_blk in range(m_keep):
        blk_idxs = win_idxs[k_blk * bs : (k_blk + 1) * bs]
        surv_raws = [cand_raws[i] for i in blk_idxs]
        surv_batch = collate_batch(
            surv_raws,
            schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample",
            fixed_dimensions={"I": [pad_len]},
        )
        surv_batch = move_batch_to_device(surv_batch, device)
        surv_batch = model.preprocess_batch_for_generation(surv_batch)
        surv_batch = model.add_clean_samples(surv_batch)
        surv_x_mid = {
            dm: torch.stack([cand_x_mid_cpu[i][dm] for i in blk_idxs], dim=0).to(device, non_blocking=True)
            for dm in model.fm.data_modes
        }

        x_fin, _, info_b = model.fm.partial_simulation(
            batch=surv_batch,
            x=surv_x_mid,
            predict_for_sampling=model.predict_for_sampling,
            recycle_depths=recycle_depths[mid_step:],
            nsteps=nsteps - mid_step,
            ts=ts_b,
            gt=gt_b,
            simulation_step_params=sim_params,
            device=device,
            save_trajectory_every=5,
            dump_noisy_trajectories=False,
            guidance_w=1.0,
        )
        surv_batch["sequence_logits"] = info_b.get("sequence_logits")
        sample_prots = model.sample_formatting(x=x_fin, ret_mode="coors37_n_aatype", batch=surv_batch)
        gen_list = model.format_sample_prots_to_atom_arrays(
            sample_prots, surv_batch, batch_idx=0, insertion_logits=info_b.get("insertion_logits")
        )

        em_bb = compute_flow_emit_masks(surv_batch)["bb_ca"].cpu().numpy()
        true_ca = (surv_batch["x_1"]["bb_ca"].float() * 10.0).cpu().numpy()
        pad_np = surv_batch["padding_mask"].cpu().numpy()
        fin_ca_all = (x_fin["bb_ca"].float() * 10.0).cpu().numpy()
        snaps_b = {int(s["step"]) + mid_step: s for s in info_b.get("trajectory_steps", [])}

        for bi, res in enumerate(gen_list):
            arr_to_ann = res.get("full_array_with_unindexed") or res["generated_atom_array"]
            tok_map = res.get("predicted_insertion_mapping") or {}
            gen_arr = annotate_unindexed_insertion(arr_to_ann, tok_map)
            pfeat = compute_candidate_physics(
                gen_arr,
                regime_info=regime_info,
                full_array_with_unindexed=res.get("full_array_with_unindexed"),
                predicted_insertion_mapping=tok_map,
                device=str(device),
            )
            n_real = int(pad_np[bi].sum())
            coi_m = _extract_coi_tok_mask(surv_raws[bi], n_real)
            em_i = em_bb[bi, :n_real]
            ref_i = true_ca[bi, :n_real]
            fin_i = np.where(em_i[:, None], fin_ca_all[bi, :n_real], ref_i)
            step_cas: dict[int, np.ndarray] = {}
            s15_saved = cand_step15_ca[blk_idxs[bi]]
            if s15_saved is not None and len(s15_saved) == n_real:
                step_cas[15] = s15_saved
            for st_k in (40, 45, 55):
                if st_k in snaps_b:
                    p_raw = (snaps_b[st_k]["x_1"]["bb_ca"][bi, :n_real].float() * 10.0).numpy()
                    step_cas[st_k] = np.where(em_i[:, None], p_raw, ref_i)
            _attach_drift_features(pfeat, step_cas, fin_i, coi_m)
            out_aas.append(gen_arr)
            out_phys.append(pfeat)

    return out_aas, out_phys


def _strip_invariant_checks(pipe: Any) -> Any:
    """Drop ValidateBatchInvariants for Stage-2 scoring so slightly stretched DNA/Enzyme bonds (e.g. 2.13A O3'-P) are never silently dropped."""
    if hasattr(pipe, "transforms"):
        return Compose([_strip_invariant_checks(t) for t in pipe.transforms if type(t).__name__ != "ValidateBatchInvariants"])
    return pipe


def _prepare_score_chunks(
    idxs: list[int],
    pool_aas: list[Any],
    pipeline: Any,
    regime_info: dict[str, Any],
    pad_len: int,
    need_inv: bool,
) -> tuple[list[int], list[dict], list[dict]]:
    good_idxs, fold_chunk, inv_chunk = [], [], []
    for idx in idxs:
        try:
            fi = prepare_folding_item(pool_aas[idx], pipeline, regime_info, example_id=f"f{idx}")
            if int(fi["feats"]["residue_type"].shape[0]) > pad_len:
                continue
            if need_inv:
                ii = prepare_invfold_item(pool_aas[idx], pipeline, example_id=f"i{idx}")
                if int(ii["feats"]["residue_type"].shape[0]) > pad_len:
                    continue
                inv_chunk.append(ii)
            fold_chunk.append(fi)
            good_idxs.append(idx)
        except Exception:
            continue
    return good_idxs, fold_chunk, inv_chunk


def run_unified_search(request: dict, source: Path, output: Path, t_boot: float | None = None) -> None:
    # Account for full subprocess lifetime including Python/PyTorch import overhead!
    t_start = float(t_boot) if t_boot is not None else time.perf_counter()
    count = int(request["num_outputs"])
    seed = int(request["seed"])
    wall_seconds = float(request.get("budget", {}).get("wall_seconds", count * 25.0))
    eff_wall = max(10.0, wall_seconds - 20.0)
    sec_per_slot = wall_seconds / max(count, 1)

    # Budget-safe reserve for two-stage exact Foldseek + K CIF exports
    reserve_s = min(0.25 * eff_wall, max(40.0, min(230.0, 0.04 * eff_wall + 0.45 * count)))
    hard_deadline = t_start + max(8.0, eff_wall - reserve_s)

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("medium")

    rng = np.random.default_rng(seed)
    ca_codes_all, cat_codes_all = load_globular_cath_catalog(rng, ("1", "2", "3"))
    ca_codes_ab, cat_codes_ab = load_globular_cath_catalog(np.random.default_rng(seed + 1009), ("1", "3"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3) if device.type == "cuda" else 16.0

    use_compile = device.type == "cuda" and wall_seconds >= 180.0
    model_dir = Path(os.environ["RFD4_MODEL"])
    nn_overrides = {"torch_compile_mode": "default"} if use_compile else {}
    model = Proteina.from_pretrained(model_dir, device=device, nn_overrides=nn_overrides)
    cutoffs = training_path_length_search_cutoffs(model.cfg_exp)
    cutoff = next(iter(cutoffs)) if len(cutoffs) == 1 else 64
    pipeline = build_design_validation_pipeline(metrics_tags=[], path_length_search_cutoff=cutoff)
    score_pipeline = _strip_invariant_checks(pipeline)
    dataset = DesignProblemDataset(dir_path_or_file_paths=[str(source)], transform=pipeline, num_replicates=1)

    n_probes = 4 if wall_seconds <= 80.0 else 12
    probe_samples = [dataset[0] for _ in range(n_probes)]
    probe_lens = [int(s["feats"]["residue_type"].shape[0]) for s in probe_samples]
    regime_info = detect_regime_from_sample(probe_samples[0])
    regime = regime_info["regime"]
    l_min, l_med, l_max = min(probe_lens), int(np.median(probe_lens)), max(probe_lens)

    if regime == "ppi" and (l_max - l_min) > 25:
        max_tok_cap = (l_max + 4) if (count >= 80 and l_max <= 304) else (int(np.percentile(probe_lens, 75)) + 4)
        len_floor = None
    elif regime == "dna" and (l_max - l_min) > 15:
        max_tok_cap = l_max + 8
        len_floor = max(l_min, l_med - 4)
    else:
        max_tok_cap = l_max + 8
        len_floor = None

    pad_len = ceil16(max(max_tok_cap, l_min))
    # v20: Ablation 14 showed short compact PPI binders (pad_len<=256, e.g. rfd3_pdl1) saturate alpha bundles and
    # gain +20% SubCl (36 vs 30) & +6.3% cl using all-3 CATH classes (1+2+3); larger PPI & DNA keep Class 1+3!
    if regime == "dna" or (regime == "ppi" and pad_len > 256):
        ca_codes, cat_codes = ca_codes_ab, cat_codes_ab
    else:
        ca_codes, cat_codes = ca_codes_all, cat_codes_all
    safe_fallbacks = [s for s in probe_samples if int(s["feats"]["residue_type"].shape[0]) <= pad_len]
    bs = choose_batch_size(pad_len, total_mem_gb)
    if count < bs and wall_seconds <= 200.0:
        bs = max(1, count)
    if not use_compile and pad_len >= 448:
        bs = 1

    sched_name, (f_uncond, f_ca, f_cat), sc_scale_noise = choose_schedule_and_cath_mix(regime_info, sec_per_slot, pad_len, count, wall_seconds)
    model.configure_inference(
        build_gen_inf_cfg(sched_name, sc_scale_noise=sc_scale_noise, t_lim_ode=0.95),
        is_inference=True,
        compress_outputs=False,
    )

    if regime == "ppi":
        reserve_s = min(0.25 * eff_wall, max(45.0, min(230.0, 0.045 * eff_wall + 0.45 * count)))
        hard_deadline = t_start + max(8.0, eff_wall - reserve_s)
    elif regime == "small_molecule":
        # v14: Reserve full ~275s on SM so Foldseek exact -s 4.0 + all ver rounds converge to SubCl=190+ (fixes retinal 10 dups!)
        reserve_s = min(0.25 * eff_wall, max(45.0, min(275.0, 0.055 * eff_wall + 0.55 * count)))
        hard_deadline = t_start + max(8.0, eff_wall - reserve_s)

    inductor_dir: str | None = None
    if use_compile:
        inductor_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"torchinductor_v20s_pid{os.getpid()}")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
        setup_run_compile(inference=True, coordinate_descent_tuning=False)
        model.reserve_shape_cache([pad_len])

    orig_call_nn = model.call_nn
    def _call_nn_bf16(batch: dict[str, torch.Tensor], n_recycle: int) -> dict[str, torch.Tensor]:
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return orig_call_nn(batch, n_recycle=n_recycle)
        return orig_call_nn(batch, n_recycle=n_recycle)
    model.call_nn = _call_nn_bf16  # type: ignore[method-assign]

    rem_after_load = max(10.0, hard_deadline - time.perf_counter())
    if regime == "motif_enzyme":
        gen_frac = 0.72
    elif regime == "dna":
        gen_frac = 0.73
    elif regime == "ppi":
        gen_frac = 0.88
    elif regime == "small_molecule":
        gen_frac = 0.865
    else:
        gen_frac = 0.87
    gen_deadline = time.perf_counter() + gen_frac * rem_after_load
    is_multi_or_macro = (int(regime_info.get("n_lig_chains", 0)) >= 2) or (int(regime_info.get("n_lig_atoms", 0)) >= 65)
    is_polar_lig = float(regime_info.get("lig_polar_frac", 0.0)) >= 0.24
    n_hot_res = int(regime_info.get("n_hot_res", 0))

    # Generous H100-ready ceilings so 3.5-4x faster H100 GPUs utilize the full wall-time budget cleanly
    max_pool = min(max(count * 24, 240), 4800)
    if regime == "dna":
        max_pool = min(max(count * 28, 280), 5600)

    pool_aas: list[Any] = []
    pool_phys: list[dict[str, Any]] = []
    ptrs = [0, 0]  # [ca_ptr, cat_ptr]
    full_batch_times: list[float] = []
    pruned_batch_times: list[float] = []
    n_screened_total = 0

    # Mid-diffusion pruning policy (decided adaptively once Batch 0 + Batch 1 measure steady t_full)
    mid_step = 20
    prune_decided = (wall_seconds < 240.0) or (regime not in ("ppi", "small_molecule", "motif_enzyme", "dna")) or (bs < 2)
    m_in, m_keep = 1, 1
    sched_depths = [d for w, d in SCHEDULES_60[sched_name] for _ in range(w)]
    mid_cost_frac = sum(sched_depths[:mid_step]) / max(1, sum(sched_depths))

    # ================== STAGE 1: OVERSAMPLED DIVERSE + MID-STEP PRUNED GENERATION ==================
    with torch.inference_mode():
        while len(pool_aas) < max_pool:
            now = time.perf_counter()

            # Decide adaptive mid-step pruning ratio once steady t_full is measured (after 2 full batches)
            if not prune_decided and len(full_batch_times) >= 2:
                t_full_steady = float(full_batch_times[1])
                rem_gen = max(0.0, gen_deadline - now)
                est_unpruned_pool = len(pool_aas) + (rem_gen / max(t_full_steady, 0.5)) * bs
                ratio = est_unpruned_pool / max(count, 1)
                if regime == "ppi":
                    if ratio >= 1.55:
                        m_in, m_keep = 3, 2
                elif regime == "small_molecule":
                    if ratio >= 1.85:
                        m_in, m_keep = 3, 2
                elif regime in ("motif_enzyme", "dna"):
                    if ratio >= 1.90:
                        m_in, m_keep = 3, 2
                prune_decided = True

            # Estimate timing for next full batch or pruned superbatch
            if len(full_batch_times) > 1:
                est_full = float(np.median(full_batch_times[1:][-3:]))
            elif len(full_batch_times) == 1:
                est_full = float(full_batch_times[0]) * (0.58 if use_compile else 1.0)
            else:
                est_full = 0.0

            use_prune_now = False
            if prune_decided and m_in > m_keep and (len(pool_aas) + m_keep * bs <= max_pool + bs):
                if pruned_batch_times:
                    est_prune = float(np.median(pruned_batch_times[-3:]))
                else:
                    est_prune = est_full * (m_in * mid_cost_frac + m_keep * (1.0 - mid_cost_frac)) * 1.05
                if now + est_prune * 1.12 <= gen_deadline:
                    use_prune_now = True

            if not use_prune_now:
                if len(pool_aas) >= count:
                    if now + est_full * 1.15 > gen_deadline:
                        break
                elif len(pool_aas) > 0 and (now + est_full * 1.05 > hard_deadline):
                    break

            tb0 = time.perf_counter()
            if use_prune_now:
                raw_chunks = [
                    _draw_conditioned_batch(
                        dataset, bs, max_tok_cap, pad_len, len_floor, safe_fallbacks,
                        regime=regime, rng=rng, f_uncond=f_uncond, f_ca=f_ca,
                        ca_codes=ca_codes, cat_codes=cat_codes, ptrs=ptrs,
                        is_multi_or_macro=is_multi_or_macro, is_polar_lig=is_polar_lig, n_hot_res=n_hot_res,
                    )
                    for _ in range(m_in)
                ]
                n_screened_total += m_in * bs
                new_aas, new_phys = _run_pruned_superbatch(
                    model, raw_chunks, m_keep=m_keep, mid_step=mid_step,
                    pad_len=pad_len, device=device, regime_info=regime_info,
                )
                pruned_batch_times.append(time.perf_counter() - tb0)
            else:
                raw_samples = _draw_conditioned_batch(
                    dataset, bs, max_tok_cap, pad_len, len_floor, safe_fallbacks,
                    regime=regime, rng=rng, f_uncond=f_uncond, f_ca=f_ca,
                    ca_codes=ca_codes, cat_codes=cat_codes, ptrs=ptrs,
                    is_multi_or_macro=is_multi_or_macro, is_polar_lig=is_polar_lig, n_hot_res=n_hot_res,
                )
                n_screened_total += bs
                new_aas, new_phys = _run_full_batch_with_drift(
                    model, raw_samples, pad_len=pad_len, device=device, regime_info=regime_info,
                )
                full_batch_times.append(time.perf_counter() - tb0)

            for ga, pf in zip(new_aas, new_phys):
                pool_aas.append(ga)
                pool_phys.append(pf)
                if len(pool_aas) >= max_pool:
                    break

    t_gen_done = time.perf_counter()
    n_pool = len(pool_aas)

    # ================== STAGE 2: DECOUPLED + COUPLED RFD4 SELF-CONSISTENCY SCORING ==================
    rfd4_scores: list[dict[str, float]] = [{} for _ in range(n_pool)]
    n_rfd4_scored = 0

    if n_pool > count and (hard_deadline - time.perf_counter()) > 10.0:
        model.configure_inference(
            OmegaConf.create({"condition_on_recycle_remaining": True, "args": {"condition_decoder_on_sequence_prediction": False}}),
            is_inference=True,
            compress_outputs=False,
        )

        phys_rank_scores = np.zeros(n_pool, dtype=np.float64)
        for i, pf in enumerate(pool_phys):
            if pf.get("hard_fail", False):
                phys_rank_scores[i] = -1e6
            else:
                cms = float(pf.get("contact_ms_binder", 0.0) or 0.0)
                hb = float(pf.get("inter_hbonds_pair", 0.0) or 0.0)
                hba = float(pf.get("inter_hbonds_atom", 0.0) or 0.0)
                bur = float(pf.get("partner_burial_frac_5A", 0.0) or 0.0)
                base_p = float(pf.get("dna_base_polar_3p5A", 0.0) or 0.0)
                bases_hit = float(pf.get("dna_n_bases_hit", 0.0) or 0.0)
                asn_gln = float(pf.get("if_n_asn_gln", 0.0) or 0.0)
                ac4 = float(pf.get("n_atom_c_4p0", 0.0) or 0.0)
                nif = float(pf.get("n_iface_res", 0.0) or 0.0)
                rg_n = float(pf.get("rg_norm", 2.0) or 2.0)
                hot = float(pf.get("hotspot_obedience", 0.0) or 0.0)
                lpf = float(pf.get("loop_fraction_coi", 0.25) or 0.25)
                if not np.isfinite(cms): cms = 0.0
                if not np.isfinite(hb): hb = 0.0
                if not np.isfinite(hba): hba = 0.0
                if not np.isfinite(bur): bur = 0.0
                if not np.isfinite(rg_n): rg_n = 2.0
                if not np.isfinite(hot): hot = 0.0
                if not np.isfinite(lpf): lpf = 0.25
                if regime == "dna":
                    phys_rank_scores[i] = 3.0 * hb + 1.5 * hba + 2.0 * base_p + 1.5 * bases_hit + 1.5 * asn_gln + 25.0 * bur
                elif regime == "ppi":
                    phys_rank_scores[i] = 0.25 * ac4 + 0.40 * nif + 0.01 * cms + 6.0 * hot - 8.0 * lpf
                elif regime == "small_molecule":
                    phys_rank_scores[i] = 0.45 * nif + 0.01 * cms + 10.0 * bur + 0.8 * hb
                else:
                    phys_rank_scores[i] = 0.01 * cms + 0.5 * hb - 0.1 * rg_n

        valid_order = list(np.argsort(phys_rank_scores)[::-1])
        # Deadline-governed Stage 2A cap (scores full pool on H100 instead of truncating at 2400!)
        cand_to_score = [i for i in valid_order if not pool_phys[i].get("hard_fail", False)]
        if len(cand_to_score) < min(n_pool, count):
            cand_to_score = valid_order[: min(n_pool, count)]

        is_enz = regime == "motif_enzyme"
        is_dna = regime == "dna"
        is_ppi = regime == "ppi"
        is_sm = regime == "small_molecule"
        rem_s2 = max(0.0, hard_deadline - time.perf_counter())
        if is_dna:
            # v14: Stage 2A runs p30 (2 seeds) on 100% of pool (~64%), leaving ~36% (~450s) for Tier-2B c35+d75 + Tier-2C p30b!
            t2b_reserve = min(max(130.0, 2.2 * count), 0.36 * rem_s2)
        elif is_enz:
            t2b_reserve = min(max(115.0, 1.8 * count), 0.30 * rem_s2)
        elif is_ppi:
            t2b_reserve = min(max(115.0, 2.2 * count), 0.58 * rem_s2)
        elif is_sm:
            t2b_reserve = min(max(80.0, 1.8 * count), 0.50 * rem_s2)
        else:
            t2b_reserve = 0.0
        t2a_deadline = hard_deadline - t2b_reserve

        score_batch_times: list[float] = []
        for s_off in range(0, len(cand_to_score), bs):
            est_st = float(np.median(score_batch_times[-3:])) if score_batch_times else 2.5
            if time.perf_counter() + est_st * 1.15 > t2a_deadline:
                break
            ts0 = time.perf_counter()
            raw_idxs = cand_to_score[s_off : s_off + bs]
            idxs, fold_chunk, inv_chunk = _prepare_score_chunks(raw_idxs, pool_aas, score_pipeline, regime_info, pad_len, need_inv=is_enz)
            if not fold_chunk:
                continue
            rn = len(idxs)
            fold_pad = fold_chunk + [fold_chunk[-1]] * (bs - rn) if rn < bs else fold_chunk
            inv_pad = (inv_chunk + [inv_chunk[-1]] * (bs - rn) if rn < bs else inv_chunk) if is_enz else []

            if is_dna:
                # v14 DNA Stage 2A: p30 (2 seeds) on 100% of pool — never filters out 7n5u passers (0.825 AUC)!
                r_p30 = run_partial_ode_chunk(model, fold_pad, pad_len, device, t_bb_start=0.30, nsteps=6, recycle_depths=(6, 5, 4, 3, 2, 2), n_seeds=2, prefix="p30", decode_aa=False)[:rn]
                for j, idx in enumerate(idxs):
                    rfd4_scores[idx].update(r_p30[j])
            elif is_enz:
                r_d40 = run_1step_denoise_chunk(model, fold_pad, pad_len, device, t_bb=0.40, t_lat=0.0, n_recycle=5, n_seeds=2, prefix="d40", decode_aa=False)[:rn]
                r_d75 = run_1step_denoise_chunk(model, fold_pad, pad_len, device, t_bb=0.75, t_lat=0.0, n_recycle=4, n_seeds=2, prefix="d75", decode_aa=True)[:rn]
                r_c35 = run_1step_denoise_chunk(model, fold_pad, pad_len, device, t_bb=0.35, t_lat=0.35, n_recycle=5, n_seeds=2, prefix="c35", decode_aa=True)[:rn]
                r_sn = run_seq_nll_chunk(model, inv_pad, pad_len, device, n_recycle=3)[:rn]
                for j, idx in enumerate(idxs):
                    rfd4_scores[idx].update(r_d40[j])
                    rfd4_scores[idx].update(r_d75[j])
                    rfd4_scores[idx].update(r_c35[j])
                    rfd4_scores[idx].update(r_sn[j])
            else:
                r_d40 = run_1step_denoise_chunk(model, fold_pad, pad_len, device, t_bb=0.40, t_lat=0.0, n_recycle=5, n_seeds=2, prefix="d40", decode_aa=False)[:rn]
                for j, idx in enumerate(idxs):
                    rfd4_scores[idx].update(r_d40[j])

            n_rfd4_scored += rn
            score_batch_times.append(time.perf_counter() - ts0)

        # Tier-2B refinement on top survivors:
        # - Enzyme: 6-step partial ODE (decode_aa=True, 2 seeds, with exact SA_CWI mot_cwi_aa_rmsd!)
        # - DNA: 2-seed c35 + 2-seed d75 on top <=3K survivors (~220s), THEN Tier-2C 2 extra seeds p30b!
        # - PPI & SM: 2-seed coupled c35 + 2-seed high-t d75!
        if (is_enz or is_dna or is_ppi or is_sm) and n_rfd4_scored > count and (hard_deadline - time.perf_counter()) > 12.0:
            prelim_recs = []
            for i in range(n_pool):
                rec = dict(pool_phys[i])
                rec.update(rfd4_scores[i])
                prelim_recs.append(rec)
            _, prelim_probs, prelim_hf = compute_calibrated_probabilities(prelim_recs, regime_info)
            scored_only = [i for i in range(n_pool) if rfd4_scores[i] and not prelim_hf[i]]
            scored_only.sort(key=lambda i: prelim_probs[i], reverse=True)
            if is_dna:
                t2b_cap = min(len(scored_only), max(count * 3, 120))
                t2b_deadline = hard_deadline - min(max(45.0, 1.0 * count), 0.48 * max(0.0, hard_deadline - time.perf_counter()))
            elif is_sm:
                t2b_cap = min(len(scored_only), max(count * 5, 120))
                t2b_deadline = hard_deadline
            else:
                t2b_cap = min(len(scored_only), max(count * 6, 120))
                t2b_deadline = hard_deadline
            t2b_cands = scored_only[:t2b_cap]
            t2b_times: list[float] = []
            for s_off in range(0, len(t2b_cands), bs):
                est_t = float(np.median(t2b_times[-2:])) if t2b_times else 6.0
                if time.perf_counter() + est_t * 1.15 > t2b_deadline:
                    break
                tb_s = time.perf_counter()
                raw_idxs = t2b_cands[s_off : s_off + bs]
                idxs, fold_chunk, _ = _prepare_score_chunks(raw_idxs, pool_aas, score_pipeline, regime_info, pad_len, need_inv=False)
                if not fold_chunk:
                    continue
                rn = len(idxs)
                fold_pad = fold_chunk + [fold_chunk[-1]] * (bs - rn) if rn < bs else fold_chunk
                if is_enz:
                    r_p30 = run_partial_ode_chunk(model, fold_pad, pad_len, device, t_bb_start=0.30, nsteps=6, recycle_depths=(6, 5, 4, 3, 2, 2), n_seeds=2, prefix="p30", decode_aa=True)[:rn]
                    for j, idx in enumerate(idxs):
                        rfd4_scores[idx].update(r_p30[j])
                else:
                    # DNA, PPI, SM all run ultra-fast coupled c35 + high-t d75!
                    r_c35 = run_1step_denoise_chunk(model, fold_pad, pad_len, device, t_bb=0.35, t_lat=0.35, n_recycle=5, n_seeds=2, prefix="c35", decode_aa=False)[:rn]
                    r_d75 = run_1step_denoise_chunk(model, fold_pad, pad_len, device, t_bb=0.75, t_lat=0.0, n_recycle=4, n_seeds=2, prefix="d75", decode_aa=False)[:rn]
                    for j, idx in enumerate(idxs):
                        rfd4_scores[idx].update(r_c35[j])
                        rfd4_scores[idx].update(r_d75[j])
                t2b_times.append(time.perf_counter() - tb_s)

            # DNA Tier-2C: 2 extra p30b seeds (total 4 seeds p30 + 2 c35 + 2 d75!) on top survivors with remaining Stage 2 time!
            if is_dna and (hard_deadline - time.perf_counter()) > 15.0:
                p2_recs = []
                for i in range(n_pool):
                    rec = dict(pool_phys[i])
                    rec.update(rfd4_scores[i])
                    p2_recs.append(rec)
                _, p2_probs, p2_hf = compute_calibrated_probabilities(p2_recs, regime_info)
                t2c_cands = [i for i in range(n_pool) if rfd4_scores[i] and not p2_hf[i]]
                t2c_cands.sort(key=lambda i: p2_probs[i], reverse=True)
                t2c_cands = t2c_cands[: min(len(t2c_cands), max(count * 3, 80))]
                t2c_times: list[float] = []
                for s_off in range(0, len(t2c_cands), bs):
                    est_t = float(np.median(t2c_times[-2:])) if t2c_times else 12.0
                    if time.perf_counter() + est_t * 1.15 > hard_deadline:
                        break
                    tc_s = time.perf_counter()
                    raw_idxs = t2c_cands[s_off : s_off + bs]
                    idxs, fold_chunk, _ = _prepare_score_chunks(raw_idxs, pool_aas, score_pipeline, regime_info, pad_len, need_inv=False)
                    if not fold_chunk:
                        continue
                    rn = len(idxs)
                    fold_pad = fold_chunk + [fold_chunk[-1]] * (bs - rn) if rn < bs else fold_chunk
                    r_p30b = run_partial_ode_chunk(model, fold_pad, pad_len, device, t_bb_start=0.30, nsteps=6, recycle_depths=(6, 5, 4, 3, 2, 2), n_seeds=2, prefix="p30b", decode_aa=False)[:rn]
                    for j, idx in enumerate(idxs):
                        rfd4_scores[idx].update(r_p30b[j])
                    t2c_times.append(time.perf_counter() - tc_s)

    t_score_done = time.perf_counter()

    records: list[dict[str, Any]] = []
    for i in range(n_pool):
        rec = dict(pool_phys[i])
        rec.update(rfd4_scores[i])
        rec["_unscored"] = (n_rfd4_scored >= count and not rfd4_scores[i])
        records.append(rec)

    norm_scores, probs, hard_fail = compute_calibrated_probabilities(records, regime_info)
    if n_rfd4_scored >= count:
        for i, r in enumerate(records):
            if r.get("_unscored", False):
                probs[i] *= 0.10

    # ================== STAGE 3: ZERO-TIMEOUT TWO-STAGE EXACT FOLDSEEK HYPEREDGE + BOUNDED HUB-ELIMINATION SELECTION ==================
    if regime == "dna":
        sel_soft_tm, sel_soft_w, sel_rho = 0.48, 0.15, 0.00
    elif regime == "ppi":
        sel_soft_tm, sel_soft_w, sel_rho = 0.45, 0.40, 0.48
    elif regime == "motif_enzyme":
        sel_soft_tm, sel_soft_w, sel_rho = 0.45, 0.50, 0.62
    else:
        sel_soft_tm, sel_soft_w, sel_rho = 0.45, 0.55, 0.72

    if n_pool > count:
        io_margin = min(0.45 * reserve_s, max(30.0, 0.38 * count))
        fs_deadline = max(time.perf_counter() + 8.0, t_start + eff_wall - io_margin)
        selected_idxs, n_sel_clusters, n_analyzed = select_diverse_conflict_graph(
            pool_aas, probs, k=count, hard_fail=hard_fail,
            hard_tm=0.50, soft_tm=sel_soft_tm, soft_weight=sel_soft_w, rho_hard=sel_rho,
            threads=None, deadline=fs_deadline,
        )
    else:
        selected_idxs = list(range(n_pool))
        n_sel_clusters, n_analyzed = n_pool, n_pool

    if selected_idxs and len(selected_idxs) < count:
        selected_idxs = [selected_idxs[i % len(selected_idxs)] for i in range(count)]

    output.mkdir(parents=True, exist_ok=True)
    for slot_idx, pool_i in enumerate(selected_idxs[:count]):
        aligned = align_atom_array_to_input_frame(pool_aas[pool_i])
        to_cif_file(aligned, str(output / f"slot-{slot_idx:06d}.cif"))

    if inductor_dir and os.path.isdir(inductor_dir):
        shutil.rmtree(inductor_dir, ignore_errors=True)

    t_end = time.perf_counter()
    print(
        f"[v20_unified_search] regime={regime} sched={sched_name} noise={sc_scale_noise:.2f} K={count} "
        f"prune={m_in}->{m_keep} screened={n_screened_total} pool={n_pool} "
        f"scored={n_rfd4_scored} ver_cl={n_sel_clusters}/{n_analyzed} pad={pad_len} bs={bs} "
        f"wall={wall_seconds:.0f}s elapsed={t_end-t_start:.1f}s "
        f"(gen={t_gen_done-t_start:.1f}s score={t_score_done-t_gen_done:.1f}s sel+io={t_end-t_score_done:.1f}s)",
        file=sys.stderr,
    )
