"""Unified RFD4-Proteina v19 Hyper-Turbo engine:
1. Fast meta-device model loading + exact non-persistent buffer restoration (`allowed_residue_types`).
2. Hyper-Turbo BF16/FP16 Triton + cuBLAS TurboTrunkEngine (fused register-resident p4+gate+transpose +
   8-aligned pad8 BMM + int64-safe pointers + RMSNorm-folded shared-z PairBiasAttention + static caches).
3. Exact 10x-accelerated vectorized AtomArray coordinate transfer (`fast_format.py`) + overlapped CPU physics.
4. Proven v13_turbo_v8 algorithmic schedule: 60 steps, tail_steps=10, warm_from=2, 68p, sc50 x1 + sc25 x2 (NO a50!).
"""
from __future__ import annotations

import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.modules.setdefault("cuequivariance_torch", None)
sys.modules.setdefault("cuequivariance_ops_torch", None)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np
import torch
from omegaconf import OmegaConf

from fast_format import fast_format_sample_prots_to_atom_arrays
from fast_triton import TurboTrunkEngine
from scorer import compute_candidate_cpu_physics


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scale_depths_to_budget(depths: list[int], target_total_passes: int) -> list[int]:
    nsteps = len(depths)
    cur = sum(depths)
    if target_total_passes >= cur:
        return list(depths)
    if target_total_passes <= nsteps:
        return [1] * nsteps
    excess_budget = target_total_passes - nsteps
    excess_cur = cur - nsteps
    if excess_cur <= 0:
        return [1] * nsteps
    ratio = excess_budget / excess_cur
    scaled = [1 + int(math.floor((d - 1) * ratio)) for d in depths]
    rem = target_total_passes - sum(scaled)
    fracs = sorted(
        range(nsteps),
        key=lambda i: (((depths[i] - 1) * ratio) - math.floor((depths[i] - 1) * ratio), depths[i]),
        reverse=True,
    )
    for i in fracs[: max(0, rem)]:
        scaled[i] += 1
    return scaled


def make_inference_cfg(nsteps: int = 60, tail_steps: int = 10, sc_scale_noise: float = 1.0) -> Any:
    return OmegaConf.create({
        "n_recycle": 0,
        "n_recycle_schedule": [[int(nsteps), 1]],
        "condition_on_recycle_remaining": True,
        "args": {
            "nsteps": int(nsteps),
            "condition_decoder_on_sequence_prediction": True,
            "guidance_w": 1.0,
        },
        "model": {
            "bb_ca": {
                "schedule": {
                    "mode": "log", "p": 2.0, "tail_steps": int(tail_steps),
                    "tail_step_multiplier": 2 if tail_steps > 0 else 1,
                },
                "gt": {"mode": "1/t", "p": 1.0, "clamp_val": None},
                "simulation_step_params": {
                    "sampling_mode": "vf_tsr", "sc_scale_noise": float(sc_scale_noise),
                    "t_lim_ode": 0.95, "t_lim_ode_below": 0.02,
                    "center_every_step": False, "tsr_k": 16.0, "tsr_sigma": 3.0,
                },
            },
            "local_latents": {
                "schedule": {
                    "mode": "power", "p": 2.0, "tail_steps": int(tail_steps),
                    "tail_step_multiplier": 2 if tail_steps > 0 else 1,
                },
                "gt": {"mode": "tan", "p": 1.0, "clamp_val": None},
                "simulation_step_params": {
                    "sampling_mode": "vf_tsr", "sc_scale_noise": 0.70 * float(sc_scale_noise),
                    "t_lim_ode": 0.85, "t_lim_ode_below": 0.02,
                    "center_every_step": False, "tsr_k": 8.0, "tsr_sigma": 12.0,
                },
            },
        },
    })


def load_model(model_dir: Path, device: str = "cuda") -> Any:
    torch.set_float32_matmul_precision("medium")
    import rfproteina.nn.modules.openfold_modules.primitives as of_prim
    from rfproteina.proteina import Proteina
    from rfproteina.utils.hub import load_pretrained_bundle

    orig_trunc = of_prim.trunc_normal_init_
    try:
        of_prim.trunc_normal_init_ = lambda *a, **kw: None
        payload, state = load_pretrained_bundle(model_dir)
        cfg = payload["config"]
        cfg.update({
            "run_name_": "pretrained",
            "autoencoder_ckpt_path": None,
            "precision": "32",
            "metrics": None,
            "datasets": {"train": {}, "val": {}},
            "log": {"step_log_frequency": 100},
        })
        with torch.device("meta"):
            model = Proteina(OmegaConf.create(cfg), load_training_metrics=False)
        model.load_state_dict(state, strict=True, assign=True)
        for name, buf in list(model.named_buffers()):
            if buf.is_meta:
                parts = name.split(".")
                mod = model
                for p in parts[:-1]:
                    mod = getattr(mod, p)
                setattr(mod, parts[-1], torch.zeros(buf.shape, dtype=buf.dtype, device=device))
        model = model.to(device).eval()
        if getattr(model, "autoencoder", None) is not None and hasattr(model.autoencoder, "decoder"):
            from rfproteina.partial_autoencoder.decoder import get_allowed_residue_type_mask
            model.autoencoder.decoder.allowed_residue_types.copy_(get_allowed_residue_type_mask(device=device))
    except Exception:
        of_prim.trunc_normal_init_ = orig_trunc
        model = Proteina.from_pretrained(model_dir, device=device).eval()
    finally:
        of_prim.trunc_normal_init_ = orig_trunc

    model._turbo = TurboTrunkEngine(model.nn)
    return model


def parse_cif_once(source: Path, path_length_search_cutoff: int = 64) -> tuple[Any, Any, dict, str]:
    from atomworks.io.parser import parse
    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.utils.parse_presets import ANNOTATED_CIF
    from rfproteina.utils.structure_files import structure_file_stem

    pipeline = build_design_validation_pipeline(
        metrics_tags=[], path_length_search_cutoff=path_length_search_cutoff
    )
    parsed = parse(source, config=ANNOTATED_CIF)
    base_atom_array = parsed["assemblies"]["1"][0]
    base_template = {k: v for k, v in parsed.items() if k not in ("asym_unit", "assemblies")}
    base_id = structure_file_stem(source)
    return pipeline, base_atom_array, base_template, base_id


def _make_fast_pipeline(pipeline: Any) -> Any:
    from atomworks.ml.transforms.base import Compose
    from rfproteina.transforms.invariants import ValidateBatchInvariants

    fast_transforms = [t for t in pipeline.transforms if not isinstance(t, ValidateBatchInvariants)]
    return Compose(fast_transforms, track_rng_state=getattr(pipeline, "track_rng_state", False))


def make_replicates_from_parsed(
    source: Path,
    pipeline: Any,
    base_atom_array: Any,
    base_template: dict,
    base_id: str,
    start_rep: int,
    count: int,
) -> list[dict]:
    from atomworks.ml.transforms.base import TransformedDict

    fast_pipeline = _make_fast_pipeline(pipeline)
    items = []
    for rep in range(start_rep, start_rep + count):
        data = copy.deepcopy(base_template)
        data["atom_array"] = base_atom_array.copy()
        data["example_id"] = f"{base_id}_rep{rep}"
        data["task"] = base_id
        data = TransformedDict(data)
        data = pipeline(data) if rep == 0 else fast_pipeline(data)
        data["specification"] = {"input_cif": source}
        data["_orig_rep"] = rep
        items.append(data)
    return items


def max_batch_for_tokens(ntok: int) -> int:
    vram_gb = 48.0
    if torch.cuda.is_available():
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        except Exception:
            pass
    scale = min(1.0, max(0.45, vram_gb / 44.0))
    if ntok <= 210:
        cap = 28
    elif ntok <= 290:
        cap = 16
    elif ntok <= 390:
        cap = 12
    elif ntok <= 490:
        cap = 8
    elif ntok <= 640:
        cap = 4
    else:
        cap = 2
    return max(2, int(cap * scale))


def batch_work_cost(sz: int, max_tok: int) -> float:
    fixed_bs = max(3.0, min(16.0, ((240.0 / max(100.0, float(max_tok))) ** 2.0) * 6.0))
    return (float(sz) + fixed_bs) * ((float(max_tok) ** 3) + 300.0 * (float(max_tok) ** 2))


def plan_sorted_batches(items: list[dict]) -> list[list[dict]]:
    from atomworks.ml.utils.token import get_token_count

    n = len(items)
    if n == 0:
        return []
    indexed = sorted(items, key=lambda it: get_token_count(it["atom_array"]))
    toks = [get_token_count(it["atom_array"]) for it in indexed]
    if toks[0] == toks[-1]:
        mcap = max_batch_for_tokens(toks[-1])
        n_batches = max(1, math.ceil(n / mcap))
        base, rem = divmod(n, n_batches)
        batches, pos = [], 0
        for b in range(n_batches):
            sz = base + (1 if b < rem else 0)
            batches.append(indexed[pos : pos + sz])
            pos += sz
        return batches

    INF = float("inf")
    dp = [INF] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        max_tok = toks[i - 1]
        mcap = max_batch_for_tokens(max_tok)
        for sz in range(1, min(i, mcap) + 1):
            cost = dp[i - sz] + batch_work_cost(sz, max_tok)
            if cost < dp[i]:
                dp[i] = cost
                prev[i] = i - sz

    batches = []
    cur = n
    while cur > 0:
        p = prev[cur]
        batches.append(indexed[p:cur])
        cur = p
    batches.reverse()
    return batches


def _np_kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    if P.shape[0] < 3:
        return float("nan")
    p = P.astype(np.float64, copy=False)
    q = Q.astype(np.float64, copy=False)
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(pc.T @ qc)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ D @ U.T
    return float(np.sqrt(((pc @ R.T - qc) ** 2).sum(axis=-1).mean() + 1e-12))


def _np_aligned_token_errors(P_al: np.ndarray, Q_al: np.ndarray, P_ev: np.ndarray, Q_ev: np.ndarray) -> np.ndarray:
    pa = P_al.astype(np.float64, copy=False)
    qa = Q_al.astype(np.float64, copy=False)
    pe = P_ev.astype(np.float64, copy=False)
    qe = Q_ev.astype(np.float64, copy=False)
    mp = pa.mean(axis=0, keepdims=True)
    mq = qa.mean(axis=0, keepdims=True)
    pc, qc = pa - mp, qa - mq
    U, _, Vt = np.linalg.svd(pc.T @ qc)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ D @ U.T
    pe_rot = (pe - mp) @ R.T + mq
    return np.sqrt(((pe_rot - qe) ** 2).sum(axis=-1) + 1e-12)


def _np_aligned_rmsd(P_al: np.ndarray, Q_al: np.ndarray, P_ev: np.ndarray, Q_ev: np.ndarray) -> float:
    if P_al.shape[0] < 3 or P_ev.shape[0] == 0:
        return float("nan")
    errs = _np_aligned_token_errors(P_al, Q_al, P_ev, Q_ev)
    return float(np.sqrt((errs ** 2).mean() + 1e-12))


def _compute_sc_metrics_from_cpu_payload(payload: tuple) -> list[dict[str, float]]:
    """Compute exact SC probe Kabsch/quantile metrics on CPU inside fmt_pool (21x faster & zero GPU stall)."""
    p50_list, p25_list, t_bb, coi_tok, part_tok, pad_mask = payload
    ns = t_bb.shape[0]
    out_metrics: list[dict[str, float]] = []
    for i in range(ns):
        cm = coi_tok[i]
        pm = part_tok[i]
        pmask = pad_mask[i]
        has_both = bool(cm.any() and pm.any())
        if has_both:
            ci_idx = np.flatnonzero(cm)
            pi_idx = np.flatnonzero(pm)
            diff = t_bb[i, ci_idx][:, None, :] - t_bb[i, pi_idx][None, :, :]
            dmat = np.sqrt((diff * diff).sum(axis=-1) + 1e-12)
            min_d = dmat.min(axis=1)
            near = min_d < 10.0
            if int(near.sum()) < 4:
                k_if = min(8, len(min_d))
                near = np.zeros_like(near)
                near[np.argpartition(min_d, k_if - 1)[:k_if]] = True
            if_idx = ci_idx[near]

            flat = dmat.reshape(-1)
            k_p = min(40, flat.size)
            top_p = np.argpartition(flat, k_p - 1)[:k_p]
            c_sel = ci_idx[top_p // dmat.shape[1]]
            p_sel = pi_idx[top_p % dmat.shape[1]]
            d_ref = flat[top_p]
            cp = (c_sel, p_sel, d_ref)
        else:
            if_idx = np.empty(0, dtype=np.intp)
            cp = None

        m: dict[str, float] = {
            "sc50_iface_err_p15": float("nan"),
            "sc50_pair_dist_err_p20": float("nan"),
            "sc50_part_align_coi": float("nan"),
            "sc50_coi_align_part": float("nan"),
            "sc50_self_rmsd": float("nan"),
            "sc50_ens_pa_coi": float("nan"),
            "sc50_ens_complex": float("nan"),
            "sc25_iface_err_p15": float("nan"),
            "sc25_coi_align_part": float("nan"),
            "sc25_pair_dist_err_p20": float("nan"),
            "sc25_complex_rmsd": float("nan"),
            "sc25_ens_pa_coi": float("nan"),
            "sc25_ens_complex": float("nan"),
            "sc25_self_rmsd": float("nan"),
        }

        has_pm3 = bool(pm.sum() >= 3 and cm.any())
        pa50s, ca50s, if50s, pd50s, s50s = [], [], [], [], []
        for p50 in p50_list:
            s50s.append(_np_kabsch_rmsd(p50[i, cm], t_bb[i, cm]))
            if has_pm3:
                pa50s.append(_np_aligned_rmsd(p50[i, pm], t_bb[i, pm], p50[i, cm], t_bb[i, cm]))
                ca50s.append(_np_aligned_rmsd(p50[i, cm], t_bb[i, cm], p50[i, pm], t_bb[i, pm]))
                if len(if_idx) > 0:
                    e50 = _np_aligned_token_errors(p50[i, pm], t_bb[i, pm], p50[i, if_idx], t_bb[i, if_idx])
                    if50s.append(float(np.quantile(e50, 0.15)))
            if cp is not None:
                c_sel, p_sel, d_ref = cp
                d_pred50 = np.sqrt(((p50[i, c_sel] - p50[i, p_sel]) ** 2).sum(axis=-1) + 1e-12)
                pd50s.append(float(np.quantile(np.abs(d_pred50 - d_ref), 0.20)))
        if pa50s: m["sc50_part_align_coi"] = float(np.nanmean(pa50s))
        if ca50s: m["sc50_coi_align_part"] = float(np.nanmean(ca50s))
        if if50s: m["sc50_iface_err_p15"] = float(np.nanmean(if50s))
        if pd50s: m["sc50_pair_dist_err_p20"] = float(np.nanmean(pd50s))
        if s50s:  m["sc50_self_rmsd"] = float(np.nanmean(s50s))
        if len(p50_list) >= 2:
            qA, qB = p50_list[0], p50_list[1]
            m["sc50_ens_complex"] = _np_kabsch_rmsd(qA[i, pmask], qB[i, pmask])
            if has_pm3:
                m["sc50_ens_pa_coi"] = _np_aligned_rmsd(qA[i, pm], qB[i, pm], qA[i, cm], qB[i, cm])

        ca25s, pd25s, s25s, if25s, cx25s = [], [], [], [], []
        for p25 in p25_list:
            s25s.append(_np_kabsch_rmsd(p25[i, cm], t_bb[i, cm]))
            cx25s.append(_np_kabsch_rmsd(p25[i, pmask], t_bb[i, pmask]))
            if has_pm3:
                ca25s.append(_np_aligned_rmsd(p25[i, cm], t_bb[i, cm], p25[i, pm], t_bb[i, pm]))
                if len(if_idx) > 0:
                    e25 = _np_aligned_token_errors(p25[i, pm], t_bb[i, pm], p25[i, if_idx], t_bb[i, if_idx])
                    if25s.append(float(np.quantile(e25, 0.15)))
            if cp is not None:
                c_sel, p_sel, d_ref = cp
                d_pred = np.sqrt(((p25[i, c_sel] - p25[i, p_sel]) ** 2).sum(axis=-1) + 1e-12)
                pd25s.append(float(np.quantile(np.abs(d_pred - d_ref), 0.20)))
        if ca25s: m["sc25_coi_align_part"] = float(np.nanmean(ca25s))
        if if25s: m["sc25_iface_err_p15"] = float(np.nanmean(if25s))
        if pd25s: m["sc25_pair_dist_err_p20"] = float(np.nanmean(pd25s))
        if s25s:  m["sc25_self_rmsd"] = float(np.nanmean(s25s))
        if cx25s: m["sc25_complex_rmsd"] = float(np.nanmean(cx25s))

        if len(p25_list) >= 2:
            pA, pB = p25_list[0], p25_list[1]
            m["sc25_ens_complex"] = _np_kabsch_rmsd(pA[i, pmask], pB[i, pmask])
            if has_pm3:
                m["sc25_ens_pa_coi"] = _np_aligned_rmsd(pA[i, pm], pB[i, pm], pA[i, cm], pB[i, cm])
        out_metrics.append(m)
    return out_metrics


def _run_inplace_sc_probes_gpu_payload(
    model: Any,
    batch: dict,
    chunk: list[dict],
    x: dict[str, torch.Tensor],
    sample_prots: dict[str, torch.Tensor],
    flow_emit: dict[str, torch.Tensor],
    cache: dict[str, Any],
    n_sc25_seeds: int = 2,
) -> tuple:
    from atomworks.ml.conditions import C_SEQ
    from atomworks.ml.utils.token import get_token_starts
    from rfproteina.conditions import SEQUENCE_PROBABILITY_CONDITIONS
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
    from rfproteina.utils.chain import get_chain_of_interest

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(model.device) if torch.cuda.is_available() else None
    try:
        device = model.device
        turbo: TurboTrunkEngine = model._turbo
        pad_mask = batch["padding_mask"]
        ns, ntok = pad_mask.shape
        res_type = sample_prots["residue_type"].long()

        coi_np = np.zeros((ns, ntok), dtype=bool)
        for i, it in enumerate(chunk):
            aa = it["atom_array"]
            tstarts = get_token_starts(aa)
            coi_id, _ = get_chain_of_interest(aa)
            cids = aa.get_annotation("chain_iid") if "chain_iid" in aa.get_annotation_categories() else aa.chain_id
            m_arr = (cids[tstarts] == coi_id)
            L = min(ntok, len(m_arr))
            coi_np[i, :L] = m_arr[:L]
        pad_np = pad_mask.detach().cpu().numpy().astype(bool, copy=False)
        coi_np &= pad_np
        part_np = pad_np & ~coi_np

        x1_bb = torch.where(flow_emit["bb_ca"][..., None], x["bb_ca"].float(), batch["coords_nm"][:, :, 1, :].float())
        x1_lat = x["local_latents"].float()
        t_bb = x1_bb * 10.0

        b_sc = dict(batch)
        b_sc[C_SEQ.full_name] = torch.where(pad_mask & (res_type >= 0), res_type, batch[C_SEQ.full_name])
        nan_val = torch.tensor(float("nan"), dtype=torch.float32, device=device)
        for cond in SEQUENCE_PROBABILITY_CONDITIONS:
            tid = UNIFIED_ATOM37_ENCODING.token_to_idx[cond.token_name]
            b_sc[cond.full_name] = torch.where(pad_mask, (res_type == tid).to(torch.float32), nan_val)

        em = flow_emit["bb_ca"]
        em_cnt = em.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
        em_lat = flow_emit["local_latents"]

        def run_t(t_val: float, p_seed: int) -> torch.Tensor:
            g = torch.Generator(device=device).manual_seed(p_seed)
            eps_bb = torch.randn(x1_bb.shape, device=device, generator=g) * em[..., None]
            eps_bb = (eps_bb - (eps_bb.sum(dim=1, keepdim=True) / em_cnt)) * em[..., None]
            eps_lat = torch.randn(x1_lat.shape, device=device, generator=g) * em_lat[..., None]
            xt_bb = ((1.0 - t_val) * eps_bb + t_val * x1_bb) * em[..., None]
            xt_lat = ((1.0 - t_val) * eps_lat + t_val * x1_lat) * em_lat[..., None]
            b_sc["x_t"] = {"bb_ca": xt_bb, "local_latents": xt_lat}
            b_sc["t"] = {
                "bb_ca": torch.full((ns,), t_val, device=device),
                "local_latents": torch.full((ns,), t_val, device=device),
            }
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nn_sc, _ = turbo.forward_nn_warm(b_sc, n_recycle=2, prev_state=None, cache=cache, compute_aux_heads=False)
                nn_sc = model.fm.nn_out_add_clean_sample_prediction(b_sc, nn_sc)
            p_bb = nn_sc["bb_ca"]["x_1"].float() * 10.0
            return torch.where(em[..., None], p_bb, t_bb)

        p25_list = [run_t(0.25, 303 + 101 * s) for s in range(max(1, n_sc25_seeds))]
        n_sc50 = 2 if n_sc25_seeds >= 2 else 1
        p50_list = [run_t(0.50, 505 + 102 * s) for s in range(n_sc50)]

        # Single batched CPU copy (~3 MB) — Kabsch/quantiles run overlapped in fmt_pool!
        p50_cpu = [p.detach().cpu().numpy() for p in p50_list]
        p25_cpu = [p.detach().cpu().numpy() for p in p25_list]
        t_bb_cpu = t_bb.detach().cpu().numpy()
        return (p50_cpu, p25_cpu, t_bb_cpu, coi_np, part_np, pad_np)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, model.device)


def run_batch_warm_and_score(
    model: Any,
    chunk: list[dict],
    depths: list[int],
    *,
    warm_from: int = 2,
    run_sc_probes: bool = True,
    n_sc25_seeds: int = 2,
    deadline: float | None = None,
    remaining_work_after: float = 0.0,
    this_batch_work: float = 1.0,
) -> tuple[Any, float]:
    from rfproteina.datapipes.collate import collate_batch
    from rfproteina.flow_matching.product_space_flow_matcher import extract_groups

    collated = collate_batch(chunk, schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample")
    batch = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in collated.items()}
    for alias in ("atom_array_batch", "example_id_batch", "task_batch", "metrics_tags_batch", "specification_batch"):
        if alias in collated:
            batch[alias] = collated[alias]
    batch = model.preprocess_batch_for_generation(batch)

    turbo: TurboTrunkEngine = model._turbo
    cache = turbo.prepare_batch_cache(batch)
    flow_emit = cache["emit_masks"]

    nsamples = batch["coords_nm"].shape[0]
    n = batch["padding_mask"].shape[1]
    device = model.device
    nsteps = len(depths)
    sampling_model_args = model.inf_cfg.model
    ssp = {dm: sampling_model_args[dm]["simulation_step_params"] for dm in model.fm.data_modes}
    ts, gt = model.fm.sample_schedule(nsteps=nsteps, sampling_model_args=sampling_model_args)

    x = model.fm.sample_noise(
        n, shape=(nsamples,), device=device, emit_masks=flow_emit,
        training=False, coord_cond_mask=batch.get("coord_cond_mask"), groups=extract_groups(batch),
    )
    x = model.fm.apply_flow_emit_masks(x, batch)

    cur_depths = list(depths)
    prev_state = None
    passes_done = 0.0
    t_sim_start = time.monotonic()
    nn_out = None
    early_stopped = False

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for step in range(nsteps):
            t = {dm: ts[dm][step] * torch.ones(nsamples, device=device) for dm in model.fm.data_modes}
            dt = {dm: ts[dm][step + 1] - ts[dm][step] for dm in model.fm.data_modes}
            gt_step = {dm: gt[dm][step] for dm in model.fm.data_modes}
            batch["x_t"] = x
            batch["t"] = t

            d_here = cur_depths[step]
            use_warm = (warm_from is not None and step >= warm_from)
            is_last = (step == nsteps - 1)
            need_aux = is_last or (deadline is not None and step >= 10 and time.monotonic() >= deadline - 2.0)

            nn_out, new_state = turbo.forward_nn_warm(
                batch, n_recycle=d_here,
                prev_state=prev_state if use_warm else None,
                cache=cache,
                compute_aux_heads=need_aux,
            )
            if warm_from is not None:
                prev_state = new_state
            nn_out = model.fm.nn_out_add_clean_sample_prediction(batch, nn_out)
            for dm in model.fm.data_modes:
                nn_out[dm]["v_guided"] = nn_out[dm]["v"]

            x = model.fm.simulation_step(
                x_t=x, nn_out=nn_out, t=t, dt=dt, gt=gt_step,
                emit_masks=flow_emit, simulation_step_params=ssp,
            )
            x = model.fm.apply_flow_emit_masks(x, batch)
            passes_done += float(d_here)

            if deadline is not None and step >= 10 and not is_last and time.monotonic() >= deadline:
                x = {
                    dm: torch.where(flow_emit[dm][..., None], nn_out[dm]["x_1"], x[dm])
                    for dm in model.fm.data_modes
                }
                x = model.fm.apply_flow_emit_masks(x, batch)
                if "sequence" not in nn_out:
                    s_cur = prev_state[0]
                    seq_mask = batch["padding_mask"]
                    if model.nn.sequence_readout_enabled:
                        nn_out["sequence"] = {"logits": model.nn.sequence_readout(s_cur) * seq_mask[..., None]}
                    q = model.nn.insertion_q_proj(s_cur)
                    k = model.nn.insertion_k_proj(s_cur)
                    nn_out["insertion"] = {"logits": torch.bmm(q, k.transpose(1, 2)) * model.nn._insertion_head_scale}
                early_stopped = True
                break

            if deadline is not None and (step == 3 or (step > 3 and step % 10 == 0)):
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t_sim_start
                sec_per_pass = elapsed / max(1e-3, passes_done)
                rem_steps = nsteps - step - 1
                rem_time = deadline - time.monotonic()
                if rem_steps > 0:
                    frac_this = this_batch_work / max(1e-9, this_batch_work + remaining_work_after)
                    rem_passes_allowed = int((rem_time * frac_this) / max(1e-6, sec_per_pass))
                    if rem_passes_allowed < sum(cur_depths[step + 1:]):
                        cur_depths[step + 1:] = scale_depths_to_budget(
                            cur_depths[step + 1:], max(rem_steps, rem_passes_allowed)
                        )

        batch["sequence_logits"] = nn_out.get("sequence", {}).get("logits") if nn_out is not None else None
        ins_logits = nn_out.get("insertion", {}).get("logits") if nn_out is not None else None
        sample_prots = model.sample_formatting(x=x, ret_mode="coors37_n_aatype", batch=batch)

    sc_payload = None
    if run_sc_probes and not early_stopped and (deadline is None or (deadline - time.monotonic()) > 4.0):
        sc_payload = _run_inplace_sc_probes_gpu_payload(
            model, batch, chunk, x, sample_prots, flow_emit, cache,
            n_sc25_seeds=n_sc25_seeds,
        )
        passes_done += 2.0 * (max(1, n_sc25_seeds) + (2 if n_sc25_seeds >= 2 else 1))

    torch.cuda.synchronize()
    total_sim_s = time.monotonic() - t_sim_start
    sec_per_pass_unit = total_sim_s / max(1e-9, passes_done * this_batch_work)

    sp_cpu = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in sample_prots.items()}
    ins_cpu = ins_logits.detach().cpu() if ins_logits is not None else None
    batch_meta = {
        k: batch[k]
        for k in ("atom_array_batch", "atom_array", "example_id_batch")
        if k in batch
    }
    do_cpu_phys = bool(run_sc_probes)

    def _format_fn() -> tuple[list[dict], list[dict[str, float]], list[dict[str, float]]]:
        results = fast_format_sample_prots_to_atom_arrays(
            sp_cpu, batch_meta, insertion_logits=ins_cpu
        )
        cpu_phys = [compute_candidate_cpu_physics(r) if do_cpu_phys else {} for r in results]
        sc_metrics = (
            _compute_sc_metrics_from_cpu_payload(sc_payload)
            if sc_payload is not None
            else [{} for _ in range(len(results))]
        )
        return results, cpu_phys, sc_metrics

    return _format_fn, sec_per_pass_unit


def export_atom_array_to_cif(result: dict, out_path: Path) -> None:
    from atomworks.io.utils.io_utils import to_cif_file
    from rfproteina.transforms.unindexing import annotate_unindexed_insertion
    from rfproteina.transforms.utils.conditioning_utils import align_atom_array_to_input_frame

    array_to_annotate = result.get("full_array_with_unindexed") or result["generated_atom_array"]
    token_mapping = result.get("predicted_insertion_mapping") or {}
    generated_array = annotate_unindexed_insertion(array_to_annotate, token_mapping)
    to_cif_file(align_atom_array_to_input_frame(generated_array), out_path)
