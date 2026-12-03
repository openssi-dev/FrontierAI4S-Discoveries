"""Self-contained physics, geometry, and frozen-RFD4 decoupled/coupled self-consistency scoring (v20)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from atomworks.io.utils.annotator import ensure_annotations, remove_annotations
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.io.utils.selection import get_residue_starts
from atomworks.ml.conditions import C_CRD, C_CTR, C_IDX, C_NTR, C_SEQ
from atomworks.ml.utils.token import get_token_starts
from biotite.structure import AtomArray, annotate_sse
from scipy.spatial.distance import cdist

from rfproteina.conditions import (
    C_CATH,
    C_CENTROID,
    C_CRDGRP,
    C_HB,
    C_HOT,
    C_HPHOB,
    C_IDXGRP,
    C_INTCRD,
    C_MCOORD,
    C_NA_SS_STATE,
    C_PICATION,
    C_PISTACK,
    C_RAS,
    C_SALT,
    C_SEC,
    SEQUENCE_PROBABILITY_CONDITIONS,
)
from rfproteina.datapipes.collate import collate_batch
from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
from rfproteina.metrics.design_metrics import compute_clash_stats
from rfproteina.metrics.interaction_metrics import get_interaction_metrics
from rfproteina.metrics.physics.contact_ms.metric import ContactMolecularSurfaceMetric
from rfproteina.metrics.sequence_adherence_metric import SequenceAdherenceMetric
from rfproteina.metrics.unindexed_insertion_metric import UnindexedInsertionMappingMetric
from rfproteina.model_masks import compute_flow_emit_masks
from rfproteina.partial_autoencoder.decoder import get_allowed_residue_type_mask
from rfproteina.utils.chain import get_chain_of_interest
from rfproteina.utils.standard_annotations import SA_CRDSRC, SA_CWI, SA_UII

DNA_BACKBONE_ATOMS = frozenset({"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"})
DNA_MAJOR_GROOVE_ATOMS = {
    "DA": frozenset({"N7", "N6", "C8", "C6", "C5"}),
    "DG": frozenset({"N7", "O6", "C8", "C6", "C5"}),
    "DC": frozenset({"N4", "C4", "C5", "C6"}),
    "DT": frozenset({"O4", "C7", "C4", "C5", "C6"}),
}
_HPHOB_AA = frozenset({"VAL", "ILE", "LEU", "MET", "PHE", "TRP", "ALA"})
_POLAR_AA = frozenset({"SER", "THR", "ASN", "GLN", "TYR", "ARG", "LYS", "HIS", "ASP", "GLU"})
_OPT_CONDS = (
    C_HOT, C_CATH, C_SEC, C_RAS, C_HB, C_PISTACK, C_PICATION, C_SALT, C_HPHOB, C_MCOORD,
    C_CENTROID, C_INTCRD, C_CRDGRP, C_IDXGRP, C_NA_SS_STATE, *SEQUENCE_PROBABILITY_CONDITIONS,
)

_CMS_CACHE: dict[str, ContactMolecularSurfaceMetric] = {}


def _get_cms_metric(device: str) -> ContactMolecularSurfaceMetric:
    if device not in _CMS_CACHE:
        _CMS_CACHE[device] = ContactMolecularSurfaceMetric(compute_binder_side=True, device=device)
    return _CMS_CACHE[device]


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    if len(p) == 0 or len(q) == 0 or len(p) != len(q):
        return float("nan")
    if len(p) < 3:
        return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=-1))))
    p_c = p - p.mean(axis=0, keepdims=True)
    q_c = q - q.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(p_c.T @ q_c)
    d = np.linalg.det(vt.T @ u.T)
    s = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    p_rot = p_c @ (vt.T @ s @ u.T).T
    return float(np.sqrt(np.mean(np.sum((p_rot - q_c) ** 2, axis=-1))))


def aligned_eval_rmsd(ref_a: np.ndarray, mov_a: np.ndarray, ref_e: np.ndarray, mov_e: np.ndarray) -> float:
    if len(ref_a) < 3 or len(ref_e) == 0 or len(ref_a) != len(mov_a) or len(ref_e) != len(mov_e):
        return float("nan")
    mu_r = ref_a.mean(axis=0, keepdims=True)
    mu_m = mov_a.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd((mov_a - mu_m).T @ (ref_a - mu_r))
    d = np.linalg.det(vt.T @ u.T)
    s = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    mov_e_al = (mov_e - mu_m) @ (vt.T @ s @ u.T).T + mu_r
    return float(np.sqrt(np.mean(np.sum((mov_e_al - ref_e) ** 2, axis=-1))))


def _grouped_kabsch_rmsd(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray, grps: np.ndarray | None) -> float:
    fin = mask & np.isfinite(pred).all(axis=-1) & np.isfinite(ref).all(axis=-1)
    if fin.sum() < 3:
        return float("nan")
    if grps is not None:
        rmsds, weights = [], []
        for gid in np.unique(grps[fin]):
            gm = fin & (grps == gid)
            if gm.sum() >= 3:
                r = kabsch_rmsd(pred[gm], ref[gm])
                if np.isfinite(r):
                    rmsds.append(r)
                    weights.append(int(gm.sum()))
        if rmsds:
            return float(np.average(rmsds, weights=weights))
    return kabsch_rmsd(pred[fin], ref[fin])


def compute_ca_pair_metrics(p_ca: np.ndarray, ref_ca: np.ndarray, coi_m: np.ndarray) -> dict[str, float]:
    """Fast CA-level structural/interface drift between two trajectory clean predictions (0.3 ms)."""
    part_m = ~coi_m
    out = {
        "bb": kabsch_rmsd(p_ca[coi_m], ref_ca[coi_m]),
        "cpx": kabsch_rmsd(p_ca, ref_ca),
    }
    if part_m.sum() >= 3 and coi_m.sum() >= 3:
        out["tgt_b"] = aligned_eval_rmsd(ref_ca[part_m], p_ca[part_m], ref_ca[coi_m], p_ca[coi_m])
        out["b_part"] = aligned_eval_rmsd(ref_ca[coi_m], p_ca[coi_m], ref_ca[part_m], p_ca[part_m])
    elif part_m.sum() >= 1 and coi_m.sum() >= 3:
        out["tgt_b"] = float("nan")
        out["b_part"] = aligned_eval_rmsd(ref_ca[coi_m], p_ca[coi_m], ref_ca[part_m], p_ca[part_m])
    else:
        out["tgt_b"] = float("nan")
        out["b_part"] = float("nan")
    if part_m.any() and coi_m.any():
        d_ref = cdist(ref_ca[coi_m], ref_ca[part_m])
        d_p = cdist(p_ca[coi_m], p_ca[part_m])
        iface = d_ref < 12.0
        if not iface.any():
            flat = np.argsort(d_ref.ravel())[: min(20, d_ref.size)]
            iface = np.zeros_like(d_ref, dtype=bool)
            iface.ravel()[flat] = True
        out["dist_mae"] = float(np.mean(np.abs(d_p[iface] - d_ref[iface])))
    else:
        out["dist_mae"] = float("nan")
    return out


def compute_midstep_ca_features(
    s19_ca: np.ndarray,
    coi_m: np.ndarray,
    *,
    regime_info: dict[str, Any],
    hot_part_m: np.ndarray | None = None,
) -> dict[str, float]:
    """Universal zero-decode pure-CA mid-step (step 20/60) geometry features (<2ms/struct, zero autoencoder/CMS overhead)."""
    feats: dict[str, float] = {}
    part_m = ~coi_m
    coi_ca = np.asarray(s19_ca[coi_m], dtype=np.float64)
    n_ca = len(coi_ca)
    regime = regime_info["regime"]

    if part_m.any() and n_ca > 0:
        part_ca = np.asarray(s19_ca[part_m], dtype=np.float64)
        d_cp = cdist(coi_ca, part_ca)
        cutoff = 11.0 if regime == "dna" else (10.0 if regime == "ppi" else 8.5)
        feats["ca_n_iface_res"] = float((d_cp.min(axis=1) < cutoff).sum())
        feats["ca_part_burial_7A"] = float((d_cp.min(axis=0) < 7.0).mean())
    else:
        feats["ca_n_iface_res"] = float("nan")
        feats["ca_part_burial_7A"] = float("nan")

    if hot_part_m is not None and hot_part_m.any() and n_ca > 0:
        d_ch = cdist(coi_ca, np.asarray(s19_ca[hot_part_m], dtype=np.float64))
        feats["ca_hotspot_obedience"] = float((d_ch.min(axis=0) < 10.5).mean())
    else:
        feats["ca_hotspot_obedience"] = float("nan")

    if n_ca >= 5:
        try:
            ca_arr = AtomArray(n_ca)
            ca_arr.coord = coi_ca
            ca_arr.atom_name = np.full(n_ca, "CA", dtype="U6")
            ca_arr.res_name = np.full(n_ca, "ALA", dtype="U3")
            ca_arr.res_id = np.arange(1, n_ca + 1, dtype=int)
            ca_arr.chain_id = np.full(n_ca, "A", dtype="U1")
            ca_arr.element = np.full(n_ca, "C", dtype="U2")
            ca_arr.hetero = np.zeros(n_ca, dtype=bool)
            psea = annotate_sse(ca_arr)
            valid_sse = psea[psea != ""]
            if len(valid_sse):
                feats["ca_loop_fraction"] = float(np.mean(valid_sse == "c"))
                feats["ca_sheet_fraction"] = float(np.mean(valid_sse == "b"))
                n_sse = 0
                prev_s = ""
                for s_ch in valid_sse:
                    s_str = str(s_ch)
                    if s_str in ("a", "b") and s_str != prev_s:
                        n_sse += 1
                    prev_s = s_str
                feats["ca_num_ss_elements"] = float(n_sse)
            else:
                feats["ca_loop_fraction"] = float("nan")
                feats["ca_sheet_fraction"] = float("nan")
                feats["ca_num_ss_elements"] = float("nan")
        except Exception:
            feats["ca_loop_fraction"] = float("nan")
            feats["ca_sheet_fraction"] = float("nan")
            feats["ca_num_ss_elements"] = float("nan")
    return feats


def compute_midstep_prune_features(
    gen_aa: AtomArray,
    *,
    regime_info: dict[str, Any],
    device: str = "cuda",
) -> dict[str, float]:
    """Lightweight clean-state physics at mid-diffusion (step 20/60) for progressive trajectory pruning."""
    aa = as_atom_array_plus(gen_aa)
    ensure_annotations(aa, "is_protein", "is_dna", "is_polymer")
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    coi_mask = np.asarray(aa.get_annotation(chain_attr) == coi_id, dtype=bool)
    partner_mask = ~coi_mask
    coi_aa = aa[coi_mask]
    regime = regime_info["regime"]
    feats: dict[str, float] = {}

    if regime in ("ppi", "small_molecule", "motif_enzyme"):
        try:
            psea = annotate_sse(coi_aa)
            valid_sse = psea[psea != ""]
            feats["loop_fraction_coi"] = float(np.mean(valid_sse == "c")) if len(valid_sse) else float("nan")
        except Exception:
            feats["loop_fraction_coi"] = float("nan")

    if regime == "motif_enzyme":
        try:
            m_src = SA_CRDSRC.mask(aa, default="generate")
            if m_src.sum() >= 3 and SA_CWI.full_name in aa.get_annotation_categories():
                cwi = np.asarray(aa.get_annotation(SA_CWI.full_name), dtype=np.float64)
                crd = np.asarray(aa.coord, dtype=np.float64)
                grp_ann = C_CRDGRP.annotation(aa, default="generate")
                feats["design_motif_allatom_rmsd"] = _grouped_kabsch_rmsd(crd, cwi, m_src, grp_ann)
            else:
                feats["design_motif_allatom_rmsd"] = float("nan")
        except Exception:
            feats["design_motif_allatom_rmsd"] = float("nan")
        try:
            cl = compute_clash_stats(aa, threshold=1.5)
            feats["clash_1p5A_all"] = float(cl.get("frac_atoms_clashing_1p5A", 0.0))
        except Exception:
            feats["clash_1p5A_all"] = 0.0

    if partner_mask.any():
        fin_atom = np.isfinite(np.asarray(aa.coord, dtype=np.float64)).all(axis=-1)
        coi_fin_m = coi_mask & fin_atom
        part_fin_m = partner_mask & fin_atom
        if coi_fin_m.any() and part_fin_m.any():
            coi_xyz = np.asarray(aa.coord[coi_fin_m], dtype=np.float64)
            part_xyz = np.asarray(aa.coord[part_fin_m], dtype=np.float64)
            coi_fin_aa = aa[coi_fin_m]
            d_cp = cdist(coi_xyz, part_xyz)
            d_coi_min = d_cp.min(axis=1)
            d_part_min = d_cp.min(axis=0)
            feats["partner_burial_frac_4p5A"] = float((d_part_min < 4.5).mean())
            feats["n_iface_res"] = float(len(set(int(x) for x in coi_fin_aa.res_id[d_coi_min < 4.5])))
        else:
            coi_xyz = np.empty((0, 3), dtype=np.float64)
            coi_fin_aa = aa[coi_fin_m]
            feats["partner_burial_frac_4p5A"] = float("nan")
            feats["n_iface_res"] = 0.0

        if regime in ("ppi", "small_molecule", "motif_enzyme"):
            try:
                cms = _get_cms_metric(device).compute(predicted_atom_array=aa, chain_of_interest=str(coi_id))
                feats["contact_ms_binder"] = float(cms.get("contact_ms_binder", float("nan")))
            except Exception:
                feats["contact_ms_binder"] = float("nan")

        if regime == "small_molecule":
            try:
                inter = get_interaction_metrics(aa)
                feats["inter_hbonds_pair"] = float(inter.get("hbond_atom_pair_count_coi", 0.0))
            except Exception:
                feats["inter_hbonds_pair"] = float("nan")

        if regime == "dna":
            dna_mask = np.asarray(aa.is_dna, dtype=bool) & fin_atom
            dna_aa = aa[dna_mask]
            dna_is_bb = np.isin(dna_aa.atom_name, list(DNA_BACKBONE_ATOMS))
            dna_base_aa = dna_aa[~dna_is_bb]
            dna_base_xyz = np.asarray(dna_base_aa.coord, dtype=np.float64)
            coi_pol = np.isin(coi_fin_aa.element, ["N", "O"])
            dna_base_pol = np.isin(dna_base_aa.element, ["N", "O"])
            if len(dna_base_xyz) > 0 and len(coi_xyz) > 0 and coi_pol.any() and dna_base_pol.any():
                d_bhb = cdist(coi_xyz[coi_pol], dna_base_xyz[dna_base_pol])
                feats["dna_base_polar_3p5A"] = float((d_bhb < 3.5).sum())
            else:
                feats["dna_base_polar_3p5A"] = 0.0

    return feats


def score_midstep_candidates(mid_records: list[dict[str, float]], regime_info: dict[str, Any]) -> np.ndarray:
    """Rank independent partial trajectories at step 20/60 using zero-decode pure-CA + velocity composites."""
    n = len(mid_records)
    regime = regime_info["regime"]
    if regime == "ppi":
        terms = [
            (+1.1, "ca_n_iface_res"),
            (+0.8, "ca_part_burial_7A"),
            (+0.9, "ca_hotspot_obedience"),
            (-1.1, "ca_loop_fraction"),
            (-0.6, "ca_num_ss_elements"),
            (-0.6, "vel_15_20_dist_mae"),
        ]
    elif regime == "small_molecule":
        terms = [
            (+1.0, "contact_ms_binder"),
            (+1.0, "n_iface_res"),
            (-1.2, "loop_fraction_coi"),
            (+0.5, "inter_hbonds_pair"),
        ]
    elif regime == "motif_enzyme":
        terms = [
            (-1.0, "vel_15_20_b_part"),
            (-0.8, "vel_15_20_tgt_b"),
            (-0.9, "ca_loop_fraction"),
            (+0.6, "ca_n_iface_res"),
        ]
    elif regime == "dna":
        terms = [
            (-1.0, "vel_15_20_tgt_b"),
            (-1.0, "vel_15_20_b_part"),
            (-0.6, "vel_15_20_dist_mae"),
            (+0.9, "ca_n_iface_res"),
            (-0.7, "ca_sheet_fraction"),
            (-0.5, "ca_loop_fraction"),
        ]
    else:
        return np.zeros(n, dtype=np.float64)

    scores = np.zeros(n, dtype=np.float64)
    for w, col in terms:
        vals = np.array([float(r.get(col, float("nan"))) for r in mid_records], dtype=np.float64)
        fin = np.isfinite(vals)
        if fin.sum() < 3:
            continue
        mu = float(np.mean(vals[fin]))
        sd = max(float(np.std(vals[fin])), 1e-6)
        z = np.where(fin, np.clip((vals - mu) / sd, -3.5, 3.5), 0.0)
        scores += w * z
    return scores


def detect_regime_from_sample(sample: dict) -> dict[str, Any]:
    """Infer chemical & conditioning regime purely from input AtomArray/features (zero track labels)."""
    aa = as_atom_array_plus(sample["atom_array"])
    ensure_annotations(aa, "is_protein", "is_dna", "is_rna", "is_polymer")
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    coi_mask = np.asarray(aa.get_annotation(chain_attr) == coi_id, dtype=bool)
    non_coi = ~coi_mask
    feats = sample["feats"]
    has_dna = bool(np.asarray(aa.is_dna, dtype=bool).any())
    lig_atom_mask = non_coi & (~np.asarray(aa.is_polymer, dtype=bool))
    has_ligand = bool((~np.asarray(aa.is_polymer, dtype=bool)).any())
    n_lig_atoms = int(lig_atom_mask.sum())
    n_lig_chains = len(set(str(x) for x in aa.get_annotation(chain_attr)[lig_atom_mask])) if n_lig_atoms > 0 else 0
    lig_polar_frac = 0.0
    if n_lig_atoms > 0:
        lig_els = [str(e).upper() for e in aa.element[lig_atom_mask] if str(e).upper() != "H"]
        if lig_els:
            lig_polar_frac = float(sum(e in ("N", "O") for e in lig_els) / len(lig_els))
    n_in_ctx = int(np.asarray(feats["is_in_context_conditioning"], dtype=bool).sum())
    has_unindexed_motif = n_in_ctx > 0
    has_fixed_target_prot = bool((non_coi & np.asarray(aa.is_protein, dtype=bool) & C_CRD.mask(aa, default="generate")).any())
    is_monomer = not bool(non_coi.any())

    # Count distinct input partner hotspot residues purely from input C_HOT annotation
    n_hot_res = 0
    hot_f = feats.get(C_HOT.full_name)
    if hot_f is not None:
        t_starts = get_token_starts(aa)
        coi_tok = np.asarray(aa.get_annotation(chain_attr)[t_starts] == coi_id, dtype=bool)
        if torch.is_tensor(hot_f):
            hot_tok = hot_f.bool().any(dim=-1).cpu().numpy() if hot_f.ndim >= 2 else hot_f.bool().cpu().numpy()
        else:
            arr_h = np.asarray(hot_f, dtype=bool)
            hot_tok = arr_h.any(axis=-1) if arr_h.ndim >= 2 else arr_h
        n_hot_res = int((hot_tok[: len(coi_tok)] & (~coi_tok)).sum())

    if is_monomer:
        regime = "monomer"
    elif has_dna:
        regime = "dna"
    elif has_unindexed_motif:
        regime = "motif_enzyme"
    elif has_ligand:
        regime = "small_molecule"
    elif has_fixed_target_prot:
        regime = "ppi"
    else:
        regime = "general_complex"

    return {
        "regime": regime,
        "coi_id": str(coi_id),
        "has_dna": has_dna,
        "has_ligand": has_ligand,
        "n_lig_chains": n_lig_chains,
        "n_lig_atoms": n_lig_atoms,
        "lig_polar_frac": lig_polar_frac,
        "has_unindexed_motif": has_unindexed_motif,
        "n_in_ctx": n_in_ctx,
        "has_fixed_target_prot": has_fixed_target_prot,
        "n_hot_res": n_hot_res,
        "is_monomer": is_monomer,
    }


def compute_candidate_physics(
    gen_aa: AtomArray,
    *,
    regime_info: dict[str, Any],
    full_array_with_unindexed: AtomArray | None = None,
    predicted_insertion_mapping: dict[int, int] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute hard pre-oracle validity + fast interface/geometry/SSE/composition/motif features (v13)."""
    aa = as_atom_array_plus(gen_aa)
    ensure_annotations(aa, "is_protein", "is_dna", "is_polymer")
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    coi_mask = np.asarray(aa.get_annotation(chain_attr) == coi_id, dtype=bool)
    partner_mask = ~coi_mask
    feats: dict[str, Any] = {}

    coi_aa = aa[coi_mask]
    coi_starts = get_residue_starts(coi_aa)
    coi_res_names = coi_aa.res_name[coi_starts]
    coi_res_ids = coi_aa.res_id[coi_starts]
    n_res = max(1, len(coi_res_names))
    n_unk = int(np.sum(coi_res_names == "UNK"))
    feats["n_unknown_res"] = float(n_unk)
    feats["binder_len"] = float(len(coi_res_names))

    # Universal sequence diversity & biophysical polarity/charge composition (0.0 ms, all-target validated!)
    r_list = [str(r) for r in coi_res_names]
    feats["n_unique_aa"] = float(len(set(r_list)))
    feats["polar_frac"] = float(sum(r in _POLAR_AA for r in r_list) / n_res)
    feats["val_frac"] = float(sum(r == "VAL" for r in r_list) / n_res)
    feats["gly_frac"] = float(sum(r == "GLY" for r in r_list) / n_res)
    feats["asp_glu_frac"] = float(sum(r in ("ASP", "GLU") for r in r_list) / n_res)

    # Free P-SEA secondary structure fractions on COI
    try:
        psea = annotate_sse(coi_aa)
        valid_sse = psea[psea != ""]
        if len(valid_sse) > 0:
            feats["loop_fraction_coi"] = float(np.mean(valid_sse == "c"))
            feats["helix_fraction_coi"] = float(np.mean(valid_sse == "a"))
            feats["sheet_fraction_coi"] = float(np.mean(valid_sse == "b"))
            n_sse = 0
            prev_s = ""
            for s_ch in valid_sse:
                s_str = str(s_ch)
                if s_str in ("a", "b") and s_str != prev_s:
                    n_sse += 1
                prev_s = s_str
            feats["num_ss_elements_coi"] = float(n_sse)
        else:
            feats["loop_fraction_coi"] = float("nan")
            feats["helix_fraction_coi"] = float("nan")
            feats["sheet_fraction_coi"] = float("nan")
            feats["num_ss_elements_coi"] = float("nan")
    except Exception:
        feats["loop_fraction_coi"] = float("nan")
        feats["helix_fraction_coi"] = float("nan")
        feats["sheet_fraction_coi"] = float("nan")
        feats["num_ss_elements_coi"] = float("nan")

    # Free exact catalytic/motif+ligand AND protein-only all-atom RMSDs vs input template (SA_CWI)!
    try:
        m_src = SA_CRDSRC.mask(aa, default="generate")
        if m_src.sum() >= 3 and SA_CWI.full_name in aa.get_annotation_categories():
            cwi = np.asarray(aa.get_annotation(SA_CWI.full_name), dtype=np.float64)
            crd = np.asarray(aa.coord, dtype=np.float64)
            grp_ann = C_CRDGRP.annotation(aa, default="generate")
            feats["design_motif_allatom_rmsd"] = _grouped_kabsch_rmsd(crd, cwi, m_src, grp_ann)
            m_src_prot = m_src & np.asarray(aa.is_protein, dtype=bool)
            feats["design_prot_motif_allatom_rmsd"] = _grouped_kabsch_rmsd(crd, cwi, m_src_prot, grp_ann)
        else:
            feats["design_motif_allatom_rmsd"] = float("nan")
            feats["design_prot_motif_allatom_rmsd"] = float("nan")
    except Exception:
        feats["design_motif_allatom_rmsd"] = float("nan")
        feats["design_prot_motif_allatom_rmsd"] = float("nan")

    seq_viol = 0.0
    try:
        seq_viol = float(SequenceAdherenceMetric().compute(aa).get("n_violations", 0.0))
    except Exception:
        pass
    feats["seq_adh_violations"] = seq_viol

    n_unmap, n_seq_mis = 0.0, 0.0
    if full_array_with_unindexed is not None:
        try:
            um = UnindexedInsertionMappingMetric().compute(
                predicted_atom_array=aa,
                full_array_with_unindexed=full_array_with_unindexed,
                predicted_insertion_mapping=predicted_insertion_mapping or {},
            )
            n_unmap = float(um.get("n_unmapped_tokens", 0.0))
            n_seq_mis = float(um.get("n_sequence_mismatches", 0.0))
        except Exception:
            n_unmap = 1.0
    feats["n_unmapped_tokens"] = n_unmap
    feats["n_unindexed_seq_mismatches"] = n_seq_mis

    clash_all, clash_pl = 0.0, 0.0
    try:
        cl = compute_clash_stats(aa, threshold=1.5)
        clash_all = float(cl.get("frac_atoms_clashing_1p5A", 0.0))
        clash_pl = float(cl.get("frac_atoms_clashing_inter_residue_polymer_ligand_1p5A", 0.0))
    except Exception:
        pass
    feats["clash_1p5A_all"] = clash_all
    feats["clash_1p5A_poly_lig"] = clash_pl

    ca_xyz = np.asarray(aa.coord[coi_mask & (aa.atom_name == "CA")], dtype=np.float64)
    if len(ca_xyz) >= 5:
        com = ca_xyz.mean(axis=0, keepdims=True)
        rg = float(np.sqrt(np.mean(np.sum((ca_xyz - com) ** 2, axis=-1))))
        feats["rg_norm"] = rg / (len(ca_xyz) ** (1.0 / 3.0))
        d1 = np.linalg.norm(ca_xyz[1:] - ca_xyz[:-1], axis=-1)
        feats["ca_bond_err_max"] = float(np.max(np.abs(d1 - 3.8)))
    else:
        feats["rg_norm"] = float("nan")
        feats["ca_bond_err_max"] = 0.0

    hard_fail = (
        (n_unk > 0)
        or (seq_viol > 0)
        or (n_unmap > 0)
        or (n_seq_mis > 0)
        or (regime_info["has_unindexed_motif"] and clash_pl > 0.0)
        or (clash_all > 0.05)
        or (feats["ca_bond_err_max"] > 1.5)
    )
    feats["hard_fail"] = bool(hard_fail)

    if partner_mask.any():
        fin_atom = np.isfinite(np.asarray(aa.coord, dtype=np.float64)).all(axis=-1)
        coi_fin_m = coi_mask & fin_atom
        part_fin_m = partner_mask & fin_atom
        coi_fin_aa = aa[coi_fin_m]
        coi_xyz = np.asarray(aa.coord[coi_fin_m], dtype=np.float64)
        part_xyz = np.asarray(aa.coord[part_fin_m], dtype=np.float64)
        if len(coi_xyz) > 0 and len(part_xyz) > 0:
            d_cp = cdist(coi_xyz, part_xyz)
            d_coi_min = d_cp.min(axis=1)
            d_part_min = d_cp.min(axis=0)

            # High-signal tight interface contact density (0.760 residual AUROC on PPI, 0.596 on SM!)
            feats["n_atom_c_4p0"] = float((d_coi_min < 4.0).sum())
            feats["n_contacts_4p5A"] = float((d_cp < 4.5).sum())
            feats["partner_burial_frac_4p0A"] = float((d_part_min < 4.0).mean())
            feats["partner_burial_frac_4p5A"] = float((d_part_min < 4.5).mean())
            feats["partner_burial_frac_5A"] = float((d_part_min < 5.0).mean())

            if regime_info.get("regime") == "small_molecule" and int(regime_info.get("n_lig_chains", 0)) >= 2:
                part_chains = aa.get_annotation(chain_attr)[part_fin_m]
                ch_burials = []
                for ch in np.unique(part_chains):
                    cm = part_chains == ch
                    if cm.any():
                        ch_burials.append(float((d_part_min[cm] < 4.5).mean()))
                if len(ch_burials) >= 2:
                    feats["min_lig_chain_burial_4p5A"] = float(min(ch_burials))

            iface_rids = set(int(x) for x in coi_fin_aa.res_id[d_coi_min < 4.5])
            feats["n_iface_res"] = float(len(iface_rids))
            if iface_rids:
                if_rnames = [str(coi_res_names[k]) for k in range(len(coi_res_names)) if int(coi_res_ids[k]) in iface_rids]
                nf = max(1, len(if_rnames))
                feats["if_hphob"] = float(sum(r in _HPHOB_AA for r in if_rnames) / nf)
                feats["if_n_asn_gln"] = float(sum(r in ("ASN", "GLN") for r in if_rnames))
            else:
                feats["if_hphob"] = 0.0
                feats["if_n_asn_gln"] = 0.0

        # Free Hotspot Obedience (exact match to rfproteina/metrics/hotspots.py)
        try:
            hot_ann = C_HOT.annotation(aa, default="generate")
            if hot_ann is not None:
                hot_partner = np.asarray(hot_ann, dtype=bool) & part_fin_m
                if hot_partner.any() and len(coi_xyz) > 0:
                    hot_xyz = np.asarray(aa.coord[hot_partner], dtype=np.float64)
                    d_ch = cdist(coi_xyz, hot_xyz)
                    feats["hotspot_obedience"] = float((d_ch.min(axis=0) < 7.0).mean())
                else:
                    feats["hotspot_obedience"] = float("nan")
            else:
                feats["hotspot_obedience"] = float("nan")
        except Exception:
            feats["hotspot_obedience"] = float("nan")

        try:
            cms = _get_cms_metric(device).compute(predicted_atom_array=aa, chain_of_interest=str(coi_id))
            feats["contact_ms"] = float(cms.get("contact_ms", float("nan")))
            feats["contact_ms_binder"] = float(cms.get("contact_ms_binder", float("nan")))
        except Exception:
            feats["contact_ms"] = float("nan")
            feats["contact_ms_binder"] = float("nan")

        try:
            inter = get_interaction_metrics(aa)
            feats["inter_hbonds_pair"] = float(inter.get("hbond_atom_pair_count_coi", 0.0))
            feats["inter_hbonds_atom"] = float(inter.get("hbond_atom_count_coi", 0.0))
            feats["inter_hphob_pair"] = float(inter.get("hydrophobic_atom_pair_count_coi", 0.0))
            feats["inter_pication"] = float(inter.get("pication_residue_count_coi", 0.0))
            feats["inter_saltbridge"] = float(inter.get("saltbridge_residue_count_coi", 0.0))
        except Exception:
            feats["inter_hbonds_pair"] = float("nan")
            feats["inter_hbonds_atom"] = float("nan")
            feats["inter_hphob_pair"] = float("nan")
            feats["inter_pication"] = float("nan")
            feats["inter_saltbridge"] = float("nan")

        if regime_info["has_dna"]:
            dna_mask = np.asarray(aa.is_dna, dtype=bool) & fin_atom
            dna_aa = aa[dna_mask]
            dna_is_bb = np.isin(dna_aa.atom_name, list(DNA_BACKBONE_ATOMS))
            dna_base_aa = dna_aa[~dna_is_bb]
            dna_base_xyz = np.asarray(dna_base_aa.coord, dtype=np.float64)
            coi_pol = np.isin(coi_fin_aa.element, ["N", "O"])
            dna_base_pol = np.isin(dna_base_aa.element, ["N", "O"])
            if len(dna_base_xyz) > 0 and len(coi_xyz) > 0:
                d_base_all = cdist(coi_xyz, dna_base_xyz)
                b_hit = d_base_all.min(axis=0) < 4.5
                dna_ch = dna_base_aa.get_annotation(chain_attr)
                feats["dna_n_bases_hit"] = float(len(set(zip(dna_ch[b_hit], dna_base_aa.res_id[b_hit]))))
                if coi_pol.any() and dna_base_pol.any():
                    d_bhb = cdist(coi_xyz[coi_pol], dna_base_xyz[dna_base_pol])
                    feats["dna_base_polar_3p5A"] = float((d_bhb < 3.5).sum())
                else:
                    feats["dna_base_polar_3p5A"] = 0.0
                # Zero-cost major-groove base atom contact density (0.590 ALL-3 residual AUROC on v18_dev200!)
                is_mg = np.array(
                    [str(dna_base_aa.atom_name[k]) in DNA_MAJOR_GROOVE_ATOMS.get(str(dna_base_aa.res_name[k]), ()) for k in range(len(dna_base_aa))],
                    dtype=bool,
                )
                feats["dna_mg_contacts_4p5A"] = float((d_base_all[:, is_mg] < 4.5).sum()) if is_mg.any() else 0.0
            else:
                feats["dna_n_bases_hit"] = 0.0
                feats["dna_base_polar_3p5A"] = 0.0
                feats["dna_mg_contacts_4p5A"] = 0.0

    return feats


def _strip_conds(aa: AtomArray) -> AtomArray:
    aa = as_atom_array_plus(aa.copy())
    for cond in _OPT_CONDS:
        cond.set_annotation(aa, cond.default_annotation(aa))
    for cat2 in list(aa.get_annotation_categories(n_body=2)):
        try:
            aa.del_annotation(cat2, n_body=2)
        except Exception:
            pass
    remove_annotations(
        aa,
        SA_UII.full_name, SA_CWI.full_name,
        "coord_to_be_noised", "supports_local_latent", "loss_weight",
        "insertion_source_idx", "token_id", "token_type", "chirality",
        "chiral_frame_atoms", "chiral_slot_owner", "tetrahedral_vertices",
        "src_component", "is_chain_of_interest", "atom_id",
    )
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    C_NTR.set_annotation(aa, C_NTR.default_annotation(aa))
    C_CTR.set_annotation(aa, C_CTR.default_annotation(aa))
    return aa


def _extract_motif_cwi_atom37(aa: AtomArray, t_starts: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Map catalytic SA_CRDSRC & is_protein input template coords (SA_CWI) + C_CRDGRP into [N_tok, 37]."""
    if SA_CWI.full_name not in aa.get_annotation_categories():
        return None, None, None
    m_src_prot = SA_CRDSRC.mask(aa, default="generate") & np.asarray(aa.is_protein, dtype=bool)
    if int(m_src_prot.sum()) < 3:
        return None, None, None
    cwi = np.asarray(aa.get_annotation(SA_CWI.full_name), dtype=np.float64)
    grp_ann = C_CRDGRP.annotation(aa, default="generate")
    n_tok = len(t_starts)
    n_atoms = len(aa)
    cwi_a37 = np.full((n_tok, 37, 3), np.nan, dtype=np.float64)
    cwi_mask = np.zeros((n_tok, 37), dtype=bool)
    cwi_grp = np.zeros((n_tok, 37), dtype=np.int16)
    atom_to_idx = UNIFIED_ATOM37_ENCODING.atom_to_idx
    t_ends = np.append(t_starts[1:], n_atoms)
    found = 0
    for ti in range(n_tok):
        s0, s1 = int(t_starts[ti]), int(t_ends[ti])
        if not m_src_prot[s0:s1].any():
            continue
        rname = str(aa.res_name[s0])
        for ai in range(s0, s1):
            if not m_src_prot[ai] or not np.isfinite(cwi[ai]).all():
                continue
            slot = atom_to_idx.get((rname, str(aa.atom_name[ai])))
            if slot is None:
                continue
            slot_i = int(slot)
            if 0 <= slot_i < 37:
                cwi_a37[ti, slot_i] = cwi[ai]
                cwi_mask[ti, slot_i] = True
                if grp_ann is not None:
                    cwi_grp[ti, slot_i] = int(grp_ann[ai])
                found += 1
    if found < 3:
        return None, None, None
    return cwi_a37, cwi_mask, cwi_grp


def prepare_folding_item(aa: AtomArray, pipeline: Any, regime_info: dict[str, Any], example_id: str) -> dict[str, Any]:
    aa = as_atom_array_plus(aa)
    ensure_annotations(aa, "is_protein")
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    coi_mask = np.asarray(aa.get_annotation(chain_attr) == coi_id, dtype=bool)
    orig_crd = C_CRD.mask(aa, default="generate").copy()
    is_prot = np.asarray(aa.is_protein, dtype=bool)

    t_starts_orig = get_token_starts(aa)
    orig_mot_atom = coi_mask & (orig_crd | C_CRDGRP.is_internal(aa) | SA_UII.mask(aa, default="generate"))
    orig_mot_tok = np.asarray(orig_mot_atom[t_starts_orig], dtype=bool)
    cwi_a37, cwi_mask, cwi_grp = _extract_motif_cwi_atom37(aa, t_starts_orig)

    aa_clean = _strip_conds(aa)
    if regime_info["has_fixed_target_prot"]:
        # v14: Ablation 7A confirmed input-matched backbone-only target (`orig_crd`) outperforms all-atom target
        # on d40_tgt_b, c35_b_part, and d75_tgt_b and avoids -0.065 regression on rfd3_pdl1!
        keep_mask = (~coi_mask) & is_prot & orig_crd & np.isfinite(aa_clean.coord).all(axis=-1)
        C_CRD.set_annotation_from_ground_truth(aa_clean, keep_mask)
        C_CRDGRP.set_annotation(aa_clean, np.where(C_CRD.mask(aa_clean), 0, C_CRDGRP.UNKNOWN_COORDS).astype(np.int16))
    else:
        C_CRD.set_annotation(aa_clean, C_CRD.default_annotation(aa_clean))
        C_CRDGRP.set_annotation(aa_clean, np.full(aa_clean.array_length(), C_CRDGRP.UNKNOWN_COORDS, dtype=np.int16))
    C_SEQ.set_annotation(aa_clean, C_SEQ.ground_truth_value(aa_clean))

    out = pipeline({"atom_array": aa_clean, "example_id": example_id, "task": "fold"})
    out_aa = out["atom_array"]
    t_starts = get_token_starts(out_aa)
    tok_chains = out_aa.get_annotation(chain_attr)[t_starts]
    out_coi_tok = np.asarray(tok_chains == coi_id, dtype=bool)
    out["_coi_tok_mask"] = out_coi_tok
    if regime_info.get("regime") == "small_molecule" and int(regime_info.get("n_lig_chains", 0)) >= 2:
        non_coi_chs = sorted(set(str(c) for c in tok_chains[~out_coi_tok]))
        if len(non_coi_chs) >= 2:
            out["_part_chain_masks"] = [np.asarray(tok_chains == c, dtype=bool) for c in non_coi_chs]
    out["_motif_tok_mask"] = orig_mot_tok if len(orig_mot_tok) == len(out_coi_tok) else np.zeros(len(out_coi_tok), dtype=bool)
    if cwi_a37 is not None and cwi_a37.shape[0] == len(out_coi_tok):
        out["_motif_cwi_a37"] = cwi_a37
        out["_motif_cwi_mask"] = cwi_mask
        out["_motif_cwi_grp"] = cwi_grp
    return out


def prepare_invfold_item(aa: AtomArray, pipeline: Any, example_id: str) -> dict[str, Any]:
    aa = as_atom_array_plus(aa)
    ensure_annotations(aa, "is_protein_backbone")
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    coi_mask = np.asarray(aa.get_annotation(chain_attr) == coi_id, dtype=bool)
    is_bb = np.asarray(aa.is_protein_backbone, dtype=bool)

    aa_clean = _strip_conds(aa)
    crd_mask = ((~coi_mask) | (coi_mask & is_bb)) & np.isfinite(aa_clean.coord).all(axis=-1)
    seq_mask = ~coi_mask
    C_CRD.set_annotation_from_ground_truth(aa_clean, crd_mask)
    C_CRDGRP.set_annotation(aa_clean, np.where(C_CRD.mask(aa_clean), 0, C_CRDGRP.UNKNOWN_COORDS).astype(np.int16))
    C_SEQ.set_annotation_from_ground_truth(aa_clean, seq_mask)

    out = pipeline({"atom_array": aa_clean, "example_id": example_id, "task": "invfold"})
    out_aa = out["atom_array"]
    t_starts = get_token_starts(out_aa)
    out["_coi_tok_mask"] = np.asarray(out_aa.get_annotation(chain_attr)[t_starts] == coi_id, dtype=bool)
    return out


def _move_batch(batch: Any, device: torch.device) -> dict:
    out = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
    if "atom_array_batch" not in out:
        out["atom_array_batch"] = batch["atom_array_batch"]
    if "example_id_batch" not in out:
        out["example_id_batch"] = batch["example_id_batch"]
    return out


def _eval_pred_batch(
    pred_cas: list[np.ndarray],
    true_ca: np.ndarray,
    emit_bb_np: np.ndarray,
    pad_np: np.ndarray,
    fold_items: list[dict],
    prefix: str,
    pred_a37s: list[np.ndarray] | None = None,
    true_a37: np.ndarray | None = None,
    true_a37_mask: np.ndarray | None = None,
) -> list[dict[str, float]]:
    out = []
    n_seeds = len(pred_cas)
    for i, item in enumerate(fold_items):
        n_real = int(pad_np[i].sum())
        coi_m = item["_coi_tok_mask"]
        part_m = ~coi_m
        em_i = emit_bb_np[i, :n_real]
        ref_ca = true_ca[i, :n_real]
        mot_m = item.get("_motif_tok_mask")
        cwi_a37 = item.get("_motif_cwi_a37")
        cwi_mask = item.get("_motif_cwi_mask")
        cwi_grp = item.get("_motif_cwi_grp")

        if part_m.any() and coi_m.any():
            d_ref_cp = cdist(ref_ca[coi_m], ref_ca[part_m])
            iface_pairs = d_ref_cp < 12.0
            if not iface_pairs.any():
                flat_idx = np.argsort(d_ref_cp.ravel())[: min(20, d_ref_cp.size)]
                iface_pairs = np.zeros_like(d_ref_cp, dtype=bool)
                iface_pairs.ravel()[flat_idx] = True
        else:
            d_ref_cp, iface_pairs = None, None

        seed_cas = [np.where(em_i[:, None], pred_cas[s][i, :n_real], ref_ca) for s in range(n_seeds)]
        part_ch_masks = item.get("_part_chain_masks")
        bb_r, cpx_r, tgt_b_r, b_part_r, worst_ch_r, dist_mae, mot_ca_r, mot_aa_r, mot_cwi_r = [], [], [], [], [], [], [], [], []
        for s in range(n_seeds):
            p_ca = seed_cas[s]
            bb_r.append(kabsch_rmsd(p_ca[coi_m], ref_ca[coi_m]))
            cpx_r.append(kabsch_rmsd(p_ca, ref_ca))
            if part_m.sum() >= 3 and coi_m.sum() >= 3:
                tgt_b_r.append(aligned_eval_rmsd(ref_ca[part_m], p_ca[part_m], ref_ca[coi_m], p_ca[coi_m]))
                b_part_r.append(aligned_eval_rmsd(ref_ca[coi_m], p_ca[coi_m], ref_ca[part_m], p_ca[part_m]))
            elif part_m.sum() >= 1 and coi_m.sum() >= 3:
                b_part_r.append(aligned_eval_rmsd(ref_ca[coi_m], p_ca[coi_m], ref_ca[part_m], p_ca[part_m]))
            if part_ch_masks and coi_m.sum() >= 3:
                ch_rs = [aligned_eval_rmsd(ref_ca[coi_m], p_ca[coi_m], ref_ca[cm], p_ca[cm]) for cm in part_ch_masks if cm.any()]
                ch_rs = [r for r in ch_rs if np.isfinite(r)]
                if len(ch_rs) >= 2:
                    worst_ch_r.append(float(max(ch_rs)))
            if iface_pairs is not None:
                d_pred_cp = cdist(p_ca[coi_m], p_ca[part_m])
                dist_mae.append(float(np.mean(np.abs(d_pred_cp[iface_pairs] - d_ref_cp[iface_pairs]))))
            if mot_m is not None and mot_m.any():
                if mot_m.sum() >= 3:
                    mot_ca_r.append(kabsch_rmsd(p_ca[mot_m], ref_ca[mot_m]))
                if pred_a37s is not None and true_a37 is not None and true_a37_mask is not None:
                    pa = pred_a37s[s][i, :n_real][mot_m]
                    ra = true_a37[i, :n_real][mot_m]
                    ma = true_a37_mask[i, :n_real][mot_m] & np.isfinite(pa).all(axis=-1) & np.isfinite(ra).all(axis=-1)
                    if ma.sum() >= 3:
                        mot_aa_r.append(kabsch_rmsd(pa[ma], ra[ma]))
            if pred_a37s is not None and cwi_a37 is not None and cwi_mask is not None:
                r_cwi = _grouped_kabsch_rmsd(pred_a37s[s][i, :n_real], cwi_a37, cwi_mask, cwi_grp)
                if np.isfinite(r_cwi):
                    mot_cwi_r.append(r_cwi)

        rec = {
            f"{prefix}_bb_rmsd": float(np.mean(bb_r)),
            f"{prefix}_cpx_rmsd": float(np.mean(cpx_r)),
            f"{prefix}_tgt_b_rmsd": float(np.mean(tgt_b_r)) if tgt_b_r else float("nan"),
            f"{prefix}_b_part_rmsd": float(np.mean(b_part_r)) if b_part_r else float("nan"),
            f"{prefix}_worst_chain_b_part": float(np.mean(worst_ch_r)) if worst_ch_r else float("nan"),
            f"{prefix}_dist_mae": float(np.mean(dist_mae)) if dist_mae else float("nan"),
            f"{prefix}_mot_ca_rmsd": float(np.mean(mot_ca_r)) if mot_ca_r else float("nan"),
            f"{prefix}_mot_aa_rmsd": float(np.mean(mot_aa_r)) if mot_aa_r else float("nan"),
            f"{prefix}_mot_cwi_aa_rmsd": float(np.mean(mot_cwi_r)) if mot_cwi_r else float("nan"),
        }
        if n_seeds >= 2:
            pair_rmsds = [kabsch_rmsd(seed_cas[a], seed_cas[b]) for a in range(n_seeds) for b in range(a + 1, n_seeds)]
            rec[f"{prefix}_seed_cpx_rmsd"] = float(np.mean(pair_rmsds))
        out.append(rec)
    return out


def run_1step_denoise_chunk(
    model: Any,
    fold_items: list[dict],
    pad_len: int,
    device: torch.device,
    *,
    t_bb: float,
    t_lat: float,
    n_recycle: int,
    n_seeds: int,
    prefix: str,
    decode_aa: bool = False,
) -> list[dict[str, float]]:
    batch = collate_batch(fold_items, schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample", fixed_dimensions={"I": [pad_len]})
    batch = _move_batch(batch, device)
    batch = model.preprocess_batch_for_generation(batch)
    batch = model.add_clean_samples(batch)
    b = batch["padding_mask"].shape[0]
    em = compute_flow_emit_masks(batch)
    x1_true_ca = (batch["x_1"]["bb_ca"].float() * 10.0).cpu().numpy()
    t_dict = {
        "bb_ca": torch.full((b,), float(t_bb), device=device),
        "local_latents": torch.full((b,), float(t_lat), device=device),
    }

    pred_cas, pred_a37s = [], []
    with torch.inference_mode():
        for _ in range(n_seeds):
            corrupted = model.fm.corrupt_batch(dict(batch), t=t_dict)
            corrupted["condition_on_recycle_remaining"] = True
            nn_out = model.call_nn(corrupted, n_recycle=n_recycle)
            x1_pred = model.fm.nn_out_to_clean_sample_prediction(corrupted, nn_out)
            pred_cas.append((x1_pred["bb_ca"].float() * 10.0).cpu().numpy())
            if decode_aa:
                fmt = model._format_sample_local_latents(x=x1_pred, ret_mode="coors37_n_aatype", batch=corrupted)
                pred_a37s.append(fmt["coors"].float().cpu().numpy())

    return _eval_pred_batch(
        pred_cas, x1_true_ca, em["bb_ca"].cpu().numpy(), batch["padding_mask"].cpu().numpy(),
        fold_items, prefix,
        pred_a37s=pred_a37s if decode_aa else None,
        true_a37=batch["coords"].float().cpu().numpy() if decode_aa else None,
        true_a37_mask=batch["atom37_mask"].cpu().numpy() if decode_aa else None,
    )


def run_partial_ode_chunk(
    model: Any,
    fold_items: list[dict],
    pad_len: int,
    device: torch.device,
    *,
    t_bb_start: float = 0.30,
    nsteps: int = 6,
    recycle_depths: tuple[int, ...] = (6, 5, 4, 3, 2, 2),
    n_seeds: int = 2,
    prefix: str = "p30",
    decode_aa: bool = False,
) -> list[dict[str, float]]:
    batch = collate_batch(fold_items, schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample", fixed_dimensions={"I": [pad_len]})
    batch = _move_batch(batch, device)
    batch = model.preprocess_batch_for_generation(batch)
    batch = model.add_clean_samples(batch)
    b = batch["padding_mask"].shape[0]
    em = compute_flow_emit_masks(batch)
    x1_true_ca = (batch["x_1"]["bb_ca"].float() * 10.0).cpu().numpy()
    t_start = {"bb_ca": torch.full((b,), float(t_bb_start), device=device), "local_latents": torch.zeros(b, device=device)}
    ts = {"bb_ca": torch.linspace(float(t_bb_start), 1.0, nsteps + 1), "local_latents": torch.linspace(0.0, 1.0, nsteps + 1)}
    gt = {dm: torch.zeros(nsteps) for dm in ("bb_ca", "local_latents")}
    sim_params = {
        dm: {"sampling_mode": "vf", "sc_scale_noise": 0.0, "t_lim_ode": 0.0, "t_lim_ode_below": 0.0, "center_every_step": False}
        for dm in ("bb_ca", "local_latents")
    }

    pred_cas, pred_a37s = [], []
    with torch.inference_mode():
        for _ in range(n_seeds):
            corrupted = model.fm.corrupt_batch(dict(batch), t=t_start)
            x_fin, _, _ = model.fm.partial_simulation(
                batch=corrupted, x=corrupted["x_t"], predict_for_sampling=model.predict_for_sampling,
                recycle_depths=recycle_depths, nsteps=nsteps, ts=ts, gt=gt,
                simulation_step_params=sim_params, device=device,
            )
            pred_cas.append((x_fin["bb_ca"].float() * 10.0).cpu().numpy())
            if decode_aa:
                fmt = model._format_sample_local_latents(x=x_fin, ret_mode="coors37_n_aatype", batch=corrupted)
                pred_a37s.append(fmt["coors"].float().cpu().numpy())

    return _eval_pred_batch(
        pred_cas, x1_true_ca, em["bb_ca"].cpu().numpy(), batch["padding_mask"].cpu().numpy(),
        fold_items, prefix,
        pred_a37s=pred_a37s if decode_aa else None,
        true_a37=batch["coords"].float().cpu().numpy() if decode_aa else None,
        true_a37_mask=batch["atom37_mask"].cpu().numpy() if decode_aa else None,
    )


def run_seq_nll_chunk(
    model: Any,
    inv_items: list[dict],
    pad_len: int,
    device: torch.device,
    *,
    n_recycle: int = 3,
) -> list[dict[str, float]]:
    batch = collate_batch(inv_items, schema="rfproteina.datapipes.schema.proteina.ProteinaDataSample", fixed_dimensions={"I": [pad_len]})
    batch = _move_batch(batch, device)
    batch = model.preprocess_batch_for_generation(batch)
    batch = model.add_clean_samples(batch)
    b = batch["padding_mask"].shape[0]
    em = compute_flow_emit_masks(batch)
    batch["x_t"] = {"bb_ca": batch["x_1"]["bb_ca"] * em["bb_ca"][..., None], "local_latents": torch.zeros_like(batch["x_1"]["local_latents"])}
    batch["t"] = {"bb_ca": torch.full((b,), 0.99, device=device), "local_latents": torch.full((b,), 0.5, device=device)}
    batch["condition_on_recycle_remaining"] = True
    with torch.inference_mode():
        nn_out = model.call_nn(batch, n_recycle=n_recycle)
    logits = nn_out["sequence"]["logits"].float()
    allowed = get_allowed_residue_type_mask(device=device)[batch["token_type"].long()]
    logits = logits.masked_fill(~allowed, -1e4)
    log_probs = F.log_softmax(logits, dim=-1)
    target = batch["residue_type"].long().clamp(min=0, max=logits.shape[-1] - 1)
    token_nll = -log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().numpy()
    pad_np = batch["padding_mask"].cpu().numpy()
    out = []
    for i, item in enumerate(inv_items):
        n_real = int(pad_np[i].sum())
        coi_m = item["_coi_tok_mask"]
        vals = token_nll[i, :n_real][coi_m]
        out.append({
            "seq_nll_p90": float(np.percentile(vals, 90)) if len(vals) else float("nan"),
            "seq_nll_all": float(np.mean(vals)) if len(vals) else float("nan"),
        })
    return out


def compute_calibrated_probabilities(
    records: list[dict[str, Any]],
    regime_info: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine physics + RFD4 decoupled & coupled self-consistency into calibrated pass probability p_hat (v13)."""
    n = len(records)
    regime = regime_info["regime"]
    n_in_ctx = int(regime_info.get("n_in_ctx", 0))
    hard_fail = np.array([bool(r.get("hard_fail", False)) for r in records], dtype=bool)

    if regime == "ppi":
        # v20 PPI scorer: restores ultra-sharp v18 PPI scorer (0.762 AUROC on 01_PD1, 0.720 on 15_DerF7!)
        terms = [
            (-1.3, "d40_b_part_rmsd"),
            (-1.0, "d40_tgt_b_rmsd"),
            (-0.9, "d40_seed_cpx_rmsd"),
            (-1.2, "c35_tgt_b_rmsd"),
            (-1.1, "c35_b_part_rmsd"),
            (-0.9, "c35_cpx_rmsd"),
            (-0.7, "c35_seed_cpx_rmsd"),
            (-0.5, "c35_dist_mae"),
            (-0.9, "d75_tgt_b_rmsd"),
            (-0.8, "d75_b_part_rmsd"),
            (-0.5, "d75_dist_mae"),
            (-0.5, "d75_seed_cpx_rmsd"),
            (+1.4, "n_atom_c_4p0"),
            (+1.0, "n_contacts_4p5A"),
            (+0.8, "n_iface_res"),
            (+0.8, "partner_burial_frac_4p5A"),
            (+0.7, "contact_ms_binder"),
            (+1.8, "hotspot_obedience"),
            (-1.3, "loop_fraction_coi"),
            (-0.5, "num_ss_elements_coi"),
            (+0.8, "helix_fraction_coi"),
            (-0.3, "sheet_fraction_coi"),
            (+0.4, "if_hphob"),
            (-0.3, "drift_55_59_dist_mae"),
        ]
        base_logit, temp = -0.55, 1.50
    elif regime == "small_molecule":
        # v20 SM scorer: pure-chemistry ligand-polarity-adaptive weights (median frac_NO=0.241 across all 77 SM targets!)
        # Polar ligands (frac_NO>=0.24: biotin, apixaban, caffeine, NAD) favor H-bonds & gentle hphob;
        # Hydrophobic ligands (frac_NO<0.24: retinal, BODIPY, heme) favor hydrophobic pockets & low loop;
        # Metal ions (n_lig_atoms<4: Cu_ideal) disable if_hphob.
        n_lig_at = int(regime_info.get("n_lig_atoms", 0))
        is_polar_lig = float(regime_info.get("lig_polar_frac", 0.0)) >= 0.24
        if n_lig_at < 4:
            hphob_w, hb_w, loop_w = 0.0, 0.80, -0.45
        elif is_polar_lig:
            hphob_w, hb_w, loop_w = 0.45, 0.95, -0.45
        else:
            hphob_w, hb_w, loop_w = 0.70, 0.80, -0.60
        terms = [
            (-1.2, "d75_dist_mae"),
            (-1.0, "d75_tgt_b_rmsd"),
            (-1.0, "d75_b_part_rmsd"),
            (-1.2, "c35_dist_mae"),
            (-1.1, "c35_b_part_rmsd"),
            (-0.9, "c35_cpx_rmsd"),
            (-0.8, "c35_tgt_b_rmsd"),
            (-0.6, "c35_seed_cpx_rmsd"),
            (-0.9, "d40_b_part_rmsd"),
            (-0.7, "d40_tgt_b_rmsd"),
            (-0.5, "d40_dist_mae"),
            (-0.4, "d40_bb_rmsd"),
            (-0.6, "drift_40_59_tgt_b"),
            (-0.4, "drift_45_59_tgt_b"),
            (-1.0, "c35_worst_chain_b_part"),
            (-0.9, "d75_worst_chain_b_part"),
            (-0.8, "d40_worst_chain_b_part"),
            (+1.0, "min_lig_chain_burial_4p5A"),
            (+0.9, "n_iface_res"),
            (hb_w, "inter_hbonds_pair"),
            (+0.7, "contact_ms_binder"),
            (+0.6, "n_unique_aa"),
            (hphob_w, "if_hphob"),
            (loop_w, "loop_fraction_coi"),
        ]
        base_logit, temp = 0.05, 1.25
    elif regime == "motif_enzyme":
        if n_in_ctx <= 1:
            # v19 single-res Enzyme scorer: 6/6 dev+unseen validated +helix/-sheet/-loop
            terms = [
                (-1.2, "p30_b_part_rmsd"),
                (-1.0, "p30_cpx_rmsd"),
                (-0.8, "p30_dist_mae"),
                (-0.6, "p30_seed_cpx_rmsd"),
                (-0.6, "p30_bb_rmsd"),
                (-1.1, "c35_b_part_rmsd"),
                (-1.0, "c35_dist_mae"),
                (-0.9, "c35_cpx_rmsd"),
                (-0.9, "c35_seed_cpx_rmsd"),
                (-0.5, "d75_b_part_rmsd"),
                (-0.8, "d40_b_part_rmsd"),
                (-0.5, "d40_tgt_b_rmsd"),
                (-0.5, "drift_15_59_b_part"),
                (-0.8, "design_motif_allatom_rmsd"),
                (-0.6, "seq_nll_p90"),
                (-0.75, "loop_fraction_coi"),
                (-0.5, "num_ss_elements_coi"),
                (+0.70, "helix_fraction_coi"),
                (-0.60, "sheet_fraction_coi"),
                (+0.7, "contact_ms_binder"),
                (+0.5, "inter_hbonds_pair"),
            ]
        else:
            # v19 multi-res Enzyme scorer: balanced p30/d75/c35 mot_cwi + 6/6 dev+unseen validated +helix/-sheet/-loop
            terms = [
                (-1.4, "p30_mot_cwi_aa_rmsd"),
                (-1.1, "d75_mot_cwi_aa_rmsd"),
                (-0.8, "c35_mot_cwi_aa_rmsd"),
                (-0.6, "c35_mot_ca_rmsd"),
                (-1.2, "p30_b_part_rmsd"),
                (-1.0, "p30_cpx_rmsd"),
                (-1.0, "p30_bb_rmsd"),
                (-0.9, "p30_tgt_b_rmsd"),
                (-0.7, "p30_seed_cpx_rmsd"),
                (-0.8, "p30_dist_mae"),
                (-1.0, "c35_b_part_rmsd"),
                (-0.8, "c35_seed_cpx_rmsd"),
                (-0.8, "c35_dist_mae"),
                (-0.9, "d75_b_part_rmsd"),
                (-0.9, "d40_b_part_rmsd"),
                (-0.6, "drift_15_59_b_part"),
                (-0.4, "drift_15_59_dist_mae"),
                (-1.2, "design_motif_allatom_rmsd"),
                (-0.8, "design_prot_motif_allatom_rmsd"),
                (-0.8, "seq_nll_all"),
                (-0.5, "seq_nll_p90"),
                (-0.75, "loop_fraction_coi"),
                (-0.5, "num_ss_elements_coi"),
                (+0.85, "helix_fraction_coi"),
                (-0.60, "sheet_fraction_coi"),
                (+0.6, "contact_ms_binder"),
            ]
        base_logit, temp = -0.45, 1.35
    elif regime == "dna":
        # v19 DNA scorer: ALL-3 residual-validated +hbonds (0.639), +major_groove (0.590), +saltbridge (0.579),
        # -asp_glu_frac (0.572 repulsion), removing over-pushed +helix/-loop/-n_sse while keeping -sheet!
        terms = [
            (-1.4, "p30_cpx_rmsd"),
            (-1.2, "p30_bb_rmsd"),
            (-1.2, "p30_seed_cpx_rmsd"),
            (-1.1, "p30_b_part_rmsd"),
            (-1.0, "p30_dist_mae"),
            (-0.8, "p30_tgt_b_rmsd"),
            (-1.0, "p30b_cpx_rmsd"),
            (-0.9, "p30b_bb_rmsd"),
            (-0.9, "p30b_seed_cpx_rmsd"),
            (-1.2, "c35_dist_mae"),
            (-1.1, "c35_b_part_rmsd"),
            (-0.9, "c35_cpx_rmsd"),
            (-0.8, "c35_seed_cpx_rmsd"),
            (-0.7, "c35_tgt_b_rmsd"),
            (-0.9, "d75_seed_cpx_rmsd"),
            (-0.9, "d75_b_part_rmsd"),
            (-0.8, "d75_cpx_rmsd"),
            (-0.7, "d75_dist_mae"),
            (-0.6, "drift_15_59_tgt_b"),
            (-0.5, "drift_15_59_b_part"),
            (-0.5, "drift_55_59_tgt_b"),
            (+2.3, "inter_hbonds_pair"),
            (+0.8, "inter_hbonds_atom"),
            (+0.9, "dna_mg_contacts_4p5A"),
            (+0.7, "inter_saltbridge"),
            (-0.6, "asp_glu_frac"),
            (-0.5, "sheet_fraction_coi"),
            (-0.5, "val_frac"),
            (+0.5, "dna_base_polar_3p5A"),
            (+0.4, "dna_n_bases_hit"),
            (+0.4, "inter_pication"),
            (+0.3, "partner_burial_frac_5A"),
        ]
        base_logit, temp = -1.90, 1.50
    elif regime == "monomer":
        terms = [
            (-1.2, "d40_bb_rmsd"),
            (-0.9, "d40_seed_cpx_rmsd"),
            (-0.5, "loop_fraction_coi"),
            (-0.4, "rg_norm"),
        ]
        base_logit, temp = 0.30, 1.15
    else:
        terms = [
            (-1.0, "d40_cpx_rmsd"),
            (-0.8, "d40_b_part_rmsd"),
            (-0.7, "d40_seed_cpx_rmsd"),
            (+0.8, "contact_ms_binder"),
            (+0.6, "inter_hbonds_pair"),
        ]
        base_logit, temp = -0.40, 1.25

    valid_mask = ~hard_fail
    ref_mask = valid_mask if valid_mask.sum() >= 4 else np.ones(n, dtype=bool)
    raw_score = np.zeros(n, dtype=np.float64)
    w_sum = 0.0

    for w, col in terms:
        vals = np.array([float(r.get(col, float("nan"))) for r in records], dtype=np.float64)
        fin = np.isfinite(vals)
        fin_ref = fin & ref_mask
        if fin_ref.sum() < 3:
            continue
        med = float(np.median(vals[fin_ref]))
        fill_val = float(np.percentile(vals[fin_ref], 85 if w < 0 else 15)) if (fin_ref.sum() < 0.75 * ref_mask.sum()) else med
        iqr = float(np.percentile(vals[fin_ref], 75) - np.percentile(vals[fin_ref], 25))
        sd = float(np.std(vals[fin_ref]))
        scale = max(sd, iqr / 1.349, 1e-6)
        filled = np.where(fin, vals, fill_val)
        z = np.clip((filled - float(np.mean(vals[fin_ref]))) / scale, -3.5, 3.5)
        raw_score += w * z
        w_sum += abs(w)

    if w_sum > 0:
        ref_std = float(np.std(raw_score[ref_mask])) if ref_mask.sum() >= 2 else 1.0
        norm_score = (raw_score - float(np.mean(raw_score[ref_mask]))) / max(ref_std, 1e-6)
    else:
        norm_score = np.zeros(n, dtype=np.float64)

    for i, r in enumerate(records):
        if float(r.get("clash_1p5A_all", 0.0)) > 0.0:
            norm_score[i] -= 0.45
        if float(r.get("clash_1p5A_poly_lig", 0.0)) > 0.0:
            norm_score[i] -= 1.20

        if regime == "ppi":
            bb_r = float(r.get("d40_bb_rmsd", float("nan")))
            if np.isfinite(bb_r) and bb_r > 1.55:
                norm_score[i] -= min(3.0, 1.4 * (bb_r - 1.55))

        if regime == "motif_enzyme":
            # Universal soft hinge on clean t_lat=0.0 catalytic motif refold drift >1.15A vs input template SA_CWI
            # (excludes t_lat=0.35 c35_mot_cwi which Ablation 10B showed leaks input rotamers!)
            mc_vals = [float(r.get(k, float("nan"))) for k in ("p30_mot_cwi_aa_rmsd", "d75_mot_cwi_aa_rmsd")]
            mc_fin = [v for v in mc_vals if np.isfinite(v)]
            if mc_fin:
                mc_mean = float(np.mean(mc_fin))
                if mc_mean > 1.15:
                    norm_score[i] -= min(2.5, 1.5 * (mc_mean - 1.15))

        if regime == "dna":
            p30_bb = float(r.get("p30_bb_rmsd", float("nan")))
            if np.isfinite(p30_bb) and p30_bb > 1.45:
                norm_score[i] -= min(5.0, 3.2 * (p30_bb - 1.45))

    logits = base_logit + temp * norm_score
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
    probs = np.clip(probs, 0.005, 0.94)
    probs = np.where(hard_fail, 1e-5, probs)
    return norm_score, probs, hard_fail
