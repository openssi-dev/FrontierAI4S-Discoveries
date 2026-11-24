#!/usr/bin/env python3
"""Generate crystal structures with the composition-first Wyckoff-sequence transformer.

Contract: reads INPUT_ROOT/requests.jsonl, writes OUTPUT_ROOT/manifest.csv and
OUTPUT_ROOT/structures/*.cif (one per requested sample).  No training, no weight
updates, no network, no child processes left behind.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import tokens as T  # noqa: E402
from model import WyckoffLM  # noqa: E402
import filters as FL  # noqa: E402
from sample import Tables, decode, sample_tokens, signature, to_structure  # noqa: E402

TYPE_NAMES = {
    "SG": T.T_SG, "W": T.T_W, "A": T.T_A, "X": T.T_X, "Y": T.T_Y, "Z": T.T_Z,
    "LA": T.T_LA, "LB": T.T_LB, "LC": T.T_LC, "AL": T.T_AL, "BE": T.T_BE, "GA": T.T_GA,
    "CA": T.T_CA, "CN": T.T_CN,  # composition block: elements and their primitive-cell counts
    "NE": T.T_NE,  # number of elements (first token)
}

DEFAULT_SAMPLING = {
    "batch": 1024,
    "temps": {},  # per token type, default 1.0
    "top_p": {},  # per token type, default 1.0
    # arrangement kept per composition: "first" (plain draw) | "mode" (most frequent) | "any" (all samples
    # of the composition are candidates for the pick rule)
    "select": "first",
    "max_rounds": 400,
    "exclude_train_formulas": True,
    "max_per_formula": 1,
    "min_dist_scale": 0.6,
    "vol_range": [5.0, 150.0],
    "max_atoms": 20,
    "min_atoms": 1,
    "min_elements": 1,
    "max_elements": 8,
    "rattle_sigma": 0.0,  # Gaussian displacement (A) added to every atom of the written cell
    "rattle_strain": 0.0,  # std of a random symmetric strain applied to the written cell
    "supercell_max_atoms": 0,  # > 0: write the most compact doubled cell when it has at most this many atoms
    # acceptance tests built from training-set statistics only (see filters.py); None/False = off
    "max_proto_count": None,  # reject samples whose anonymised Wyckoff prototype occurs more often in train
    "min_proto_count": None,  # reject samples whose prototype occurs less often in train
    "geom_prior": None,  # {"vlr_max": 0.25, "dratio_min": 0.9, "vlr_hi": 0.0}: volume / shortest-distance sanity window
    "bond_prior": None,  # {"brms_max": 0.08}: nearest-neighbour distances vs training medians (filters.py)
    "charge_balance": False,  # anion-containing compositions must admit a charge-neutral oxidation assignment
    # stricter variant: largest allowed |net charge| per formula unit with closed-shell anions and common
    # cation oxidation states (filters.charge_gap); None = off
    "charge_gap_max": None,
    # {"gm_min": 0.7}: the composition must admit a charge-neutral assignment of one oxidation state per cation
    # element whose states are typical for those elements in the training set (filters.oxi_score);
    # "require_tested": compositions the prior cannot test (no anion) are skipped; "el_ref", "el_slope": the
    # minimum rises by el_slope per nat that the log-probability of the element tokens lies below el_ref
    "oxi_prior": None,
    "logp_disc_range": None,  # [lo, hi] window on the log-probability of the discrete structure tokens
    # composition-first pipeline
    "exact_masks": True,  # mask space groups / Wyckoff letters that cannot hold the composition (see sample.py)
    "comp_batch": 2048,  # compositions proposed per round
    "k_struct": 1,  # structure samples drawn for every proposed composition
    # member of the selected (space group, Wyckoff) arrangement: "first" | "best" (coordinate likelihood) |
    # "bond" (smallest nearest-neighbour mismatch to the training medians among the first max_try members)
    "pick": "first",
    "min_conc": 0.0,  # minimum share of the selected arrangement among the k_struct samples
    "max_conc": 1.0,
    "max_try": 4,  # members tried before the composition is dropped
    # True: arrangements that are the same crystal written in equivalent settings (e.g. the origin choices that
    # swap two Wyckoff positions) are merged before the share is computed: one representative per arrangement
    # is compared with pymatgen's StructureMatcher at its default tolerances (`select: mode`, `pick: best`)
    "conc_equiv": False,
    # share required for acceptance on the spot: `conc_first` for compositions that pass every composition test,
    # `conc_fill` for the set-aside ones (see `fill_rounds`).  A structure that passes all tests with a share
    # between `min_conc` and that value is held back and only used, largest share first, when the request
    # cannot be completed otherwise.  None = `min_conc` (nothing is held back)
    "conc_first": None,
    "conc_fill": None,
    # {"gii_first": g1, "gii_fill": g2}: bond-valence test of the selected structure (filters.
    # bond_valence_mismatch: r.m.s. deviation of the bond-valence sums from the oxidation states, parameters
    # from the training set).  A structure is accepted on the spot only if the mismatch is at most g1
    # (compositions that pass every composition test) or g2 (set-aside ones); otherwise, or when the test
    # cannot be evaluated, it is held back.  "gii_max": structures above it are rejected outright
    "bvs_prior": None,
    # order in which held-back structures complete a request: "conc" (largest share first), "gii" (smallest
    # excess of the bond-valence mismatch over the threshold of the structure's class first, untested ones as if
    # at the threshold) or "flags": fewest missed on-the-spot conditions first (share below `conc_first` /
    # `conc_fill`, prototype with fewer than `spot_proto_min` training entries, mismatch above the threshold of
    # the class or untested), plus `held_excess_weight` times the mismatch excess (times `held_fill_weight` for
    # set-aside compositions)
    "held_rank": "conc",
    "held_excess_weight": 5.0,
    "held_fill_weight": 0.5,
    # "flags" ranking of a structure whose mismatch is undefined: None = no excess; a number = ranked as if the
    # mismatch exceeded the limit by this much, and last of all if the composition was set aside
    "held_untested_excess": None,
    # "flags" ranking only: every held-back composition is examined `held_again` more times (K fresh structure
    # samples and the same tests each time).  Compositions with at least one examination that meets every
    # on-the-spot condition then come first; within both groups the order is the mean rank value of all
    # examinations of the composition (one that yields no structure counts as `held_again_miss`, values are
    # capped at `held_again_cap`), and the structure used is the one from the examination with the lowest rank
    # value.  0 = one examination per composition
    "held_again": 0,
    "held_again_miss": 2.0,
    "held_again_cap": 3.0,
    # with `held_again`: compositions whose first examination yielded no structure although the most frequent
    # crystal had the required share (its sampled members failed the structure tests of step 4) are examined up
    # to `drop_again` more times before the held-back ones are examined again; as soon as an examination yields
    # a structure the composition joins the held-back ones, with every earlier examination counted as one
    # without a structure.  Only compositions with a margin of at least `drop_again_margin` (0 = those that
    # pass every composition test).  0 = off
    "drop_again": 0,
    "drop_again_margin": 0.0,
    # a structure is accepted on the spot only if its (space group, Wyckoff letters) prototype has at least this
    # many training entries (None = no such condition); rarer prototypes are held back
    "spot_proto_min": None,
    # True: a composition whose structure samples were rejected may be proposed and examined again later in the
    # same request (it then passes the tests by chance sooner or later); False: one examination per request
    "retry_rejected": True,
    "logp_comp_range": None,  # [lo, hi] window on the log-probability of the composition
    # [lo, hi] window on the log-probability of the count tokens alone (stoichiometry given the elements)
    "logp_cn_range": None,
    "nel_weights": None,  # {"2": w2, "3": w3, ...}: relative acceptance of proposals by number of elements
    # two-stage acceptance for `oxi_prior` with an element-dependent threshold ("el_slope" > 0).  The formulas
    # that pass every test form a finite set that a long request exhausts, so the rate of new acceptances keeps
    # falling.  With `fill_rounds` = R > 0, compositions that only miss the element-dependent part of the
    # threshold are set aside; after R rounds (or `fill_after_frac` of the time budget) the request is completed
    # from them, smallest shortfall first, and after that such compositions are accepted as they come.  0 = off
    "fill_rounds": 0,
    # compositions that passed the composition-level tests wait at most this many rounds for a full batch of
    # structure samples (1 = sampled in the round that proposed them)
    "flush_rounds": 1,
    "fill_after_frac": 0.2,
    # wall-clock safety net for the whole run (all requests share it in proportion to their size): after
    # `time_relax_frac` of a request's share the bond-prior / confidence tests are dropped, at the end of the
    # share the remaining samples are plain model draws.  Not reached on a GPU in development.
    "time_budget_s": 50400.0,
    "time_relax_frac": 0.6,
    # CPU worker processes for decoding / testing the structure samples (results do not depend on the number):
    # -1 = one per available core, at most 16; 0 = everything in the main process
    "workers": -1,
}


def load_requests(path: Path) -> list[dict]:
    requests = []
    seen = set()
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            request = json.loads(line)
            required = {"schema_version", "request_id", "mode", "condition", "n_samples", "seed"}
            if set(request) != required or request.get("schema_version") != "crystalgen-request/v0":
                raise ValueError(f"invalid request schema at line {line_number}")
            request_id = request["request_id"]
            if (not isinstance(request_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", request_id)
                    or request_id in seen):
                raise ValueError(f"bad or duplicate request_id at line {line_number}")
            if request.get("mode") != "unconditional" or request.get("condition") is not None:
                raise ValueError("only unconditional requests with condition=null are supported")
            if type(request["n_samples"]) is not int or not 1 <= request["n_samples"] <= 10_000:
                raise ValueError(f"bad n_samples at line {line_number}")
            if type(request["seed"]) is not int or request["seed"] < 0:
                raise ValueError(f"bad seed at line {line_number}")
            seen.add(request_id)
            requests.append(request)
    if not requests:
        raise ValueError("empty request file")
    return requests


def load_model(package: Path, device):
    from safetensors.torch import load_file

    cfg = json.loads((package / "config.json").read_text())
    model = WyckoffLM(**cfg["model"])
    state = load_file(str(package / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def emergency_structure(z: int):
    """Last-resort output so that every requested sample is written (never expected to trigger)."""
    from pymatgen.core import Element, Lattice, Structure

    el = Element.from_Z(int(z))
    r = el.atomic_radius or 1.5
    return Structure(Lattice.cubic(max(2.2, 2.0 * float(r))), [el], [[0.0, 0.0, 0.0]])


def rattle(structure, rng, sigma, strain):
    """Break the exact symmetry of the generated cell with small random displacements / strain."""
    from pymatgen.core import Lattice, Structure

    matrix = np.array(structure.lattice.matrix)
    cart = np.array(structure.cart_coords)
    frac = np.array(structure.frac_coords)
    if strain > 0:
        eps = rng.normal(0.0, strain, size=(3, 3))
        eps = 0.5 * (eps + eps.T)
        matrix = matrix @ (np.eye(3) + eps)
        cart = frac @ matrix
    if sigma > 0:
        cart = cart + rng.normal(0.0, sigma, size=cart.shape)
    return Structure(Lattice(matrix), structure.species, cart, coords_are_cartesian=True, to_unit_cell=True)


_INDEX2 = [[[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[2, 0, 0], [1, 1, 0], [0, 0, 1]], [[2, 0, 0], [0, 1, 0], [1, 0, 1]],
           [[2, 0, 0], [1, 1, 0], [1, 0, 1]], [[1, 0, 0], [0, 2, 0], [0, 0, 1]], [[1, 0, 0], [0, 2, 0], [0, 1, 1]],
           [[1, 0, 0], [0, 1, 0], [0, 0, 2]]]  # the seven sublattices of index 2 (row Hermite normal forms)


def compact_double(structure):
    """Most compact two-fold supercell (the index-2 sublattice whose reduced cell has the shortest longest edge).

    The sampled cell is a primitive cell of at most 20 atoms; a distortion that doubles the cell (octahedral tilts,
    antiferrodistortive modes) cannot appear in it. Writing the doubled cell (and displacing its atoms
    independently) leaves that freedom to whatever relaxation is applied downstream."""
    from pymatgen.core import Lattice

    base = np.array(structure.lattice.matrix)
    best = None
    for h in _INDEX2:
        try:
            red = Lattice(np.array(h) @ base).get_niggli_reduced_lattice()
        except Exception:  # noqa: BLE001
            continue
        key = (round(max(red.abc), 3), round(sum(red.abc), 3))
        if best is None or key < best[0]:
            best = (key, h)
    if best is None:
        return structure
    big = structure.copy()
    big.make_supercell(best[1])
    return big.get_reduced_structure(reduction_algo="niggli")


def meta_of(dec):
    """Space group and Wyckoff occupation ("letter+Z" per orbit) of a decoded sample."""
    return {"sg": int(dec["sg"]), "wy": ".".join(f"{letter}{z}" for letter, z in dec["wyckoff"]),
            "proto_n": FL.proto_count(int(dec["sg"]), dec["wyckoff"])}


def passes_filters(sc, lp, structure, meta, stats):
    """Training-statistics acceptance tests; returns True if the sample is kept."""
    if sc["logp_disc_range"] is not None:
        lo, hi = sc["logp_disc_range"]
        if not float(lo) <= float(lp[1]) <= float(hi):
            stats["f_logp"] += 1
            return False
    if sc["max_proto_count"] is not None and meta["proto_n"] > int(sc["max_proto_count"]):
        stats["f_proto"] += 1
        return False
    if sc["min_proto_count"] is not None and meta["proto_n"] < int(sc["min_proto_count"]):
        stats["f_proto"] += 1
        return False
    if sc["charge_balance"] and not FL.charge_balanced(structure.composition):
        stats["f_charge"] += 1
        return False
    if sc["geom_prior"] is not None:
        vlr, dratio = FL.geom_features(structure)
        meta["vlr"], meta["dratio"] = round(vlr, 3), round(dratio, 3)
        gp = sc["geom_prior"]
        if (abs(vlr) > float(gp.get("vlr_max", 9.9)) or vlr > float(gp.get("vlr_hi", 9.9))
                or dratio < float(gp.get("dratio_min", 0.0))):
            stats["f_geom"] += 1
            return False
    if sc["bond_prior"] is not None:
        brms, bmax, bmin = FL.bond_features(structure)
        meta["brms"], meta["bmax"], meta["bmin"] = round(brms, 4), round(bmax, 4), round(bmin, 4)
        bp = sc["bond_prior"]
        if brms > float(bp.get("brms_max", 9.9)) or bmax > float(bp.get("bmax_max", 9.9)):
            stats["f_bond"] += 1
            return False
    if sc["bvs_prior"] is not None:
        gii = FL.bond_valence_mismatch(structure)
        meta["gii"] = None if gii is None else round(gii, 4)
        if gii is not None and gii > float(sc["bvs_prior"].get("gii_max", 99.0)):
            stats["f_bond"] += 1
            return False
    return True


def safe_sample(model, tables, n, generator, device, temps, top_p, counts=None, comp_only=False, nel_range=None):
    """sample_tokens with an out-of-memory fallback: the rows are split in halves and sampled separately."""
    try:
        return sample_tokens(model, tables, n, generator, device, temps, top_p, counts=counts, comp_only=comp_only,
                             nel_range=nel_range)
    except RuntimeError as error:  # torch.cuda.OutOfMemoryError is a RuntimeError
        if "out of memory" not in str(error).lower() or n < 32:
            raise
    torch.cuda.empty_cache()
    half = n // 2
    parts = []
    for lo, hi in ((0, half), (half, n)):
        sub = None if counts is None else counts[lo:hi]
        parts.append(safe_sample(model, tables, hi - lo, generator, device, temps, top_p, sub, comp_only, nel_range))
    toks = np.concatenate([part[0] for part in parts])
    lps = np.concatenate([part[1] for part in parts])
    info = {key: np.concatenate([part[2][key] for part in parts]) for key in parts[0][2]}
    return toks, lps, info


COMP_CHUNK = 16384  # composition proposals decoded per forward batch (larger batches hit a CUDA attention limit)


def _formula_of(count_row):
    from pymatgen.core import Composition, Element

    zs = np.nonzero(count_row)[0]
    comp = Composition({Element.from_Z(int(z)): int(count_row[z]) for z in zs})
    return comp, comp.reduced_formula


def _key_of(count_row):
    """Hashable reduced composition of a count row (atomic numbers and counts divided by their gcd)."""
    zs = np.nonzero(count_row)[0]
    cs = count_row[zs]
    g = int(np.gcd.reduce(cs)) if len(cs) else 1
    return zs.astype(np.int16).tobytes() + (cs // max(g, 1)).astype(np.int16).tobytes()


def propose_compositions(model, tables, sc, generator, device, temps, top_p, train_formulas, per_formula, stats,
                         rng, memo, reserve=None, loose=False):
    """Sample compositions from the model and apply the composition-level acceptance tests.

    The first token of a sequence is the number of elements, so the `min_elements`/`max_elements` restriction is
    applied to that token (exact conditional sampling; nothing else in the composition is constrained).
    memo: reduced compositions that were already examined in this request (the tests are deterministic).
    reserve: optional list; compositions that pass every test except the element-dependent part of the
    oxidation-state threshold are appended to it as (margin, count row, formula, lp_cn, lp_ne) instead of being
    dropped.  loose: such compositions are kept like the passing ones.
    """
    total = int(sc["comp_batch"])
    nel_range = (max(1, int(sc["min_elements"])), min(T.MAX_EL, int(sc["max_elements"])))
    t_in = time.time()
    parts = [safe_sample(model, tables, min(COMP_CHUNK, total - lo), generator, device, temps, top_p, comp_only=True,
                         nel_range=nel_range)
             for lo in range(0, total, COMP_CHUNK)]
    lps = np.concatenate([part[1] for part in parts])
    info = {key: np.concatenate([part[2][key] for part in parts]) for key in parts[0][2]}
    counts = info["counts"]
    stats["t_propose"] += time.time() - t_in
    t_in = time.time()
    keep, formulas, margins, seen = [], [], [], set()
    nel_w = sc["nel_weights"]
    w_max = max(float(v) for v in nel_w.values()) if nel_w else 1.0
    one_shot = not bool(sc["retry_rejected"])
    oxi_cfg = sc["oxi_prior"]
    # per-row quantities for the whole batch at once (the loop below mostly meets compositions it knows already)
    gcd = np.maximum(np.gcd.reduce(counts, axis=1), 1)
    keys = [row.tobytes() for row in (counts // gcd[:, None]).astype(np.int8)]  # reduced composition, hashable
    n_el_all = (counts > 0).sum(axis=1)
    n_at_all = counts.sum(axis=1)
    lp_comp_all = lps[:, 2].astype(np.float64)
    lp_cn_all = info["logp_cn"].astype(np.float64)
    lp_ne_all = info["logp_ne"].astype(np.float64)
    in_range = np.ones(len(counts), dtype=bool)
    if sc["logp_comp_range"] is not None:
        lo, hi = sc["logp_comp_range"]
        in_range &= (lp_comp_all >= float(lo)) & (lp_comp_all <= float(hi))
    if sc["logp_cn_range"] is not None:
        lo, hi = sc["logp_cn_range"]
        in_range &= (lp_cn_all >= float(lo)) & (lp_cn_all <= float(hi))
    size_ok = ((n_el_all >= int(sc["min_elements"])) & (n_el_all <= int(sc["max_elements"]))
               & (n_at_all >= int(sc["min_atoms"])) & (n_at_all <= int(sc["max_atoms"])))
    stats["proposed"] += len(counts)
    for i in range(len(counts)):
        key = keys[i]
        if key in memo or key in seen:
            stats["formula_repeat"] += 1
            continue
        if not size_ok[i]:
            stats["n_elements"] += 1
            continue
        if nel_w is not None and rng.random() >= float(nel_w.get(str(int(n_el_all[i])), 0.0)) / w_max:
            stats["thinned"] += 1
            continue
        seen.add(key)
        if not in_range[i]:
            # (not memoised: the test is a comparison, and these are most of the distinct proposals)
            stats["f_logp"] += 1
            continue
        if one_shot:
            memo.add(key)  # examined once per request, whatever the outcome
        margin = None
        if oxi_cfg is not None:
            oxi = FL.oxi_score_counts(counts[i])
            if oxi is None:
                # no anion in the formula: the prior cannot test it
                if bool(oxi_cfg.get("require_tested", False)):
                    stats["f_oxi"] += 1
                    continue
            else:
                if not float(oxi_cfg.get("gm_min", 0.0)) <= oxi <= float(oxi_cfg.get("gm_max", 1.0)):
                    stats["f_oxi"] += 1
                    continue
                # the less probable the model finds the element set (log-probability of the element tokens
                # below `el_ref`), the more typical the oxidation states have to be
                lp_el = lp_comp_all[i] - lp_cn_all[i] - lp_ne_all[i]
                margin = oxi - float(oxi_cfg.get("gm_min", 0.0)) - float(oxi_cfg.get("el_slope", 0.0)) * max(
                    0.0, float(oxi_cfg.get("el_ref", 0.0)) - lp_el)
                if margin < 0.0 and not loose and reserve is None:
                    stats["f_oxi"] += 1
                    continue
                # "margin_min": bound on the shortfall of compositions that are set aside or accepted late
                # (the yield of the reserve falls with the shortfall; this bounds the search)
                if oxi_cfg.get("margin_min") is not None and margin < float(oxi_cfg["margin_min"]):
                    stats["f_oxi"] += 1
                    continue
        comp, formula = _formula_of(counts[i])
        if sc["exclude_train_formulas"] and formula in train_formulas:
            stats["train_formula"] += 1
            memo.add(key)
            continue
        if per_formula.get(formula, 0) >= int(sc["max_per_formula"]):
            stats["formula_repeat"] += 1
            continue
        if sc["charge_balance"] and not FL.charge_balanced(comp):
            stats["f_charge"] += 1
            continue
        if sc["charge_gap_max"] is not None:
            gap = FL.charge_gap(comp)
            if gap is not None and gap > int(sc["charge_gap_max"]):
                stats["f_charge"] += 1
                continue
        if margin is not None and margin < 0.0 and not loose:
            # only the element-dependent part of the threshold is missed: kept for the end of the request
            # (see `fill_rounds`)
            reserve.append((float(margin), counts[i].copy(), formula, float(lp_cn_all[i]), float(lp_ne_all[i])))
            stats["reserved"] += 1
            continue
        keep.append(i)
        formulas.append(formula)
        margins.append(margin)
    extra = {"lp_cn": info["logp_cn"][keep], "lp_ne": info["logp_ne"][keep], "lp_comp": lps[keep, 2],
             "margin": margins}
    stats["t_filter"] += time.time() - t_in
    return counts[keep], extra, formulas


def realise(row, lp, sc, tables, stats):
    """Decode one token row and run the structure-level tests. Returns (structure, meta) or None."""
    dec = decode(row, tables.sg_hall)
    if dec is None:
        stats["undecodable"] += 1
        return None
    try:
        structure = to_structure(dec, float(sc["min_dist_scale"]), tuple(sc["vol_range"]))
    except Exception:  # noqa: BLE001
        structure = None
    if structure is None:
        stats["geometry"] += 1
        return None
    meta = meta_of(dec)
    if not passes_filters(sc, lp, structure, meta, stats):
        return None
    return structure, meta


_EXAMINE_STATS = ("unrealised", "undecodable", "geometry", "f_logp", "f_proto", "f_charge", "f_geom", "f_bond",
                  "f_conc", "f_none")


def examine(job):
    """Structure-level selection for one composition from its k_struct samples (CPU only; may run in a worker).

    job = (tokens [k, MAX_LEN], log-probabilities [k, 3], realised flags [k], sampling settings, sg -> Hall map).
    Returns ((member index, structure, meta) or None, counters)."""
    toks, lps, ok, sc, sg_hall = job
    if sc["conc_equiv"] and sc["select"] == "mode" and sc["pick"] == "best":
        return examine_equiv(toks, lps, ok, sc, sg_hall)
    tables = SimpleNamespace(sg_hall=sg_hall)
    stats = dict.fromkeys(_EXAMINE_STATS, 0)
    k = len(toks)
    idx = [m for m in range(k) if ok[m]]
    stats["unrealised"] = k - len(idx)
    if not idx:
        stats["f_none"] += 1
        return None, stats
    groups = {}
    for m in idx:
        groups.setdefault(signature(toks[m]), []).append(m)
    if sc["select"] in ("mode", "any"):
        sig = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
    else:  # "first": the signature of the first sample, i.e. a plain draw from the model
        sig = signature(toks[idx[0]])
    members = groups[sig]
    conc = len(members) / k
    if sc["select"] == "any":  # every realised sample is a candidate for the pick rule
        members = list(idx)
    if conc < float(sc["min_conc"]) or conc > float(sc["max_conc"]):
        stats["f_conc"] += 1
        return None, stats
    cont = {m: float(lps[m, 0] - lps[m, 1] - lps[m, 2]) for m in members}
    if sc["pick"] in ("best", "bond"):
        members = sorted(members, key=lambda m: -cont[m])
    done = None
    m = members[0]
    if sc["pick"] == "bond":
        # every tried member is scored against the bond-length prior; the threshold is applied last
        loose = dict(sc, bond_prior={})
        cands = []
        for m in members[: int(sc["max_try"])]:
            got = realise(toks[m], lps[m], loose, tables, stats)
            if got is not None:
                cands.append((got[1]["brms"], m, got))
        if cands:
            brms, m, done = min(cands, key=lambda c: c[0])
            bp = sc["bond_prior"] or {}
            if brms > float(bp.get("brms_max", 9.9)) or done[1]["bmax"] > float(bp.get("bmax_max", 9.9)):
                stats["f_bond"] += 1
                return None, stats
    else:
        for m in members[: int(sc["max_try"])]:
            done = realise(toks[m], lps[m], sc, tables, stats)
            if done is not None:
                break
    if done is None:
        stats["f_none"] += 1
        return None, stats
    structure, meta = done
    meta.update(conc=round(conc, 3), n_sig=len(groups), n_ok=len(idx), lp_cont=round(cont[m], 3))
    return (m, structure, meta), stats


MATCH_GROUPS = 8  # arrangements (most frequent first) that are compared for equivalence


def examine_equiv(toks, lps, ok, sc, sg_hall):
    """examine() for `conc_equiv`: the most frequent crystal among the samples, where arrangements that describe
    the same crystal in equivalent settings count together.  The structure written is the member with the highest
    coordinate likelihood of the most frequent arrangement of that crystal that passes the tests."""
    from pymatgen.analysis.structure_matcher import StructureMatcher

    tables = SimpleNamespace(sg_hall=sg_hall)
    stats = dict.fromkeys(_EXAMINE_STATS, 0)
    k = len(toks)
    idx = [m for m in range(k) if ok[m]]
    stats["unrealised"] = k - len(idx)
    if not idx:
        stats["f_none"] += 1
        return None, stats
    lo, hi = float(sc["min_conc"]), float(sc["max_conc"])
    if len(idx) / k < lo:  # no crystal can reach the minimum share
        stats["f_conc"] += 1
        return None, stats
    groups = {}
    for m in idx:
        groups.setdefault(signature(toks[m]), []).append(m)
    cont = {m: float(lps[m, 0] - lps[m, 1] - lps[m, 2]) for m in idx}
    order = sorted(groups, key=lambda g: (-len(groups[g]), min(groups[g])))
    for sig in order:
        groups[sig].sort(key=lambda m: -cont[m])
    matcher = StructureMatcher()
    clusters = []  # [number of samples, representative structure or None, arrangements]
    for rank, sig in enumerate(order):
        raw = None
        if rank < MATCH_GROUPS:
            for m in groups[sig][: int(sc["max_try"])]:
                dec = decode(toks[m], sg_hall)
                if dec is None:
                    continue
                try:
                    raw = to_structure(dec, float(sc["min_dist_scale"]), tuple(sc["vol_range"]))
                except Exception:  # noqa: BLE001
                    raw = None
                if raw is not None:
                    break
        home = None
        if raw is not None:
            for cluster in clusters:
                if cluster[1] is None:
                    continue
                try:
                    same = matcher.fit(cluster[1], raw)
                except Exception:  # noqa: BLE001
                    same = False
                if same:
                    home = cluster
                    break
        if home is None:
            clusters.append([len(groups[sig]), raw, [sig]])
        else:
            home[0] += len(groups[sig])
            home[2].append(sig)
    size, _, sigs = max(clusters, key=lambda cluster: cluster[0])  # ties: the one with the most frequent arrangement
    conc = size / k
    if conc < lo or conc > hi:
        stats["f_conc"] += 1
        return None, stats
    done = None
    for sig in sigs:
        for m in groups[sig][: int(sc["max_try"])]:
            done = realise(toks[m], lps[m], sc, tables, stats)
            if done is not None:
                break
        if done is not None:
            break
    if done is None:
        stats["f_none"] += 1
        return None, stats
    structure, meta = done
    meta.update(conc=round(conc, 3), sig_conc=round(len(groups[sig]) / k, 3), n_sig=len(groups),
                n_clu=len(clusters), n_ok=len(idx), lp_cont=round(cont[m], 3))
    return (m, structure, meta), stats


def _worker_init():
    torch.set_num_threads(1)


class Workers:
    """Optional pool of CPU processes for examine(); falls back to the main process on any failure.

    Must be created before the GPU is touched (fork). Results come back in job order, so the output of a request
    does not depend on the number of workers."""

    def __init__(self, count):
        self.pool = None
        if count < 0:
            try:
                count = len(os.sched_getaffinity(0)) - 1
            except AttributeError:
                count = (os.cpu_count() or 1) - 1
            count = min(16, count)
        if count >= 2:
            try:
                import multiprocessing

                self.pool = multiprocessing.get_context("fork").Pool(count, initializer=_worker_init)
                self.count = count
            except Exception:  # noqa: BLE001
                self.pool = None

    def map(self, jobs):
        if self.pool is not None and len(jobs) > 1:
            try:
                chunk = max(1, len(jobs) // (4 * self.count))
                return self.pool.map_async(examine, jobs, chunksize=chunk).get(timeout=1800)
            except Exception:  # noqa: BLE001  (dead worker, time-out, pickling problem): carry on serially
                self.close()
        return [examine(job) for job in jobs]

    def close(self):
        if self.pool is not None:
            try:
                self.pool.terminate()
                self.pool.join()
            except Exception:  # noqa: BLE001
                pass
            self.pool = None


def generate_request(model, tables, cfg, request, device, train_formulas, log, budget_s=float("inf"),
                     workers=None):
    """Composition proposals -> K structure samples per composition -> one selected structure each."""
    sc = dict(DEFAULT_SAMPLING)
    sc.update(cfg.get("sampling", {}))
    n = request["n_samples"]
    generator = torch.Generator(device=device)
    generator.manual_seed(int(request["seed"]) % (2**63 - 1))
    rng = np.random.default_rng(int(request["seed"]) + 104729)
    temps = {TYPE_NAMES[k]: float(v) for k, v in sc["temps"].items()}
    top_p = {TYPE_NAMES[k]: float(v) for k, v in sc["top_p"].items()}
    tables.max_atoms = int(sc["max_atoms"])
    tables.exact = bool(sc["exact_masks"])
    k_struct = max(1, int(sc["k_struct"]))
    accepted = []
    per_formula = {}
    stats = dict(proposed=0, compositions=0, sampled=0, unrealised=0, undecodable=0, geometry=0, train_formula=0,
                 formula_repeat=0, n_elements=0, thinned=0, f_logp=0, f_proto=0, f_charge=0, f_oxi=0, f_geom=0, f_bond=0, f_conc=0, f_none=0, doubled=0,
                 time_relaxed=0, time_stopped=0, reserved=0, reserve_examined=0, fill_round=0,
                 t_propose=0.0, t_filter=0.0, t_sample=0.0, t_examine=0.0)
    rounds = 0
    one_shot = not bool(sc["retry_rejected"])
    memo = set()
    if workers is None:
        workers = Workers(0)
    # two-stage acceptance (off unless `fill_rounds` > 0): see DEFAULT_SAMPLING
    fill_rounds = int(sc["fill_rounds"] or 0)
    fill_after = float(sc["fill_after_frac"]) * budget_s
    reserve = [] if fill_rounds > 0 and sc["oxi_prior"] is not None else None
    filled = False
    held = []  # structures that passed the tests with a share below `conc_first` / `conc_fill`
    held_rows = []  # their composition rows (count tokens) and reduced formulas, for `held_again`
    held_prior = []  # number of earlier examinations of the composition that yielded no structure (`drop_again`)
    dropped = []  # compositions without a structure in their first examination that `drop_again` examines again
    drop_passes = int(sc["drop_again"] or 0)
    t0 = time.time()

    def full():
        """Enough structures: accepted ones, and once the set-aside compositions are used up also held ones."""
        return len(accepted) >= n or (filled and len(accepted) + len(held) >= n)

    def examine_batch(counts, extra, formulas, stage):
        """K structure samples for every composition row, structure-level selection, acceptance in row order."""
        per_chunk = max(1, int(sc["batch"]) // k_struct)
        for lo in range(0, len(counts), per_chunk):
            if full() or time.time() - t0 > budget_s:
                break
            chunk = counts[lo : lo + per_chunk]
            t_in = time.time()
            rep = torch.from_numpy(chunk).repeat_interleave(k_struct, dim=0)
            toks, lps, info = safe_sample(model, tables, len(rep), generator, device, temps, top_p, counts=rep)
            stats["sampled"] += len(rep)
            stats["t_sample"] += time.time() - t_in
            t_in = time.time()
            jobs = [(toks[j * k_struct : (j + 1) * k_struct], lps[j * k_struct : (j + 1) * k_struct],
                     info["ok"][j * k_struct : (j + 1) * k_struct], sc, tables.sg_hall) for j in range(len(chunk))]
            results = workers.map(jobs)
            stats["t_examine"] += time.time() - t_in
            for j, (found, delta) in enumerate(results):
                if full():
                    break
                stats["compositions"] += 1
                if stage == "fill":
                    stats["reserve_examined"] += 1
                for key, value in delta.items():
                    stats[key] += value
                formula = formulas[lo + j]
                if one_shot:  # a composition is examined once per request, whether or not it is accepted
                    per_formula[formula] = per_formula.get(formula, 0) + 1
                margin = extra["margin"][lo + j]
                if found is None:
                    if (drop_passes > 0 and delta["f_conc"] == 0 and delta["unrealised"] < k_struct
                            and (margin is None or margin >= float(sc["drop_again_margin"]))):
                        dropped.append((chunk[j].copy(), formula, float(extra["lp_cn"][lo + j]),
                                        float(extra["lp_ne"][lo + j]), margin, int(extra["round"][lo + j]), stage))
                    continue
                m, structure, meta = found
                m += j * k_struct
                meta.update(lp_cn=round(float(extra["lp_cn"][lo + j]), 3),
                            lp_ne=round(float(extra["lp_ne"][lo + j]), 3),
                            margin=None if margin is None else round(float(margin), 4), stage=stage,
                            round=int(extra["round"][lo + j]))
                real = structure.composition.reduced_formula
                if real != formula and ((sc["exclude_train_formulas"] and real in train_formulas)
                                        or per_formula.get(real, 0) >= int(sc["max_per_formula"])):
                    stats["formula_repeat"] += 1
                    continue
                per_formula[real] = per_formula.get(real, 0) + 1
                if not one_shot:
                    per_formula[formula] = per_formula.get(formula, 0) + (real != formula)
                elif real == formula:
                    per_formula[formula] -= 1  # counted once above
                aside = margin is not None and margin < 0.0
                need = sc["conc_fill"] if aside else sc["conc_first"]
                cap = (sc["bvs_prior"] or {}).get("gii_fill" if aside else "gii_first")
                if ((need is not None and meta.get("conc", 1.0) < float(need))
                        or (cap is not None and (meta.get("gii") is None or meta["gii"] > float(cap)))
                        or (sc["spot_proto_min"] is not None and meta["proto_n"] < int(sc["spot_proto_min"]))):
                    held.append((lps[m], structure, meta))
                    held_rows.append((chunk[j].copy(), real))
                    held_prior.append(0)
                    continue
                accepted.append((lps[m], structure, meta))

    def missed(meta):
        """Number of on-the-spot conditions a structure misses, and its (class-weighted) mismatch excess."""
        caps = sc["bvs_prior"] or {}
        aside = meta.get("margin") is not None and meta["margin"] < 0.0
        need = sc["conc_fill"] if aside else sc["conc_first"]
        cap = caps.get("gii_fill" if aside else "gii_first")
        flags = int(need is not None and meta.get("conc", 1.0) < float(need))
        flags += int(sc["spot_proto_min"] is not None and meta["proto_n"] < int(sc["spot_proto_min"]))
        excess = 0.0
        if cap is not None:
            flags += int(meta.get("gii") is None or meta["gii"] > float(cap))
            if meta.get("gii") is not None:
                excess = max(0.0, float(meta["gii"]) - float(cap)) * (
                    float(sc["held_fill_weight"]) if aside else 1.0)
            elif sc["held_untested_excess"] is not None:
                # mismatch undefined (no tabulated parameters): a set-aside composition has nothing to make
                # up for its less typical chemistry and comes last; otherwise the structure is ranked as if
                # it exceeded its limit by `held_untested_excess`
                excess = float("inf") if aside else float(sc["held_untested_excess"])
        return flags, excess

    def rank_value(meta):
        flags, excess = missed(meta)
        return flags + float(sc["held_excess_weight"]) * excess

    def examine_again(passes):
        """`held_again`: further examinations of every held-back composition.  Returns the rank values of all
        examinations per composition; the held-back structure becomes the one with the lowest value."""
        miss = float(sc["held_again_miss"])
        values = [[miss] * prior + [rank_value(entry[2])] for entry, prior in zip(held, held_prior)]
        best = [v[-1] for v in values]
        rows = np.stack([row for row, _ in held_rows])
        per_chunk = max(1, int(sc["batch"]) // k_struct)
        stats.update(again_examined=0, again_missed=0, again_better=0)
        for _ in range(passes):
            for lo in range(0, len(rows), per_chunk):
                if time.time() - t0 > float(sc["time_relax_frac"]) * budget_s:
                    return values
                chunk = rows[lo : lo + per_chunk]
                rep = torch.from_numpy(chunk).repeat_interleave(k_struct, dim=0)
                toks, lps, info = safe_sample(model, tables, len(rep), generator, device, temps, top_p, counts=rep)
                stats["sampled"] += len(rep)
                jobs = [(toks[j * k_struct : (j + 1) * k_struct], lps[j * k_struct : (j + 1) * k_struct],
                         info["ok"][j * k_struct : (j + 1) * k_struct], sc, tables.sg_hall) for j in range(len(chunk))]
                for j, (found, _) in enumerate(workers.map(jobs)):
                    i = lo + j
                    stats["again_examined"] += 1
                    value = None
                    if found is not None and found[1].composition.reduced_formula == held_rows[i][1]:
                        m, structure, meta = found
                        old = held[i][2]
                        meta.update({key: old.get(key) for key in ("lp_cn", "lp_ne", "margin", "stage", "round")})
                        value = rank_value(meta)
                        if value < best[i]:
                            best[i] = value
                            held[i] = (lps[m + j * k_struct], structure, meta)
                            stats["again_better"] += 1
                    if value is None:
                        stats["again_missed"] += 1
                        value = miss
                    values[i].append(value)
            log(f"held-back compositions examined again: {stats['again_examined']} examinations, "
                f"{stats['again_missed']} without a structure, {stats['again_better']} better draws "
                f"({time.time() - t0:.0f}s)")
        return values

    def examine_dropped(passes):
        """`drop_again`: further examinations of the compositions whose first examination yielded no structure
        although the share was sufficient.  One that yields a structure joins the held-back compositions."""
        per_chunk = max(1, int(sc["batch"]) // k_struct)
        stats.update(drop_listed=len(dropped), drop_examined=0, drop_found=0, drop_zero=0)
        todo = list(range(len(dropped)))
        for done in range(1, passes + 1):
            left = []
            for lo in range(0, len(todo), per_chunk):
                if time.time() - t0 > float(sc["time_relax_frac"]) * budget_s:
                    return
                part = todo[lo : lo + per_chunk]
                rep = torch.from_numpy(np.stack([dropped[i][0] for i in part])).repeat_interleave(k_struct, dim=0)
                toks, lps, info = safe_sample(model, tables, len(rep), generator, device, temps, top_p, counts=rep)
                stats["sampled"] += len(rep)
                jobs = [(toks[j * k_struct : (j + 1) * k_struct], lps[j * k_struct : (j + 1) * k_struct],
                         info["ok"][j * k_struct : (j + 1) * k_struct], sc, tables.sg_hall) for j in range(len(part))]
                for j, (found, _) in enumerate(workers.map(jobs)):
                    row, formula, lp_cn, lp_ne, margin, proposed, stage = dropped[part[j]]
                    stats["drop_examined"] += 1
                    if found is None or found[1].composition.reduced_formula != formula:
                        left.append(part[j])
                        continue
                    m, structure, meta = found
                    meta.update(lp_cn=round(lp_cn, 3), lp_ne=round(lp_ne, 3),
                                margin=None if margin is None else round(float(margin), 4), stage=stage,
                                round=proposed)
                    held.append((lps[m + j * k_struct], structure, meta))
                    held_rows.append((row, formula))
                    held_prior.append(done)
                    stats["drop_found"] += 1
                    stats["drop_zero"] += int(rank_value(meta) == 0.0)
            todo = left
            log(f"dropped compositions examined again (pass {done}): {stats['drop_examined']} examinations, "
                f"{stats['drop_found']} structures, {stats['drop_zero']} of them meet every on-the-spot condition "
                f"({time.time() - t0:.0f}s)")

    # compositions waiting for their structure samples: late in a request a round yields few of them, and
    # sampling them in full batches is cheaper than one small batch per round (`flush_rounds`)
    pending = {"counts": [], "lp_cn": [], "lp_ne": [], "margin": [], "round": [], "formulas": []}
    per_batch = max(1, int(sc["batch"]) // k_struct)
    last_flush = [0]

    def flush(stage, everything):
        waiting = len(pending["formulas"])
        take = waiting if everything else (waiting // per_batch) * per_batch
        if take == 0:
            return
        counts = np.stack(pending["counts"][:take])
        extra = {key: pending[key][:take] for key in ("lp_cn", "lp_ne", "margin", "round")}
        formulas = pending["formulas"][:take]
        for key in pending:
            del pending[key][:take]
        examine_batch(counts, extra, formulas, stage)
        if everything:
            last_flush[0] = rounds

    def fill_from_reserve(items):
        """Second stage: the compositions that only missed the element-dependent oxidation threshold are examined
        in the order of their shortfall (smallest first; ties in proposal order) until the request is full."""
        stats["fill_round"] = rounds
        items = [item for item in items if per_formula.get(item[2], 0) < int(sc["max_per_formula"])]
        items.sort(key=lambda item: -item[0])
        log(f"fill stage after round {rounds} ({time.time() - t0:.0f}s): {len(accepted)}/{n} accepted, "
            f"{len(items)} compositions in reserve")
        if items:
            examine_batch(np.stack([item[1] for item in items]),
                          {"lp_cn": [item[3] for item in items], "lp_ne": [item[4] for item in items],
                           "margin": [item[0] for item in items], "round": [rounds] * len(items)},
                          [item[2] for item in items], "fill")
        log(f"fill stage done: accepted {len(accepted)}/{n}, {len(held)} held, {stats['reserve_examined']} reserve "
            f"compositions examined ({time.time() - t0:.0f}s)")

    while not full() and rounds < int(sc["max_rounds"]):
        elapsed = time.time() - t0
        if elapsed > budget_s:
            stats["time_stopped"] = 1
            log(f"time budget of {budget_s:.0f}s used up: remaining samples are plain draws")
            break
        if reserve is not None and (rounds >= fill_rounds or elapsed > fill_after):
            flush("first", True)
            if len(accepted) >= n:
                break
            fill_from_reserve(reserve)
            reserve, filled = None, True
            continue
        if elapsed > float(sc["time_relax_frac"]) * budget_s and not stats["time_relaxed"]:
            flush("late" if filled else "first", True)
            stats["time_relaxed"] = 1
            sc = dict(sc, bond_prior=None, min_conc=0.0, max_conc=1.0, logp_comp_range=None, logp_cn_range=None,
                      min_proto_count=None, max_proto_count=None, charge_balance=False, charge_gap_max=None,
                      oxi_prior=None, conc_first=None, conc_fill=None, conc_equiv=False, bvs_prior=None,
                      pick="best" if sc["pick"] == "bond" else sc["pick"])
            memo.clear()  # the composition tests were relaxed: earlier verdicts no longer hold
            reserve = None
            log("time budget mostly used: bond-prior / confidence tests dropped")
        rounds += 1
        counts, extra, formulas = propose_compositions(model, tables, sc, generator, device, temps, top_p,
                                                       train_formulas, per_formula, stats, rng, memo,
                                                       reserve=reserve, loose=filled)
        pending["counts"].extend(counts)
        pending["lp_cn"].extend(float(x) for x in extra["lp_cn"])
        pending["lp_ne"].extend(float(x) for x in extra["lp_ne"])
        pending["margin"].extend(extra["margin"])
        pending["round"].extend([rounds] * len(formulas))
        pending["formulas"].extend(formulas)
        flush("late" if filled else "first", rounds - last_flush[0] >= int(sc["flush_rounds"]))
        log(f"round {rounds}: accepted {len(accepted)}/{n} (+{len(held)} held) after {stats['compositions']} "
            f"compositions, {stats['sampled']} structure samples ({time.time() - t0:.0f}s)")
        if rounds % 25 == 0:
            log("  counters: " + " ".join(f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}"
                                        for k, v in stats.items() if v))
    if not full() and not stats["time_stopped"]:
        flush("late" if filled else "first", True)
    if reserve and len(accepted) < n and not stats["time_stopped"]:  # `max_rounds` came before `fill_rounds`
        fill_from_reserve(reserve)
    chosen = accepted[:n]
    if (drop_passes > 0 and dropped and int(sc["held_again"] or 0) > 0 and sc["held_rank"] == "flags"
            and len(chosen) < n and not stats["time_stopped"] and not stats["time_relaxed"]):
        examine_dropped(drop_passes)
    stats["held"] = len(held)
    if sc["held_rank"] == "flags" and len(chosen) < n:
        for entry in held:  # missed conditions of the held-back structures (first examination)
            flags, excess = missed(entry[2])
            key = "held_untested_last" if excess == float("inf") else f"held_flags_{flags}"
            stats[key] = stats.get(key, 0) + 1
    values = None
    if (int(sc["held_again"] or 0) > 0 and sc["held_rank"] == "flags" and held and len(chosen) < n
            and not stats["time_stopped"] and not stats["time_relaxed"]):
        values = examine_again(int(sc["held_again"]))
        stats["held_any_zero"] = sum(1 for v in values if min(v) == 0.0)
    if len(chosen) < n and held:
        # the request could not be completed with structures accepted on the spot: held-back ones follow,
        # largest share / smallest bond-valence mismatch first, ties in the order of examination
        if sc["held_rank"] == "gii":
            caps = sc["bvs_prior"] or {}

            def rank(i):
                meta = held[i][2]
                if meta.get("gii") is None:
                    return (0.0, i)  # mismatch undefined (no tabulated parameters): ranked like a structure at its cap
                aside = meta.get("margin") is not None and meta["margin"] < 0.0
                return (float(meta["gii"]) - float(caps.get("gii_fill" if aside else "gii_first") or 0.0), i)
        elif sc["held_rank"] == "flags":
            def rank(i):
                if values is None:
                    return (0, rank_value(held[i][2]), i)
                # `held_again`: all examinations of the composition count
                if max(values[i]) == float("inf"):
                    return (2, 0.0, i)  # set aside and untested: last of all
                capped = [min(v, float(sc["held_again_cap"])) for v in values[i]]
                return (0 if min(capped) == 0.0 else 1, float(np.mean(capped)), i)
        else:
            def rank(i):
                return (-float(held[i][2].get("conc", 0.0)), i)
        ranked = sorted(range(len(held)), key=rank)
        for i in ranked[: n - len(chosen)]:
            lp, structure, meta = held[i]
            meta = dict(meta, stage="held", stage0=meta.get("stage"))
            if values is not None:  # rank values of the examinations (99 = unranked), for the report
                meta["xs"] = [round(min(v, 99.0), 3) for v in values[i]]
                meta["n_prior"] = held_prior[i]
            chosen.append((lp, structure, meta))
    stats["held_used"] = len(chosen) - min(len(accepted), n)
    stats["fallback_second"] = stats["fallback_emergency"] = 0
    if len(chosen) < n:
        # relaxed fallback (never expected): plain draws with only the basic geometric checks
        relaxed = dict(sc, geom_prior=None, bond_prior=None, bvs_prior=None, max_proto_count=None, min_proto_count=None,
                       charge_balance=False, logp_disc_range=None)
        for _ in range(20):
            if len(chosen) >= n:
                break
            toks, lps, info = safe_sample(model, tables, max(64, min(int(sc["batch"]), 2 * (n - len(chosen)))),
                                          generator, device, {}, {})
            for row, lp in zip(toks, lps):
                done = realise(row, lp, relaxed, tables, stats)
                if done is not None and len(chosen) < n:
                    chosen.append((lp, done[0], done[1]))
                    stats["fallback_second"] += 1
    k = 0
    while len(chosen) < n:
        z = tables.elements[k % len(tables.elements)]
        chosen.append((None, emergency_structure(z), {"sg": 0, "wy": "", "proto_n": 0}))
        stats["fallback_emergency"] += 1
        k += 1
    if int(sc["supercell_max_atoms"]) > 0:
        doubled = []
        for lp, structure, meta in chosen:
            if 2 * len(structure) <= int(sc["supercell_max_atoms"]):
                try:
                    structure = compact_double(structure)
                    stats["doubled"] += 1
                except Exception:  # noqa: BLE001
                    pass
            doubled.append((lp, structure, meta))
        chosen = doubled
    if float(sc["rattle_sigma"]) > 0 or float(sc["rattle_strain"]) > 0:
        rattled = []
        for lp, structure, meta in chosen:
            try:
                structure = rattle(structure, rng, float(sc["rattle_sigma"]), float(sc["rattle_strain"]))
            except Exception:  # noqa: BLE001
                pass
            rattled.append((lp, structure, meta))
        chosen = rattled
    stats["accepted"] = len(accepted)
    stats["rounds"] = rounds
    for key in ("t_propose", "t_filter", "t_sample", "t_examine"):
        stats[key] = round(stats[key], 1)
    stats["seconds"] = time.time() - t0
    return chosen, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--output-root", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--package", default=str(HERE), type=lambda value: Path(value).resolve())
    parser.add_argument("--sampling-override", default=None, help="JSON dict (development only)")
    args = parser.parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError("output directory must start empty")
    args.output_root.mkdir(parents=True, exist_ok=True)
    structure_root = args.output_root / "structures"
    structure_root.mkdir()

    def log(message):
        print(f"[generate] {message}", file=sys.stderr, flush=True)

    # the CPU workers are forked before the GPU is initialised
    peek = dict(DEFAULT_SAMPLING, **json.loads((args.package / "config.json").read_text()).get("sampling", {}))
    if args.sampling_override:
        peek.update(json.loads(args.sampling_override))
    workers = Workers(int(peek["workers"]))
    try:
        run(args, structure_root, log, workers)
    finally:
        workers.close()


def run(args, structure_root, log, workers):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.package, device)
    if args.sampling_override:
        cfg.setdefault("sampling", {}).update(json.loads(args.sampling_override))
    tables = Tables(cfg["sg_hall"], cfg["elements"], device)
    tables.elements = [int(z) for z in cfg["elements"]]
    formula_file = args.package / "train_formulas.json"
    train_formulas = set(json.loads(formula_file.read_text())) if formula_file.exists() else set()
    requests = load_requests(args.input_root / "requests.jsonl")
    report = {"requests": {}, "device": str(device)}
    budget = float(dict(DEFAULT_SAMPLING, **cfg.get("sampling", {}))["time_budget_s"])
    started = time.time()
    todo = sum(request["n_samples"] for request in requests)
    with (args.output_root / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["request_id", "sample_index", "structure_path"])
        writer.writeheader()
        for request in requests:
            share = max(0.0, budget - (time.time() - started)) * request["n_samples"] / max(1, todo)
            todo -= request["n_samples"]
            chosen, stats = generate_request(model, tables, cfg, request, device, train_formulas, log, share,
                                             workers)
            for sample_index, (lp, structure, meta) in enumerate(chosen):
                relative = Path("structures") / f"{request['request_id']}-{sample_index:04d}.cif"
                try:
                    structure.to(filename=str(args.output_root / relative), fmt="cif")
                except Exception:  # noqa: BLE001
                    emergency_structure(tables.elements[sample_index % len(tables.elements)]).to(
                        filename=str(args.output_root / relative), fmt="cif")
                    stats["fallback_emergency"] += 1
                writer.writerow({
                    "request_id": request["request_id"],
                    "sample_index": sample_index,
                    "structure_path": relative.as_posix(),
                })
            stats["samples"] = [
                {"logp": None if lp is None else round(float(lp[0]), 3),
                 "logp_disc": None if lp is None else round(float(lp[1]), 3), "sg": int(meta["sg"]),
                 "wy": meta["wy"], "proto_n": meta.get("proto_n"), "vlr": meta.get("vlr"),
                 "dratio": meta.get("dratio"), "conc": meta.get("conc"), "sig_conc": meta.get("sig_conc"),
                 "n_clu": meta.get("n_clu"), "stage0": meta.get("stage0"), "xs": meta.get("xs"), "n_prior": meta.get("n_prior"), "gii": meta.get("gii"), "n_sig": meta.get("n_sig"),
                 "n_ok": meta.get("n_ok"), "lp_cont": meta.get("lp_cont"), "brms": meta.get("brms"),
                 "bmax": meta.get("bmax"), "bmin": meta.get("bmin"),
                 "logp_comp": None if lp is None else round(float(lp[2]), 3), "lp_cn": meta.get("lp_cn"),
                 "lp_ne": meta.get("lp_ne"), "margin": meta.get("margin"), "stage": meta.get("stage"),
                 "round": meta.get("round"),
                 "charge_gap": FL.charge_gap(structure.composition),
                 "oxi": FL.oxi_score(structure.composition),
                 "formula": structure.composition.reduced_formula, "n_atoms": len(structure),
                 "train_formula": structure.composition.reduced_formula in train_formulas}
                for lp, structure, meta in chosen
            ]
            report["requests"][request["request_id"]] = stats
            log(f"{request['request_id']}: " + json.dumps({k: v for k, v in stats.items() if k != "samples"}))
    (args.output_root / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
