"""Inference-time acceptance tests for sampled structures.

All statistics used here are derived from the MP-20 training split only:
  * train_protos.json  - how often each anonymised Wyckoff prototype (space group + the Wyckoff letters
                         occupied by each element, element names removed) occurs in the training set
  * geom_priors.json   - additive atomic volumes (non-negative least squares on training cell volumes) and
                         the shortest distance observed in training for every element pair
  * bond_priors.json   - median nearest-neighbour distance (log) for every ordered element pair (i, j) over
                         training atoms i whose nearest neighbour is of element j (pairs seen >= 20 times)
  * oxi_priors.json    - P(oxidation state | element, anion class), expectation-maximisation over the
                         charge-neutral assignments of the training formulas
  * bvs_priors.json    - bond-valence parameters R0 per (cation, oxidation state, anion): the values that make
                         the valence sums of the training-set cation sites exact (medians, >= 5 sites)
No scorer output and no external database is involved.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANIONS = {"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N", "P", "As", "H"}


def proto_key(sg, wyckoff):
    """wyckoff: list of (letter, Z) per orbit -> anonymised prototype label."""
    by = {}
    for letter, z in wyckoff:
        by.setdefault(z, []).append(letter)
    return f"{sg}|" + "_".join(sorted("".join(sorted(v)) for v in by.values()))


@lru_cache(maxsize=None)
def _protos():
    path = HERE / "train_protos.json"
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=None)
def _geom():
    path = HERE / "geom_priors.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return np.asarray(data["atomic_volume"], dtype=np.float64), data["pair_min"]


def proto_count(sg, wyckoff):
    return int(_protos().get(proto_key(sg, wyckoff), 0))


def geom_features(structure):
    """(log volume ratio to the additive-volume estimate, min over pairs of d / shortest training distance)."""
    from pymatgen.core import Element

    prior = _geom()
    if prior is None:
        return 0.0, 1.0
    vol, pair_min = prior
    z = np.array([sp.Z for sp in structure.species])
    v_pred = float(vol[z].sum())
    vlr = float(np.log(structure.volume / v_pred)) if v_pred > 0 else 0.0
    worst = 9.9
    for i, nbrs in enumerate(structure.get_all_neighbors(r=4.0)):
        for nb in nbrs:
            a, b = sorted((int(z[i]), int(nb.specie.Z)))
            ref = pair_min.get(f"{a}-{b}")
            if ref is None:
                ra = Element.from_Z(a).atomic_radius or 1.5
                rb = Element.from_Z(b).atomic_radius or 1.5
                ref = 0.75 * (float(ra) + float(rb))
            worst = min(worst, float(nb.nn_distance) / ref)
    return vlr, worst


@lru_cache(maxsize=None)
def _bonds():
    path = HERE / "bond_priors.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["median_log_nn"]


def bond_features(structure):
    """Mismatch between every atom's nearest-neighbour distance and the training median for that element
    pair: (rms, max, min) of log(d / d_train) over the atoms whose pair is covered; (0, 0, 0) if none is."""
    table = _bonds()
    if table is None:
        return 0.0, 0.0, 0.0
    z = [int(sp.Z) for sp in structure.species]
    u = []
    for i, nbrs in enumerate(structure.get_all_neighbors(r=5.0)):
        if not nbrs:
            u.append(1.0)  # no neighbour within 5 A
            continue
        nb = min(nbrs, key=lambda q: q.nn_distance)
        ref = table.get(f"{z[i]}-{int(nb.specie.Z)}")
        if ref is not None:
            u.append(float(np.log(nb.nn_distance)) - ref)
    if not u:
        return 0.0, 0.0, 0.0
    u = np.asarray(u)
    return float(np.sqrt((u ** 2).mean())), float(u.max()), float(u.min())



_CLOSED_SHELL = {"O": -2, "S": -2, "Se": -2, "Te": -2, "F": -1, "Cl": -1, "Br": -1, "I": -1, "N": -3, "H": -1}
_ANION_CLASS = {"O": "O", "F": "F", "Cl": "X", "Br": "X", "I": "X", "S": "Q", "Se": "Q", "Te": "Q", "N": "N", "H": "H"}
_GAP_CACHE = {}
_OXS_CACHE = {}


def anion_split(amount):
    """amount: {symbol: atoms per reduced formula}.  Returns (anion charge, cation symbols, anion class) or None
    when there is no anion former.  Anions = the most electronegative anion former and every O/F/Cl/Br/I/N
    present; S, Se, Te and H within 0.6 Pauling units of it also count.  They take their closed-shell charge."""
    from pymatgen.core import Element

    formers = [s for s in amount if s in _CLOSED_SHELL]
    if not formers:
        return None
    en = {s: Element(s).X for s in amount}
    top = max(formers, key=lambda s: en[s])
    anions = [s for s in formers if en[s] >= en[top] - 0.6 or s in ("O", "F", "Cl", "Br", "I", "N")]
    negative = sum(_CLOSED_SHELL[s] * amount[s] for s in anions)
    return negative, [s for s in amount if s not in anions], _ANION_CLASS[top]


@lru_cache(maxsize=None)
def positive_states(symbol):
    """Every positive oxidation state listed for the element in pymatgen's periodic-table data."""
    from pymatgen.core import Element

    el = Element(symbol)
    return tuple(sorted({int(x) for x in el.oxidation_states if x > 0} | {int(x) for x in el.common_oxidation_states if x > 0}))


def neutral_assignments(amount):
    """All charge-neutral assignments {cation symbol: state} with ONE positive oxidation state per cation
    element; None when the composition is not tested (no anion former, no cation, cation without a state)."""
    import itertools

    got = anion_split(amount)
    if got is None:
        return None
    negative, cations, _ = got
    cands = [positive_states(s) for s in cations]
    if not cations or any(not c for c in cands):
        return None
    return [dict(zip(cations, combo)) for combo in itertools.product(*cands)
            if sum(q * amount[s] for q, s in zip(combo, cations)) + negative == 0]


@lru_cache(maxsize=None)
def _oxi():
    path = HERE / "oxi_priors.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["p"]


def oxi_score(composition):
    """How typical the oxidation states are that a composition needs, judged by the training set: geometric
    mean over the cation elements of P(state | element, anion class) for the most probable charge-neutral
    assignment of one oxidation state per cation element.  The table (oxi_priors.json) is estimated from the
    training formulas alone (geom/fit_oxi.py in the research tree).  0.0 when no such assignment exists; None
    when the composition is not tested (no anion former, or no table)."""
    key = composition.reduced_formula
    if key in _OXS_CACHE:
        return _OXS_CACHE[key]
    table = _oxi()
    amount = {e.symbol: int(round(v)) for e, v in composition.reduced_composition.items()}
    out = None
    assignments = neutral_assignments(amount) if table is not None else None
    if assignments is not None:
        cls = table.get(anion_split(amount)[2], table["all"])
        best = -np.inf
        for assignment in assignments:
            lp = 0.0
            for s, q in assignment.items():
                lp += np.log(max(float(cls.get(s, table["all"].get(s, {})).get(str(q), 0.0)), 1e-6))
            best = max(best, lp / len(assignment))
        out = float(np.exp(best)) if assignments else 0.0
    _OXS_CACHE[key] = out
    return out


@lru_cache(maxsize=None)
def _z_info(z):
    """(symbol, electronegativity, closed-shell charge or None, anion class or None, positive states) of Z."""
    from pymatgen.core import Element

    symbol = Element.from_Z(int(z)).symbol
    closed = _CLOSED_SHELL.get(symbol)
    return (symbol, Element(symbol).X if closed is not None else None, closed, _ANION_CLASS.get(symbol),
            positive_states(symbol))


@lru_cache(maxsize=None)
def _z_logp(cls_name, z):
    """((state, log P(state | element, anion class)), ...) for the positive states of Z."""
    table = _oxi()
    cls = table.get(cls_name, table["all"])
    symbol = _z_info(z)[0]
    row = cls.get(symbol, table["all"].get(symbol, {}))
    return tuple((q, np.log(max(float(row.get(str(q), 0.0)), 1e-6))) for q in _z_info(z)[4])


def oxi_score_counts(count_row):
    """oxi_score for a row of atom counts indexed by atomic number (the generator's composition format).

    Same definition and same value as oxi_score(Composition); the best charge-neutral assignment is found by
    dynamic programming over the cations instead of enumerating every assignment, and pymatgen objects are only
    touched once per element."""
    if _oxi() is None:
        return None
    zs = np.nonzero(count_row)[0]
    if len(zs) == 0:
        return None
    cs = count_row[zs]
    g = int(np.gcd.reduce(cs))
    zs = [int(z) for z in zs]
    ns = [int(c) // max(g, 1) for c in cs]
    infos = [_z_info(z) for z in zs]
    formers = [j for j, info in enumerate(infos) if info[2] is not None]
    if not formers:
        return None
    top = max(formers, key=lambda j: infos[j][1])
    x_top = infos[top][1]
    negative = 0
    cations = []
    for j, info in enumerate(infos):
        if info[2] is not None and (info[1] >= x_top - 0.6 or info[0] in ("O", "F", "Cl", "Br", "I", "N")):
            negative += info[2] * ns[j]
        else:
            if not info[4]:
                return None  # a cation without a positive state: not tested
            cations.append(j)
    if not cations:
        return None
    target = -negative
    best = {0: 0.0}
    cls_name = infos[top][3]
    for j in cations:
        nxt = {}
        n_j = ns[j]
        for charge, lp in best.items():
            for q, l in _z_logp(cls_name, zs[j]):
                c2 = charge + q * n_j
                if c2 > target:
                    continue
                v = lp + l
                if v > nxt.get(c2, -np.inf):
                    nxt[c2] = v
        best = nxt
        if not best:
            return 0.0
    if target not in best:
        return 0.0
    return float(np.exp(best[target] / len(cations)))


def charge_gap(composition):
    """Smallest |net charge| per reduced formula unit when the anions take their closed-shell charge and every
    other element any mixture of its common positive oxidation states (pymatgen's periodic-table data, no
    fitted parameter).  Anions as in anion_split.  None when the composition has no anion former or a cation
    without a common positive state (such compositions are not tested)."""
    import itertools

    from pymatgen.core import Element

    key = composition.reduced_formula
    if key in _GAP_CACHE:
        return _GAP_CACHE[key]
    amount = {e.symbol: int(round(v)) for e, v in composition.reduced_composition.items()}
    got = anion_split(amount)
    gap = None
    if got is not None:
        negative, cations, _ = got
        totals = {0}
        for s in cations:
            states = [x for x in Element(s).common_oxidation_states if x > 0]
            if not states:
                totals = None
                break
            if amount[s] <= 8:
                own = {sum(c) for c in itertools.combinations_with_replacement(states, amount[s])}
            else:
                own = {x * amount[s] for x in states}
            totals = {a + b for a in totals for b in own}
        if totals is not None:
            gap = min(abs(x + negative) for x in totals)
    _GAP_CACHE[key] = gap
    return gap

_OXI_CACHE = {}


def charge_balanced(composition):
    """True if pymatgen finds a charge-neutral assignment of common oxidation states (anion-containing
    compositions only; compositions without an anion-forming element pass)."""
    symbols = [e.symbol for e in composition.elements]
    if not any(s in ANIONS for s in symbols) or len(symbols) < 2:
        return True
    key = composition.reduced_formula
    if key not in _OXI_CACHE:
        try:
            _OXI_CACHE[key] = len(composition.reduced_composition.oxi_state_guesses(max_sites=-1)) > 0
        except Exception:  # noqa: BLE001
            _OXI_CACHE[key] = False
    return _OXI_CACHE[key]


@lru_cache(maxsize=None)
def _bvs():
    path = HERE / "bvs_priors.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return float(data["b"]), float(data["cut"]), {key: float(value) for key, value in data["r0"].items()}


def oxi_assignment(composition):
    """{symbol: charge} for every element of the composition: the charge-neutral assignment that oxi_score rates
    (one positive state per cation element, the most probable one under oxi_priors.json; anions at their
    closed-shell charge).  None when the composition is not tested or has no neutral assignment."""
    table = _oxi()
    if table is None:
        return None
    amount = {e.symbol: int(round(v)) for e, v in composition.reduced_composition.items()}
    assignments = neutral_assignments(amount)
    if not assignments:
        return None
    cls = table.get(anion_split(amount)[2], table["all"])
    best, arg = -np.inf, None
    for assignment in assignments:
        lp = 0.0
        for s, q in assignment.items():
            lp += np.log(max(float(cls.get(s, table["all"].get(s, {})).get(str(q), 0.0)), 1e-6))
        if lp > best:
            best, arg = lp, assignment
    out = dict(arg)
    for s in amount:
        if s not in out:
            out[s] = _CLOSED_SHELL[s]
    return out


BVS_NEAR = 3.2  # a cation-anion contact below this distance (A) must have a tabulated bond-valence parameter


def bond_valence_mismatch(structure):
    """Global instability index of a structure under the bond-valence model, with training-set parameters.

    Every atom gets the charge of oxi_assignment; its bond-valence sum is sum_j exp((R0 - d_ij) / b) over the
    neighbours j of opposite charge within `cut`, with R0 tabulated per (cation, oxidation state, anion) in
    bvs_priors.json: the value that makes the valence sums of the training-set cation sites exact (median over
    the sites; geom/fit_bvs.py in the research tree).  Returns the r.m.s. deviation of the valence sums from the
    absolute charges over the atoms whose contacts are all tabulated (valence units); None when the composition
    has no oxidation assignment, the table is missing, or fewer than half of the atoms can be evaluated."""
    table = _bvs()
    if table is None:
        return None
    b, cut, r0s = table
    charge = oxi_assignment(structure.composition)
    if charge is None:
        return None
    sym = [sp.symbol for sp in structure.species]
    z = [int(sp.Z) for sp in structure.species]
    total, n_cov = 0.0, 0
    for i, nbrs in enumerate(structure.get_all_neighbors(r=cut)):
        qi = charge[sym[i]]
        bvs, covered = 0.0, True
        for nb in nbrs:
            j = nb.index
            qj = charge[sym[j]]
            if qi * qj >= 0:
                continue
            r0 = r0s.get(f"{z[i]}|{qi}|{z[j]}" if qi > 0 else f"{z[j]}|{qj}|{z[i]}")
            if r0 is None:
                if nb.nn_distance < BVS_NEAR:
                    covered = False
                    break
                continue
            bvs += float(np.exp((r0 - nb.nn_distance) / b))
        if covered:
            total += (bvs - abs(qi)) ** 2
            n_cov += 1
    if n_cov < 0.5 * len(sym):
        return None
    return float(np.sqrt(total / n_cov))
