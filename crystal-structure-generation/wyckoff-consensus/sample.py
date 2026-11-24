"""Constrained ancestral sampling and decoding of Wyckoff sequences into crystals."""
import math

import numpy as np
import torch

import tokens as T
from symm import LETTERS, hall_ops, lattice_from_params, wyckoff_tables


class Tables:
    """Space-group lookup tensors for constrained sampling."""

    def __init__(self, sg_hall, elements, device, max_atoms=20):
        letter_mult, letter_dof = T.sg_tables()
        self.sg_hall = {int(k): int(v) for k, v in sg_hall.items()}
        centering = np.ones(231, dtype=np.int64)
        for sg, hall in self.sg_hall.items():
            rot, _ = hall_ops(hall)
            centering[sg] = int((rot == np.eye(3, dtype=np.int64)).all(axis=(1, 2)).sum())
        self.centering = torch.from_numpy(centering).to(device)
        self.letter_mult = torch.from_numpy(letter_mult).to(device)
        self.letter_dof = torch.from_numpy(letter_dof).to(device)
        sg_ok = torch.zeros(231, dtype=torch.bool)
        for sg in self.sg_hall:
            sg_ok[sg] = True
        self.sg_ok = sg_ok.to(device)
        el_ok = torch.zeros(T.NZ + 1, dtype=torch.bool)
        for z in elements:
            el_ok[int(z)] = True
        self.el_ok = el_ok.to(device)
        self.max_atoms = max_atoms
        self.reach = torch.from_numpy(reach_table(letter_mult, letter_dof, centering)).to(device)


def reach_table(letter_mult, letter_dof, centering, max_count=T.NCNT):
    """reach[sg, lmin, r]: r atoms of one element (primitive cell) can be distributed over the Wyckoff letters
    with index >= lmin (positions without a free parameter at most once, the others any number of times)."""
    reach = np.zeros((231, 28, max_count + 1), dtype=bool)
    reach[:, :, 0] = True
    for sg in range(1, 231):
        cur = np.zeros(max_count + 1, dtype=bool)
        cur[0] = True
        for letter in range(26, -1, -1):
            m = int(letter_mult[sg, letter]) // int(centering[sg])
            if letter_mult[sg, letter] > 0 and 0 < m <= max_count:
                new = cur.copy()
                if letter_dof[sg, letter] > 0:
                    for r in range(m, max_count + 1):
                        new[r] = new[r] or new[r - m]
                else:
                    new[m:] |= cur[:-m]
                cur = new
            reach[sg, letter] = cur
    return reach


def _sample_from(logits, temperature, top_p, generator):
    logits = logits / max(temperature, 1e-4)
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        cum = sp.cumsum(-1)
        drop = (cum - sp) > top_p
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
        probs = probs / probs.sum(-1, keepdim=True)
    return torch.multinomial(probs, 1, generator=generator)[:, 0]


@torch.no_grad()
def sample_tokens(model, tables, n, generator, device, temps=None, top_p=None, sg_fixed=None, counts=None,
                  comp_only=False, exact=None, nel_range=None):
    """Sample n sequences (number of elements, composition, then the structure realising it).

    nel_range: optional (lo, hi): the number-of-elements token is drawn from the model's distribution restricted
               to lo..hi (its recorded log-probability stays the unrestricted one).

    counts: optional [n, NZ + 1] long tensor (index = Z) with a prescribed primitive-cell composition; the
            composition tokens are then forced and only the structure is sampled.
    comp_only: stop after the composition (returns counts instead of full sequences).
    exact: mask space groups / Wyckoff letters / elements that leave some element count unreachable
           (per-element knapsack over the Wyckoff multiplicities), instead of only the local "fits" test.
    Returns (tokens [n, MAX_LEN], logps [n, 3] = total / discrete structure tokens / composition, info) where
    info = {"ok": composition realised exactly, "counts": [n, NZ + 1]}.
    """
    from model import type_mask_table

    temps = temps or {}
    top_p = top_p or {}
    if exact is None:
        exact = getattr(tables, "exact", True)
    tmask = type_mask_table(device)
    amp = device.type == "cuda"
    # composition-only calls stop after BOS, NEL + MAX_EL (element, count) pairs + END: a short cache is enough
    cache = model.new_cache(n, device, torch.bfloat16 if amp else torch.float32,
                            2 * T.MAX_EL + 4 if comp_only else T.MAX_LEN)
    out_toks = torch.full((n, T.MAX_LEN), T.PAD, dtype=torch.long, device=device)
    out_toks[:, 0] = T.BOS
    tok = torch.full((n,), T.BOS, dtype=torch.long, device=device)
    typ = torch.full((n,), T.T_NONE, dtype=torch.long, device=device)
    nt = torch.full((n,), T.T_NE, dtype=torch.long, device=device)
    sg = torch.zeros(n, dtype=torch.long, device=device)
    last_letter = torch.full((n,), -1, dtype=torch.long, device=device)
    cur_letter = torch.full((n,), -1, dtype=torch.long, device=device)
    cur_mult = torch.zeros(n, dtype=torch.long, device=device)
    last_z = torch.zeros(n, dtype=torch.long, device=device)
    comp_z = torch.zeros(n, dtype=torch.long, device=device)  # last composition element
    n_el = torch.zeros(n, dtype=torch.long, device=device)
    total = torch.zeros(n, dtype=torch.long, device=device)  # atoms in the primitive cell (composition)
    n_orb = torch.zeros(n, dtype=torch.long, device=device)
    logp = torch.zeros(n, device=device)
    logp_disc = torch.zeros(n, device=device)  # space group, Wyckoff letters, elements, END
    logp_comp = torch.zeros(n, device=device)
    logp_cn = torch.zeros(n, device=device)  # count tokens only: log p(stoichiometry | element sequence)
    logp_ne = torch.zeros(n, device=device)  # number-of-elements token
    dead = torch.zeros(n, dtype=torch.bool, device=device)
    forced = counts.to(device) if counts is not None else None
    nel_t = torch.zeros(n, dtype=torch.long, device=device)  # number of elements announced by the NEL token
    ks = torch.arange(1, T.MAX_EL + 1, device=device)
    el_ok_l = tables.el_ok.long()
    above = el_ok_l.flip(0).cumsum(0).flip(0) - el_ok_l  # above[z]: allowed elements with atomic number > z
    ne_lp = None
    log_w = torch.zeros(n, device=device)
    remain = torch.zeros((n, T.NZ + 1), dtype=torch.long, device=device)
    comp = torch.zeros((n, T.NZ + 1), dtype=torch.long, device=device)
    letters = torch.arange(27, device=device)
    zs = torch.arange(1, T.NZ + 1, device=device)
    cs = torch.arange(1, T.NCNT + 1, device=device)
    rows = torch.arange(n, device=device)
    sgs = torch.arange(1, 231, device=device)
    eye = torch.eye(T.MAX_EL, dtype=torch.long, device=device)
    neg = float("-inf")

    def compact():
        """Elements of the composition ([n, MAX_EL] atomic numbers, 0 = unused slot) and their open counts."""
        elz = ((comp[:, 1:] > 0).long() * zs[None]).topk(T.MAX_EL, dim=1)[0]
        rem8 = torch.where(elz > 0, remain.gather(1, elz), torch.zeros_like(elz)).clamp(0, T.NCNT)
        return elz, rem8

    for t in range(T.MAX_LEN - 1):
        if (nt == T.T_NONE).all() or (comp_only and ((nt != T.T_CA) & (nt != T.T_CN) & (nt != T.T_NE)).all()):
            break  # comp_only: every row has closed its composition (at most 2 * MAX_EL + 2 steps)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model.step(tok, typ, nt, sg, t, cache).float()
        logits = logits + tmask[nt]
        force_tok = None
        # ---- composition phase ----
        is_ne = nt == T.T_NE
        if is_ne.any():
            # log-probabilities of the number of elements before any restriction
            ne_lp = torch.log_softmax(logits[:, T.N0 : T.N0 + T.MAX_EL], dim=-1)
            lo, hi = nel_range if nel_range is not None else (1, T.MAX_EL)
            ok = (ks >= lo) & (ks <= min(hi, T.MAX_EL, tables.max_atoms))
            logits[:, T.N0 : T.N0 + T.MAX_EL] += torch.where(is_ne[:, None], torch.where(ok, 0.0, neg)[None], 0.0)
            if forced is not None:
                force_tok = torch.where(is_ne, T.N0 + (forced[:, 1:] > 0).sum(-1) - 1, -1)
        is_ca = nt == T.T_CA
        if is_ca.any():
            # exactly nel_t elements, ascending in Z, leaving enough heavier allowed elements for the rest
            left = nel_t - n_el
            ok = tables.el_ok[1:][None] & (zs[None] > comp_z[:, None])
            ok = ok & (left > 0)[:, None] & (above[1:][None] >= (left - 1)[:, None])
            end_ok = left <= 0
            full = torch.cat([torch.where(end_ok, 0.0, neg)[:, None], torch.where(ok, 0.0, neg)], dim=1)
            logits[:, T.END : T.A0 + T.NZ] += torch.where(is_ca[:, None], full, 0.0)
            if forced is not None:
                nxt_el = (forced[:, 1:] > 0) & (zs[None] > comp_z[:, None])
                has = nxt_el.any(-1)
                z_next = torch.argmax(nxt_el.long(), dim=-1) + 1
                f = torch.where(has, T.A0 + z_next - 1, T.END)
                force_tok = torch.where(is_ca, f, force_tok if force_tok is not None else -1)
        is_cn = nt == T.T_CN
        if is_cn.any():
            ok = cs[None] <= (tables.max_atoms - total - (nel_t - n_el - 1).clamp(min=0))[:, None]
            logits[:, T.N0 : T.N0 + T.NCNT] += torch.where(is_cn[:, None], torch.where(ok, 0.0, neg), 0.0)
            if forced is not None:
                f = T.N0 + forced[rows, comp_z] - 1
                force_tok = torch.where(is_cn, f, force_tok if force_tok is not None else -1)
        # ---- structure phase ----
        is_sg = nt == T.T_SG
        if is_sg.any():
            m = torch.full((231,), neg, device=device)
            m[tables.sg_ok] = 0.0
            if sg_fixed is not None:
                m[:] = neg
                m[sg_fixed] = 0.0
            if exact:
                # space groups whose Wyckoff multiplicities can hold every element count of the composition
                elz, rem8 = compact()
                feas = tables.reach[sgs[None, :, None], 0, rem8[:, None, :]].all(-1) & tables.sg_ok[1:][None]
                feas = feas | ~feas.any(-1, keepdim=True)
                m = m[None] + torch.cat([torch.zeros((n, 1), device=device), torch.where(feas, 0.0, neg)], dim=1)
            else:
                m = m[None]
            logits[:, T.SG0 : T.SG0 + 230] += torch.where(is_sg[:, None], m[:, 1:], 0.0)
        is_w = nt == T.T_W
        if is_w.any():
            mult = tables.letter_mult[sg]  # [n,27]
            dof = tables.letter_dof[sg]
            prim = mult // tables.centering[sg][:, None]
            ok = mult > 0
            ok &= letters[None] >= cur_letter[:, None]
            ok &= ~((letters[None] == cur_letter[:, None]) & (dof == 0))
            ok &= (n_orb < T.MAX_ORBITS)[:, None]
            rem = remain[:, 1:]  # [n, NZ]
            if exact:
                # a letter is allowed if some element can take it and every element count stays reachable
                elz, rem8 = compact()
                same = letters[None] == cur_letter[:, None]
                cand = (rem8[:, None, :] >= prim[:, :, None]) & (elz[:, None, :] > 0) & (prim[:, :, None] > 0)
                cand &= ~same[:, :, None] | (elz[:, None, :] >= last_z[:, None, None])
                after = rem8[:, None, None, :] - prim[:, :, None, None] * eye[None, None]  # [n, 27, e, f]
                z_ge = elz[:, None, :] >= elz[:, :, None]  # [n, e, f]: Z_f >= Z_e
                lmin = letters[None, :, None, None] + 1 - ((dof > 0)[:, :, None, None] & z_ge[:, None]).long()
                okf = (after >= 0) & tables.reach[sg[:, None, None, None], lmin, after.clamp(0, T.NCNT)]
                fit = (okf.all(-1) & cand).any(-1) & ok
            else:
                fit_any = (rem[:, None, :] >= prim[:, :, None]).any(-1)  # some element can take the letter
                later = zs[None] >= last_z[:, None]
                fit_same = ((rem * later)[:, None, :] >= prim[:, :, None]).any(-1)  # repeated letter: Z ordered
                fit = torch.where(letters[None] == cur_letter[:, None], fit_same, fit_any) & ok
            done = rem.sum(-1) == 0
            stuck = is_w & ~done & ~fit.any(-1)
            dead |= stuck
            full = torch.cat([torch.where(fit, 0.0, neg), torch.where(done | stuck, 0.0, neg)[:, None]], dim=1)
            logits[:, T.W0 : T.END + 1] += torch.where(is_w[:, None], full, 0.0)
        is_a = nt == T.T_A
        if is_a.any():
            ok = tables.el_ok[1:][None].expand(n, -1).clone()
            same = cur_letter == last_letter
            ok &= ~(same[:, None] & (zs[None] < last_z[:, None]))
            fit = (remain[:, 1:] >= cur_mult[:, None]) & ok
            if exact:
                elz, rem8 = compact()
                cand = (rem8 >= cur_mult[:, None]) & (elz > 0)
                cand &= ~same[:, None] | (elz >= last_z[:, None])
                after = rem8[:, None, :] - cur_mult[:, None, None] * eye[None]  # [n, e, f]
                z_ge = elz[:, None, :] >= elz[:, :, None]
                cl = cur_letter.clamp(0, 26)
                free = tables.letter_dof[sg, cl] > 0
                lmin = cl[:, None, None] + 1 - (free[:, None, None] & z_ge).long()
                okf = (after >= 0) & tables.reach[sg[:, None, None], lmin, after.clamp(0, T.NCNT)]
                feas8 = (okf.all(-1) & cand).long()
                feas = torch.zeros((n, T.NZ + 1), dtype=torch.long, device=device).scatter_add(1, elz, feas8)
                fit = fit & (feas[:, 1:] > 0)
            stuck = is_a & ~fit.any(-1)
            dead |= stuck
            am = torch.where(fit | (stuck[:, None] & ok), 0.0, neg)
            logits[:, T.A0 : T.A0 + T.NZ] += torch.where(is_a[:, None], am, 0.0)
        base_lp = torch.log_softmax(logits, dim=-1)
        # ---- sample per type (temperature / nucleus) ----
        new = torch.zeros(n, dtype=torch.long, device=device)
        for ty in nt.unique().tolist():
            sel = nt == ty
            if ty == T.T_NONE:
                new[sel] = T.PAD
                continue
            new[sel] = _sample_from(logits[sel], temps.get(ty, 1.0), top_p.get(ty, 1.0), generator)
        if force_tok is not None:
            new = torch.where(force_tok >= 0, force_tok, new)
        active = nt != T.T_NONE
        step_lp = torch.where(active, base_lp.gather(-1, new[:, None])[:, 0], 0.0)
        if is_ne.any():
            ne_tok = (new - T.N0).clamp(0, T.MAX_EL - 1)
            step_lp = torch.where(is_ne, ne_lp.gather(-1, ne_tok[:, None])[:, 0], step_lp)
        step_lp = torch.where(torch.isfinite(step_lp), step_lp, torch.full_like(step_lp, -50.0))
        is_c = is_ca | is_cn | is_ne
        logp += step_lp
        logp_comp += torch.where(is_c, step_lp, 0.0)
        logp_cn += torch.where(is_cn, step_lp, 0.0)
        logp_ne += torch.where(is_ne, step_lp, 0.0)
        nel_t = torch.where(is_ne, new - T.N0 + 1, nel_t)
        logp_disc += torch.where((nt <= T.T_A), step_lp, 0.0)
        # ---- state update ----
        ca_end = is_ca & (new == T.END)
        ca_el = is_ca & ~ca_end
        comp_z = torch.where(ca_el, (new - T.A0 + 1).clamp(0, T.NZ), comp_z)
        cnt = (new - T.N0 + 1).clamp(0, T.NCNT)
        add_c = torch.where(is_cn, cnt, torch.zeros_like(cnt))
        idx_c = torch.where(is_cn, comp_z, torch.zeros_like(comp_z))
        remain[rows, idx_c] += add_c
        comp[rows, idx_c] += add_c
        total = total + add_c
        n_el = n_el + is_cn.long()
        sg = torch.where(is_sg, new - T.SG0 + 1, sg)
        is_end = is_w & (new == T.END)
        is_letter = is_w & ~is_end
        letter = new - T.W0
        # cur_letter: letter of the newest orbit; last_letter: letter of the orbit before it
        last_letter = torch.where(is_letter, cur_letter, last_letter)
        cur_letter = torch.where(is_letter, letter, cur_letter)
        add = tables.letter_mult[sg, letter.clamp(0, 26)] // tables.centering[sg]
        cur_mult = torch.where(is_letter, add, cur_mult)
        n_orb = torch.where(is_letter, n_orb + 1, n_orb)
        # last_z tracks Z of the previous orbit (valid for ordering when letters are equal)
        z_new = (new - T.A0 + 1).clamp(0, T.NZ)
        last_z = torch.where(is_a, z_new, last_z)
        sub = torch.where(is_a, cur_mult, torch.zeros_like(cur_mult))
        remain[rows, torch.where(is_a, z_new, torch.zeros_like(z_new))] -= sub
        nxt = torch.full((n,), T.T_NONE, dtype=torch.long, device=device)
        nxt = torch.where(is_ne, T.T_CA, nxt)
        nxt = torch.where(ca_el, T.T_CN, nxt)
        nxt = torch.where(is_cn, T.T_CA, nxt)
        nxt = torch.where(ca_end, T.T_SG, nxt)
        nxt = torch.where(is_sg, T.T_W, nxt)
        nxt = torch.where(is_letter, T.T_A, nxt)
        nxt = torch.where(is_end, T.T_LA, nxt)
        for a, b in ((T.T_A, T.T_X), (T.T_X, T.T_Y), (T.T_Y, T.T_Z), (T.T_Z, T.T_W), (T.T_LA, T.T_LB),
                     (T.T_LB, T.T_LC), (T.T_LC, T.T_AL), (T.T_AL, T.T_BE), (T.T_BE, T.T_GA)):
            nxt = torch.where(nt == a, b, nxt)
        out_toks[:, t + 1] = new
        tok, typ, nt = new, nt, nxt
    ok = ~dead & (remain[:, 1:] == 0).all(-1) & (remain[:, 0] == 0)
    # log-probabilities under the unconstrained model (the composition part includes the number-of-elements token)
    lps = torch.stack([logp, logp_disc, logp_comp], dim=1).cpu().numpy()
    return out_toks.cpu().numpy(), lps, {"ok": ok.cpu().numpy(), "counts": comp.cpu().numpy(),
                                         "log_w": log_w.cpu().numpy(), "logp_cn": logp_cn.cpu().numpy(),
                                         "logp_ne": logp_ne.cpu().numpy()}


def signature(tok_row):
    """(space group, "letter+Z" string) read from the tokens alone (no geometry), or None."""
    row = [int(v) for v in tok_row if v != T.PAD]
    try:
        i = row.index(T.END, 1) + 1
    except ValueError:
        return None
    if i >= len(row):
        return None
    sg = row[i] - T.SG0 + 1
    i += 1
    parts = []
    while i + 1 < len(row) and row[i] != T.END:
        parts.append(f"{LETTERS[row[i] - T.W0]}{row[i + 1] - T.A0 + 1}")
        i += 5
    return sg, ".".join(parts)


def _cluster(pts, lattice, tol):
    d = pts[:, None, :] - pts[None, :, :]
    d -= np.round(d)
    dist = np.linalg.norm(d @ lattice, axis=-1)
    adj = dist < tol
    # consistent clustering requires identical neighbourhoods inside a cluster
    labels = -np.ones(len(pts), dtype=np.int64)
    k = 0
    for i in range(len(pts)):
        if labels[i] >= 0:
            continue
        members = adj[i]
        if (labels[members] >= 0).any():
            return None
        labels[members] = k
        k += 1
    centers = np.zeros((k, 3))
    counts = np.zeros(k, dtype=np.int64)
    for c in range(k):
        idx = np.where(labels == c)[0]
        ref = pts[idx[0]]
        dd = pts[idx] - ref
        dd -= np.round(dd)
        centers[c] = ref + dd.mean(axis=0)
        counts[c] = len(idx)
    return centers - np.floor(centers), counts


def snap(rot, trans, x, lattice, expected, tols=(0.02, 0.06, 0.12, 0.25, 0.4)):
    pts = np.einsum("nij,j->ni", rot, np.asarray(x, dtype=np.float64)) + trans
    pts -= np.floor(pts)
    if len(pts) % expected:
        return None
    size = len(pts) // expected
    for tol in tols:
        res = _cluster(pts, lattice, tol)
        if res is None:
            continue
        centers, counts = res
        if len(centers) == expected and (counts == size).all():
            pts2 = np.einsum("nij,j->ni", rot, centers[0]) + trans
            pts2 -= np.floor(pts2)
            res2 = _cluster(pts2, lattice, 1e-3)
            if res2 is not None and len(res2[0]) == expected:
                return res2[0]
            return centers
        if len(centers) < expected:
            return None
    return None


def decode(tok_row, sg_hall):
    """Token row -> dict(sg, lattice params, species, frac coords (conventional cell)) or None."""
    from pymatgen.core import Lattice

    row = [int(t) for t in tok_row if t != T.PAD]
    if len(row) < 13 or row[0] != T.BOS:
        return None
    try:
        i = row.index(T.END, 1) + 1  # end of the composition block
    except ValueError:
        return None
    if i + 8 >= len(row):
        return None
    sg = row[i] - T.SG0 + 1
    hall = sg_hall.get(sg)
    if hall is None:
        return None
    mult, _ = wyckoff_tables()
    i += 1
    orbits = []
    while i < len(row) and row[i] != T.END:
        if i + 4 >= len(row):
            return None
        letter = row[i] - T.W0
        z = row[i + 1] - T.A0 + 1
        xyz = [(row[i + k] - T.C0) / T.K for k in (2, 3, 4)]
        orbits.append((letter, z, xyz))
        i += 5
    lat = row[i + 1 : i + 7]
    if len(lat) < 6:
        return None
    a, b, c = (T.bin_to_len(v - T.L0) for v in lat[:3])
    al, be, ga = (T.bin_to_ang(v - T.G0) for v in lat[3:])
    a, b, c, al, be, ga = lattice_from_params(sg, a, b, c, al, be, ga)
    try:
        lattice = Lattice.from_parameters(a, b, c, al, be, ga)
        if not np.isfinite(lattice.matrix).all() or lattice.volume < 1.0:
            return None
    except Exception:  # noqa: BLE001
        return None
    rot, trans = hall_ops(hall)
    species, coords, wy = [], [], []
    for letter, z, xyz in orbits:
        m = mult[sg].get(LETTERS[letter])
        if m is None:
            return None
        pos = snap(rot, trans, xyz, lattice.matrix, m)
        if pos is None:
            return None
        species += [z] * m
        coords += list(pos)
        wy.append((LETTERS[letter], z))
    return dict(sg=sg, lattice=lattice, species=species, coords=np.asarray(coords), wyckoff=wy)


def to_structure(dec, min_dist_scale=0.6, vol_range=(5.0, 150.0)):
    """Build the primitive pymatgen Structure and apply basic geometric sanity checks."""
    from pymatgen.core import Element, Structure

    s = Structure(dec["lattice"], dec["species"], dec["coords"])
    try:
        prim = s.get_primitive_structure(tolerance=0.05)
    except Exception:  # noqa: BLE001
        prim = s
    if len(prim) > 60:
        return None
    vpa = prim.volume / len(prim)
    if not (vol_range[0] <= vpa <= vol_range[1]):
        return None
    dm = prim.distance_matrix + np.eye(len(prim)) * 1e3
    radii = np.array([_radius(sp.Z) for sp in prim.species])
    lim = min_dist_scale * (radii[:, None] + radii[None, :])
    if (dm < lim).any():
        return None
    # self-image distances (one-atom orbits in short cells)
    if min(prim.lattice.abc) < 2.0 * min_dist_scale * radii.min():
        return None
    return prim


_RADII = {}


def _radius(z):
    if z not in _RADII:
        from pymatgen.core import Element

        el = Element.from_Z(z)
        r = el.atomic_radius
        _RADII[z] = float(r) if r is not None else 1.5
    return _RADII[z]
