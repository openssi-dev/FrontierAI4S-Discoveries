"""Token layout for the composition-first Wyckoff-sequence crystal model.

Sequence:  BOS, NEL [number of elements], (element, count)*  [elements ascending in Z, counts = atoms in the
           primitive cell], END,
           SG, (Wyckoff letter, element, x, y, z)* [orbits sorted by letter, Z, coordinates], END,
           a, b, c, alpha, beta, gamma
"""
import math

import numpy as np

from symm import LETTERS, crystal_system, hall_ops, wyckoff_tables

PAD, BOS = 0, 1
SG0 = 2  # sg n -> SG0 + n - 1
W0 = SG0 + 230  # 27 letters
END = W0 + 27
A0 = END + 1  # Z -> A0 + Z - 1, Z in 1..100
NZ = 100
C0 = A0 + NZ
K = 240  # coordinate grid
L0 = C0 + K
NL = 432  # log-spaced lengths, 1% steps from 2 A
G0 = L0 + NL
NA = 181  # angles 50..140 in 0.5 deg
N0 = G0 + NA  # count c -> N0 + c - 1, c in 1..NCNT
NCNT = 20
VOCAB = N0 + NCNT

# token types
T_SG, T_W, T_A, T_X, T_Y, T_Z, T_LA, T_LB, T_LC, T_AL, T_BE, T_GA, T_NONE, T_CA, T_CN, T_NE = range(16)
N_TYPES = 16
MAX_ORBITS = 20
MAX_EL = 8
MAX_LEN = 2 + 2 * MAX_EL + 1 + 1 + 5 * MAX_ORBITS + 1 + 6  # BOS, NEL, composition, END, SG, orbits, END, lattice

TYPE_RANGE = {
    T_SG: (SG0, SG0 + 230),
    T_W: (W0, END + 1),
    T_A: (A0, A0 + NZ),
    T_X: (C0, C0 + K),
    T_Y: (C0, C0 + K),
    T_Z: (C0, C0 + K),
    T_LA: (L0, L0 + NL),
    T_LB: (L0, L0 + NL),
    T_LC: (L0, L0 + NL),
    T_AL: (G0, G0 + NA),
    T_BE: (G0, G0 + NA),
    T_GA: (G0, G0 + NA),
    T_CA: (END, A0 + NZ),  # composition element or END (end of composition)
    T_CN: (N0, N0 + NCNT),
    T_NE: (N0, N0 + MAX_EL),  # number of elements k -> N0 + k - 1 (shares the count tokens)
}


def len_to_bin(v):
    return int(np.clip(round(math.log(max(v, 1e-3) / 2.0) / 0.01), 0, NL - 1))


def bin_to_len(b):
    return 2.0 * math.exp(0.01 * b)


def ang_to_bin(v):
    return int(np.clip(round((v - 50.0) / 0.5), 0, NA - 1))


def bin_to_ang(b):
    return 50.0 + 0.5 * b


def coord_to_bin(v):
    return int(round((v - math.floor(v)) * K)) % K


def free_mask(hall, rep, tol=1e-3):
    """Which fractional coordinates of the representative are free parameters."""
    rot, trans = hall_ops(hall)
    x = np.asarray(rep, dtype=np.float64)
    d = np.einsum("nij,j->ni", rot, x) + trans - x
    d -= np.round(d)
    stab = np.abs(d).max(axis=1) < tol
    proj = rot[stab].mean(axis=0)
    return np.abs(proj).max(axis=1) > 1e-6


def lattice_free(sg):
    """Free (sampled) lattice tokens per crystal system: [a,b,c,alpha,beta,gamma]."""
    system = crystal_system(sg)
    return {
        "cubic": [1, 0, 0, 0, 0, 0],
        "hexagonal": [1, 0, 1, 0, 0, 0],
        "trigonal": [1, 0, 1, 0, 0, 0],
        "tetragonal": [1, 0, 1, 0, 0, 0],
        "orthorhombic": [1, 1, 1, 0, 0, 0],
        "monoclinic": [1, 1, 1, 0, 1, 0],
        "triclinic": [1, 1, 1, 1, 1, 1],
    }[system]


def centering(hall):
    rot, _ = hall_ops(hall)
    return int((rot == np.eye(3, dtype=np.int64)).all(axis=(1, 2)).sum())


def primitive_counts(rec):
    """Atoms per element (Z -> count) in the primitive cell of a Wyckoff record."""
    cen = centering(rec["hall"])
    out = {}
    for _letter, z, _rep, m in rec["orbits"]:
        out[int(z)] = out.get(int(z), 0) + int(m) // cen
    return out


def encode_record(rec):
    """Record -> (tokens, types, smooth flags). smooth: 0 none, 1 coord (circular), 2 lattice."""
    counts = primitive_counts(rec)
    toks, types, smooth = [BOS, N0 + len(counts) - 1], [T_NONE, T_NE], [0, 0]
    for z, c in sorted(counts.items()):
        toks += [A0 + z - 1, N0 + c - 1]
        types += [T_CA, T_CN]
        smooth += [0, 0]
    toks += [END, SG0 + rec["sg"] - 1]
    types += [T_CA, T_SG]
    smooth += [0, 0]
    for letter, z, rep, _m in rec["orbits"]:
        fm = free_mask(rec["hall"], rep)
        toks += [W0 + letter, A0 + z - 1] + [C0 + coord_to_bin(v) for v in rep]
        types += [T_W, T_A, T_X, T_Y, T_Z]
        smooth += [0, 0] + [1 if f else 0 for f in fm]
    toks.append(END)
    types.append(T_W)
    smooth.append(0)
    lf = lattice_free(rec["sg"])
    a, b, c = rec["abc"]
    al, be, ga = rec["angles"]
    toks += [L0 + len_to_bin(a), L0 + len_to_bin(b), L0 + len_to_bin(c)]
    toks += [G0 + ang_to_bin(al), G0 + ang_to_bin(be), G0 + ang_to_bin(ga)]
    types += [T_LA, T_LB, T_LC, T_AL, T_BE, T_GA]
    smooth += [2 if f else 0 for f in lf]
    return toks, types, smooth


def sg_tables():
    """Per-space-group lookup arrays used for constrained sampling."""
    import spglib

    mult, params = wyckoff_tables()
    letter_mult = np.zeros((231, 27), dtype=np.int64)
    letter_dof = np.full((231, 27), -1, dtype=np.int64)
    for sg in range(1, 231):
        for letter, m in mult[sg].items():
            letter_mult[sg, LETTERS.index(letter)] = m
            letter_dof[sg, LETTERS.index(letter)] = params[sg][letter]
    return letter_mult, letter_dof
