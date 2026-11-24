"""Symmetry utilities shared by preprocessing (research) and generation (package).

Table-light: space-group operations come from spglib's Hall-symbol database and
Wyckoff multiplicities from pymatgen's bundled crystallographic tables.  No
structure database is used.
"""
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import spglib

LETTERS = "abcdefghijklmnopqrstuvwxyzA"


@lru_cache(maxsize=None)
def wyckoff_tables():
    local = Path(__file__).with_name("wyckoff_tables.json")
    if local.exists():
        data = json.loads(local.read_text())
        return (
            {int(k): v for k, v in data["multiplicities"].items()},
            {int(k): v for k, v in data["params"].items()},
        )
    import pymatgen.core

    root = Path(pymatgen.core.__file__).parent.parent / "analysis" / "prototypes"
    mult = json.load(gzip.open(root / "wyckoff-position-multiplicities.json.gz"))
    params = json.load(gzip.open(root / "wyckoff-position-params.json.gz"))
    return (
        {int(k): v for k, v in mult.items()},
        {int(k): v for k, v in params.items()},
    )


@lru_cache(maxsize=None)
def hall_ops(hall_number: int):
    sym = spglib.get_symmetry_from_database(hall_number)
    rot = np.asarray(sym["rotations"], dtype=np.int64)
    trans = np.asarray(sym["translations"], dtype=np.float64)
    return rot, trans


def crystal_system(sg: int) -> str:
    if sg <= 2:
        return "triclinic"
    if sg <= 15:
        return "monoclinic"
    if sg <= 74:
        return "orthorhombic"
    if sg <= 142:
        return "tetragonal"
    if sg <= 167:
        return "trigonal"
    if sg <= 194:
        return "hexagonal"
    return "cubic"


def orbit_images(rot, trans, x):
    """All images of fractional point x under the group, wrapped to [0,1)."""
    pts = np.einsum("nij,j->ni", rot, np.asarray(x, dtype=np.float64)) + trans
    return pts - np.floor(pts)


def cluster_orbit(pts, lattice, tol=0.05):
    """Greedy clustering of periodic points; returns list of cluster means (frac).

    lattice: 3x3 row-vector matrix (Angstrom); tol in Angstrom.
    """
    centers = []
    members = []
    for p in pts:
        placed = False
        for k, c in enumerate(centers):
            d = p - c
            d -= np.round(d)
            if np.linalg.norm(d @ lattice) < tol:
                members[k].append(c + d)
                placed = True
                break
        if not placed:
            centers.append(p.copy())
            members.append([p.copy()])
    out = []
    for m in members:
        mean = np.mean(m, axis=0)
        out.append(mean - np.floor(mean))
    return np.asarray(out), [len(m) for m in members]


def snap_orbit(rot, trans, x, lattice, expected_mult, tols=(0.01, 0.03, 0.08, 0.15, 0.3)):
    """Project x onto a Wyckoff position of the expected multiplicity.

    Returns (positions [m,3]) or None when no tolerance gives a closed orbit of
    the expected size.
    """
    pts = orbit_images(rot, trans, x)
    n_ops = len(pts)
    if n_ops % expected_mult:
        return None
    size = n_ops // expected_mult
    for tol in tols:
        centers, counts = cluster_orbit(pts, lattice, tol)
        if len(centers) == expected_mult and all(c == size for c in counts):
            # second pass from an exactly projected representative
            pts2 = orbit_images(rot, trans, centers[0])
            centers2, counts2 = cluster_orbit(pts2, lattice, 1e-3)
            if len(centers2) == expected_mult:
                return centers2
            return centers
        if len(centers) < expected_mult:
            return None
    return None


def lattice_from_params(sg, a, b, c, alpha, beta, gamma):
    """Apply crystal-system constraints (spglib standard settings) and build the matrix."""
    system = crystal_system(sg)
    if system == "cubic":
        b = c = a
        alpha = beta = gamma = 90.0
    elif system in ("hexagonal", "trigonal"):
        b = a
        alpha = beta = 90.0
        gamma = 120.0
    elif system == "tetragonal":
        b = a
        alpha = beta = gamma = 90.0
    elif system == "orthorhombic":
        alpha = beta = gamma = 90.0
    elif system == "monoclinic":
        alpha = gamma = 90.0
    return (a, b, c, alpha, beta, gamma)
