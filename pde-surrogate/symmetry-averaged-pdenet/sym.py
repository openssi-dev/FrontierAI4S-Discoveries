"""Symmetries of the equation families (used for training augmentation and for the group-averaged prediction at
inference). Keyed by the `dataset` metadata of a case; unknown datasets have no symmetry operations."""
import torch

# ---------------------------------------------------------------------------------------------------------------------
# Symmetry augmentation. Channel roles: vec = (component along axis 0, component along axis 1); pseudo = pseudo-scalar
# (vorticity); tens = rank-2 tensor (T00, T01, T10, T11). ops: which of flip0 / flip1 / transpose are symmetries of
# the equation *and* of the distribution of initial conditions. roll: periodic shifts (granularity per axis; 0 = none).
_D4 = ("flip0", "flip1", "transpose")
AUG = {
    "ape2d/burgers": dict(ops=_D4, vec=[(0, 1)], roll=(1, 1)),
    "ape2d/decay_turb": dict(ops=_D4, pseudo=[0], roll=(1, 1)),
    "ape2d/diff": dict(ops=("flip0", "flip1"), roll=(1, 1)),          # anisotropic diffusivity: no transpose
    "ape2d/fisher": dict(ops=_D4, roll=(1, 1)),
    "ape2d/kdv": dict(ops=("transpose",), vec=[(0, 1)], roll=(1, 1)),   # dispersion breaks the reflections
    # forcing ~ cos(4 y) along axis 1 (period 64 cells): a reflection is a symmetry when combined with a shift of
    # half a forcing period along axis 1; the rotation by pi (both flips) is one without a shift
    "ape2d/kolm_flow": dict(ops=("flip0", "flip1"), pseudo=[0], shift={"flip0": (0, 32), "flip1": (0, 32)},
                            roll=(1, 64)),
    "ape2d/ks": dict(ops=_D4, roll=(1, 1)),
    "ape2d/sh": dict(ops=_D4, roll=(1, 1)),
    "pdearena/navier_stokes_2d": dict(ops=("flip0",), vec=[(1, 2)], roll=(0, 0)),     # buoyancy along axis 1, walls
    "well/active_matter": dict(ops=_D4, vec=[(1, 2)], tens=[(3, 4, 5, 6), (7, 8, 9, 10)], roll=(1, 1)),
    "well/turbulent_radiative_layer_2D": dict(ops=(), roll=(1, 0)),   # x periodic; shear direction is fixed
}
for _g in ("alpha", "beta", "gamma", "delta", "epsilon", "theta", "iota", "kappa"):
    AUG["ape2d/gs_" + _g] = dict(ops=_D4, roll=(1, 1))


def apply_op(x, op, spec, inverse=False):
    """x: (..., C, X, Y). Applies one symmetry operation with the matching component transform (and the shift that
    belongs to it for this dataset, if any); inverse=True applies the inverse operation."""
    C = x.shape[-3]
    sh = (spec.get("shift") or {}).get(op)
    if sh and inverse:
        x = torch.roll(x, (-sh[0], -sh[1]), dims=(-2, -1))
    sign = torch.ones(C, device=x.device, dtype=x.dtype)
    perm = list(range(C))
    if op == "transpose":
        x = x.transpose(-2, -1)
        for a, b in spec.get("vec", []):
            perm[a], perm[b] = b, a
        for t00, t01, t10, t11 in spec.get("tens", []):
            perm[t00], perm[t11], perm[t01], perm[t10] = t11, t00, t10, t01
    else:
        ax = 0 if op == "flip0" else 1
        x = x.flip(-2 if ax == 0 else -1)
        for v in spec.get("vec", []):
            sign[v[ax]] = -1
        for t00, t01, t10, t11 in spec.get("tens", []):
            sign[t01] = -1
            sign[t10] = -1
    for p in spec.get("pseudo", []):
        sign[p] = -1
    if perm != list(range(C)):
        x = x[..., perm, :, :]
    x = x * sign[:, None, None]
    if sh and not inverse:
        x = torch.roll(x, sh, dims=(-2, -1))
    return x


OPS = ("flip0", "flip1", "transpose")
ROLLS = (0, 37, 75, 113, 19, 55, 93, 131)   # cells; odd offsets change the alignment with the down-sampling grid


def spec_for(name, extra=None):
    """Symmetry spec of dataset `name`; `extra` ({dataset: {key: value}}, stored with a network's configuration) adds
    the operations that network was additionally trained with."""
    spec = AUG.get(name) or {"ops": (), "roll": (0, 0)}
    e = (extra or {}).get(name)
    if e:
        spec = dict(spec)
        for k, v in e.items():
            spec[k] = tuple(v) if k in ("ops", "roll") else ([tuple(t) for t in v] if k in ("vec", "tens") else v)
    return spec


def variant(name, bits, r, X, Y, extra=None):
    """Symmetry variant: bits (1 = flip0, 2 = flip1, 4 = transpose) and periodic shift index r, restricted to what is
    a symmetry of dataset `name` on an X x Y grid -> (ops, (shift0, shift1), spec). Hashable in its first two items."""
    spec = spec_for(name, extra)
    ops = tuple(op for j, op in enumerate(OPS) if bits >> j & 1 and op in spec["ops"] and (X == Y or op != "transpose"))
    g, n = spec.get("roll", (0, 0)), (X, Y)
    sh = tuple((ROLLS[r % len(ROLLS)] // g[a] * g[a]) % n[a] if g[a] else 0 for a in range(2))
    return ops, sh, spec


def transform(x, ops, sh, spec, inverse=False):
    """Forward: operations in order, then the shift. Inverse: undo the shift, then the operations in reverse order."""
    if inverse:
        if sh != (0, 0):
            x = torch.roll(x, (-sh[0], -sh[1]), dims=(-2, -1))
        for op in reversed(ops):
            x = apply_op(x, op, spec, inverse=True)
        return x
    for op in ops:
        x = apply_op(x, op, spec)
    if sh != (0, 0):
        x = torch.roll(x, sh, dims=(-2, -1))
    return x
