"""Geometry of the scored quantities from psi on the 65 x 65 grid, written the way the evaluator computes them.

Every scored quantity is a function of psi at grid nodes:
  X-points      FreeGS4E scan_for_crit: node of locally minimal |grad psi|^2 (central differences), then the
                3 x 3 quadratic stencil gives the saddle position and its flux
  psi_b         flux of the primary X-point (closest to psi_axis); psi_axis from the O-point stencil
  Rin, Rout     linear interpolation of psi_N = 1 along the grid row nearest the gap height
  boundary      marching-squares contour of psi_N = 0.995; RMS of the distances of 32 target points to it
The functions here work on batches (offline evaluation); the deployed controller has its own lean copy.
"""
import numpy as np

NR = NZ = 65
R0, R1, Z0, Z1 = 0.1, 2.0, -2.2, 2.2
DR = (R1 - R0) / (NR - 1)
DZ = (Z1 - Z0) / (NZ - 1)
RG = R0 + DR * np.arange(NR)
ZG = Z0 + DZ * np.arange(NZ)
PSI_N_BOUNDARY = 0.995


def node(iR, iZ):
    return iR * NZ + iZ


def stencil(p):
    """Quadratic critical point of 3 x 3 node blocks p[..., 3, 3] (R index first): dR, dZ, psi, det."""
    fR = 0.5 * (p[..., 2, 1] - p[..., 0, 1]) / DR
    fZ = 0.5 * (p[..., 1, 2] - p[..., 1, 0]) / DZ
    fRR = (p[..., 2, 1] - 2 * p[..., 1, 1] + p[..., 0, 1]) / DR ** 2
    fZZ = (p[..., 1, 2] - 2 * p[..., 1, 1] + p[..., 1, 0]) / DZ ** 2
    fRZ = 0.5 * (p[..., 2, 2] + p[..., 0, 0] - p[..., 0, 2] - p[..., 2, 0]) / (DR * DZ)
    det = fRR * fZZ - 0.25 * fRZ ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        dR = -(fR * fZZ - 0.5 * fRZ * fZ) / det
        dZ = -(fZ * fRR - 0.5 * fRZ * fR) / det
    psi = p[..., 1, 1] + 0.5 * (fR * dR + fZ * dZ)
    return dR, dZ, psi, det


def xpoint_window(psi, target, hr=3, hz=2):
    """X-point of each psi[n, 65, 65] nearest ``target`` (R, Z) among the scan's candidates in a node window.

    Returns (R, Z, psi_x, found). Candidates: nodes within +-hr / +-hz cells of the target's node that are strict
    local minima of the central-difference |grad psi|^2 and whose stencil is a saddle within 1.5 cells.
    """
    psi = np.asarray(psi)
    n = len(psi)
    ic = int(round((target[0] - R0) / DR)); jc = int(round((target[1] - Z0) / DZ))
    i0, i1 = max(2, ic - hr), min(NR - 3, ic + hr)
    j0, j1 = max(2, jc - hz), min(NZ - 3, jc + hz)
    blk = psi[:, i0 - 2:i1 + 3, j0 - 2:j1 + 3]
    bp2 = (0.5 * (blk[:, 2:, 1:-1] - blk[:, :-2, 1:-1]) / DR) ** 2 + (0.5 * (blk[:, 1:-1, 2:] - blk[:, 1:-1, :-2]) / DZ) ** 2
    c = bp2[:, 1:-1, 1:-1]
    ismin = np.ones(c.shape, bool)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b:
                ismin &= c < bp2[:, 1 + a:bp2.shape[1] - 1 + a, 1 + b:bp2.shape[2] - 1 + b]
    best = np.full((n, 3), np.nan); found = np.zeros(n, bool); bd = np.full(n, np.inf)
    for a in range(i1 - i0 + 1):
        for b in range(j1 - j0 + 1):
            m = ismin[:, a, b]
            if not m.any():
                continue
            p = blk[m, a + 1:a + 4, b + 1:b + 4]
            dR, dZ, px, det = stencil(p)
            ok = (det < 0) & (np.abs(dR) < 1.5 * DR) & (np.abs(dZ) < 1.5 * DZ)
            r = RG[i0 + a] + dR; z = ZG[j0 + b] + dZ
            d = np.hypot(r - target[0], z - target[1])
            idx = np.flatnonzero(m)
            take = ok & (d < bd[idx])
            ii = idx[take]
            best[ii, 0] = r[take]; best[ii, 1] = z[take]; best[ii, 2] = px[take]
            bd[ii] = d[take]; found[ii] = True
    return best[:, 0], best[:, 1], best[:, 2], found


def row_gaps(psi_row, psi_a, psi_b, r_axis):
    """Rin, Rout as FreeGS4E innerOuterSeparatrix: psi_row[n, 65] on the gap row, per-sample psi_a, psi_b, R axis."""
    psi_row = np.asarray(psi_row)
    n = len(psi_row)
    pn = (psi_row - psi_a[:, None]) / (psi_b - psi_a)[:, None]
    ia = np.argmin(np.abs(RG[None, :] - np.asarray(r_axis)[:, None]), axis=1)
    rin = np.full(n, R0); rout = np.full(n, R1)
    idx = np.arange(NR)[None, :]
    out = pn > 1.0
    inner = out & (idx < ia[:, None])
    has = inner.any(1)
    ii = np.where(has, NR - 1 - np.argmax(inner[:, ::-1], axis=1), 0)
    ii = np.minimum(ii, NR - 2)
    a, b = pn[np.arange(n), ii], pn[np.arange(n), ii + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (RG[ii] * (1.0 - b) + RG[ii + 1] * (a - 1.0)) / (a - b)
    rin = np.where(has, v, rin)
    outer = out & (idx >= ia[:, None])
    has = outer.any(1)
    io = np.where(has, np.argmax(outer, axis=1), 1)
    io = np.maximum(io, 1)
    a, b = pn[np.arange(n), io], pn[np.arange(n), io - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (RG[io] * (1.0 - b) + RG[io - 1] * (a - 1.0)) / (a - b)
    rout = np.where(has, v, rout)
    return rin, rout


def bilinear(points):
    """Node indices [m, 4] and weights for psi, dpsi/dR, dpsi/dZ at the points (bilinear cell interpolation)."""
    pts = np.asarray(points, float)
    u = (pts[:, 0] - R0) / DR; v = (pts[:, 1] - Z0) / DZ
    i = np.clip(np.floor(u).astype(int), 0, NR - 2); j = np.clip(np.floor(v).astype(int), 0, NZ - 2)
    a = u - i; b = v - j
    idx = np.stack([node(i, j), node(i + 1, j), node(i, j + 1), node(i + 1, j + 1)], axis=1)
    w = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1)
    wr = np.stack([-(1 - b), (1 - b), -b, b], axis=1) / DR
    wz = np.stack([-(1 - a), -a, (1 - a), a], axis=1) / DZ
    return idx, w, wr, wz


def point_distances(psi_flat, points, psi_a, psi_b, normals=None):
    """First-order signed distances (+ when the point is outside the boundary) of the points to psi_N = 0.995.

    psi_flat[n, 4225]; psi rises (or falls) monotonically from the axis: outside means beyond psi_995.
    If ``normals`` [m, 2] (outward unit normals of the target boundary) are given the distance is measured
    along them (psi difference / directional derivative), else along the local gradient.
    """
    idx, w, wr, wz = bilinear(points)
    p4 = psi_flat[:, idx]                                   # n, m, 4
    val = (p4 * w).sum(-1); gr = (p4 * wr).sum(-1); gz = (p4 * wz).sum(-1)
    lvl = psi_a + PSI_N_BOUNDARY * (psi_b - psi_a)
    s = np.sign(psi_b - psi_a)[:, None]
    if normals is None:
        g = np.hypot(gr, gz)
    else:
        g = np.abs(gr * normals[:, 0] + gz * normals[:, 1])
    return s * (val - lvl[:, None]) / np.maximum(g, 1e-9)


def contour_distances(psi2d, points, psi_a, psi_b):
    """Exact metric: distances of the points to the marching-squares contour (slow; one sample)."""
    from matplotlib.path import Path as MplPath
    from skimage import measure
    psi_n = (psi2d - psi_a) / (psi_b - psi_a)
    best = None
    for c in measure.find_contours(psi_n, PSI_N_BOUNDARY):
        if len(c) < 8 or np.linalg.norm(c[0] - c[-1]) > 1e-9:
            continue
        pts = np.stack([R0 + c[:, 0] * DR, Z0 + c[:, 1] * DZ], axis=1)
        if best is None or len(pts) > len(best):
            best = pts
    if best is None:
        return np.full(len(points), np.nan)
    a, b = best[:-1], best[1:]
    ab = b - a
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-18)[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    d = np.sqrt(((points[:, None, :] - proj) ** 2).sum(-1)).min(1)
    inside = MplPath(best).contains_points(points)
    return np.where(inside, -d, d)
