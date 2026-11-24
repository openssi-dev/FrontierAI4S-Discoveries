"""Inverse branch: spectrum + hypothesized precursor formula -> molecular fingerprint.

A formula transformer in the spirit of MIST (Goldman et al. 2023), written for this task:

* every observed peak is annotated with the sub-formula of a *hypothesized* precursor formula
  that explains its m/z best (``assign``; mass only, RDBE >= 0 as in MIST's enumeration);
* tokens = [root formula + acquisition context] + annotated peaks (sub-formula, neutral loss,
  intensity); a transformer with pairwise formula-difference attention biases;
* the root token predicts a 4096-bit Morgan fingerprint (radius 2).

At inference the hypothesized formula is the formula **of the candidate being scored** (never
a label): a spectrum is encoded once per distinct candidate formula of its pool and a
candidate is compared with the fingerprint predicted under its own formula. No precursor-m/z
mass error is used anywhere; the supplied precursor m/z is not an input of this branch.
"""
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ELEMENTS = ['C', 'N', 'P', 'O', 'S', 'Si', 'I', 'H', 'Cl', 'F', 'Br', 'B', 'Se', 'Fe', 'Co', 'As', 'Na', 'K']
MONO = np.array([12.0, 14.00307400443, 30.97376199842, 15.99491461957, 31.9720711744, 27.97692653465,
                 126.9044719, 1.00782503223, 34.968852682, 18.99840316273, 78.9183376, 11.00930536,
                 79.9165218, 55.93493633, 58.93319429, 74.92159457, 22.989769282, 38.9637064864])
INDEX = {e: i for i, e in enumerate(ELEMENTS)}
H = INDEX['H']
HEAVY = [i for i in range(len(ELEMENTS)) if i != H]
ELECTRON = 0.000548579909
ION_SHIFT = {'[M+H]+': MONO[H] - ELECTRON, '[M+Na]+': MONO[INDEX['Na']] - ELECTRON}
ADDUCTS = ('[M+H]+', '[M+Na]+')
INSTRUMENTS = ('Orbitrap', 'QTOF')            # anything else -> index 2 ("unknown")
RDBE_SIGN = np.zeros(len(ELEMENTS))
RDBE_SIGN[[INDEX['C']]] = 2
RDBE_SIGN[[INDEX['N'], INDEX['P']]] = 1
RDBE_SIGN[[INDEX['Cl'], INDEX['Br'], INDEX['I'], INDEX['F']]] = -1
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]*)([0-9]*)')
FP_BITS = 4096
MAX_PEAKS = 24            # annotated peaks stored per spectrum (strongest first)


def parse_formula(text):
    """Element-count vector of a formula string; None if it has an element outside ELEMENTS."""
    out = np.zeros(len(ELEMENTS), dtype=np.int32)
    for symbol, count in FORMULA_TOKEN.findall(text):
        index = INDEX.get(symbol)
        if index is None:
            return None
        out[index] += int(count) if count else 1
    return out


def mol_formula(mol):
    """Element-count vector of an RDKit molecule (implicit hydrogens included) or None."""
    out = np.zeros(len(ELEMENTS), dtype=np.int32)
    for atom in mol.GetAtoms():
        index = INDEX.get(atom.GetSymbol())
        if index is None:
            return None
        out[index] += 1
        out[H] += atom.GetTotalNumHs()
    return out


def fingerprint(mol):
    """Packed 4096-bit Morgan fingerprint (radius 2), uint8[512]."""
    from rdkit.Chem import rdFingerprintGenerator
    global _GENERATOR
    try:
        generator = _GENERATOR
    except NameError:
        generator = _GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    return np.packbits(generator.GetFingerprintAsNumPy(mol).astype(bool))


class SubformulaTable:
    """All heavy-atom sub-compositions of a formula, indexed by mass modulo the hydrogen mass."""

    def __init__(self, root):
        root = np.asarray(root, dtype=np.int64)
        self.root = root
        present = [i for i in HEAVY if root[i] > 0]
        grids = np.meshgrid(*[np.arange(root[i] + 1) for i in present], indexing='ij') if present else []
        combos = np.zeros((int(np.prod([root[i] + 1 for i in present])) if present else 1, len(ELEMENTS)), dtype=np.int16)
        for i, grid in zip(present, grids):
            combos[:, i] = grid.reshape(-1)
        mass = combos.astype(np.float64) @ MONO
        # RDBE = 1 + (2C + N + P - H - halogens) / 2 >= 0  ->  H <= 2 + 2C + N + P - halogens
        hmax = np.minimum(2 + combos.astype(np.int64) @ RDBE_SIGN.astype(np.int64), root[H])
        keep = hmax >= 0
        combos, mass, hmax = combos[keep], mass[keep], hmax[keep]
        residue = np.mod(mass, MONO[H])
        order = np.argsort(residue, kind='stable')
        self.combos, self.mass, self.hmax = combos[order], mass[order], hmax[order]
        residue = residue[order]
        # periodic copies so that a window never wraps
        self.residue = np.concatenate([residue - MONO[H], residue, residue + MONO[H]])
        self.count = len(residue)

    def assign(self, neutral, tolerance):
        """Best sub-formula of every neutral fragment mass.

        Returns (found[P] bool, counts[P, E] int16, error[P] float): the sub-formula with the
        smallest absolute mass error within ``tolerance[P]``.
        """
        neutral = np.asarray(neutral, dtype=np.float64)
        tolerance = np.broadcast_to(np.asarray(tolerance, dtype=np.float64), neutral.shape)
        peaks = len(neutral)
        found = np.zeros(peaks, dtype=bool)
        counts = np.zeros((peaks, len(ELEMENTS)), dtype=np.int16)
        error = np.full(peaks, np.inf)
        if peaks == 0 or self.count == 0:
            return found, counts, error
        target = np.mod(neutral, MONO[H])
        low = np.searchsorted(self.residue, target - tolerance, side='left')
        high = np.searchsorted(self.residue, target + tolerance, side='right')
        size = high - low
        total = int(size.sum())
        if total == 0:
            return found, counts, error
        peak = np.repeat(np.arange(peaks), size)
        slot = (np.arange(total) - np.repeat(np.cumsum(size) - size, size) + np.repeat(low, size)) % self.count
        gap = neutral[peak] - self.mass[slot]
        hydrogens = np.rint(gap / MONO[H]).astype(np.int64)
        err = np.abs(gap - hydrogens * MONO[H])
        ok = (hydrogens >= 0) & (hydrogens <= self.hmax[slot]) & (err <= tolerance[peak])
        if not ok.any():
            return found, counts, error
        peak, slot, hydrogens, err = peak[ok], slot[ok], hydrogens[ok], err[ok]
        order = np.lexsort((err, peak))
        peak, slot, hydrogens, err = peak[order], slot[order], hydrogens[order], err[order]
        first = np.concatenate([[True], peak[1:] != peak[:-1]])
        peak, slot, hydrogens, err = peak[first], slot[first], hydrogens[first], err[first]
        found[peak] = True
        counts[peak] = self.combos[slot]
        counts[peak, H] = hydrogens
        error[peak] = err
        return found, counts, error


def tolerance_of(mz, ppm, floor):
    return np.maximum(np.asarray(mz, dtype=np.float64) * ppm * 1e-6, floor)


def select_peaks(mzs, intensities, max_candidates=50):
    """Strongest positive peaks, square-root of max-normalized intensity (GLACIER convention)."""
    mz = np.asarray(mzs, dtype=np.float64)
    inten = np.asarray(intensities, dtype=np.float64)
    keep = (inten > 0) & np.isfinite(inten) & np.isfinite(mz) & (mz > 0)
    mz, inten = mz[keep], inten[keep]
    if len(mz) == 0:
        return mz, inten
    inten = np.sqrt(inten / inten.max())
    order = np.argsort(-inten, kind='stable')[:max_candidates]
    return mz[order], inten[order]


def annotate(table, mz, inten, adduct, ppm, floor, max_peaks=MAX_PEAKS):
    """Annotated peaks of one spectrum under one formula: (counts[K, E] uint8, inten[K] float32).

    ``mz``/``inten`` come from ``select_peaks`` (strongest first), so the result is too.
    """
    found, counts, _ = table.assign(mz - ION_SHIFT[adduct], tolerance_of(mz, ppm, floor))
    index = np.flatnonzero(found)[:max_peaks]
    return np.minimum(counts[index], 255).astype(np.uint8), inten[index].astype(np.float32)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

class CountEmbedding(nn.Module):
    """Sinusoidal features of element counts (periods 2..512) plus the scaled raw count."""

    def __init__(self, periods=(2, 4, 8, 16, 32, 64, 128, 256, 512)):
        super().__init__()
        self.register_buffer('omega', 2 * math.pi / torch.tensor(periods, dtype=torch.float32), persistent=False)
        self.dim = len(ELEMENTS) * (2 * len(periods) + 1)

    def forward(self, counts):
        x = counts.float().unsqueeze(-1)
        angle = x * self.omega
        return torch.cat([torch.sin(angle), torch.cos(angle), x / 32.0], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.mlp(self.norm2(x)))


class FormulaFormer(nn.Module):
    def __init__(self, dim=512, layers=6, heads=8, dropout=0.1, pair_dim=64, fp_bits=FP_BITS, max_energy=200.0):
        super().__init__()
        self.config = dict(dim=dim, layers=layers, heads=heads, dropout=dropout, pair_dim=pair_dim, fp_bits=fp_bits,
                           max_energy=max_energy)
        self.embed = CountEmbedding()
        self.peak_in = nn.Sequential(nn.Linear(2 * self.embed.dim + 2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.root_in = nn.Sequential(nn.Linear(self.embed.dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.adduct = nn.Embedding(len(ADDUCTS), dim)
        self.instrument = nn.Embedding(len(INSTRUMENTS) + 1, dim)
        self.energy = nn.Sequential(nn.Linear(34, dim), nn.GELU(), nn.Linear(dim, dim))
        self.no_energy = nn.Parameter(torch.zeros(dim))
        self.pair = nn.Sequential(nn.Linear(self.embed.dim, pair_dim), nn.GELU(), nn.Linear(pair_dim, heads))
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, fp_bits))
        self.max_energy = max_energy

    def energy_features(self, energy):
        x = (energy.clamp(0, self.max_energy) / self.max_energy).unsqueeze(-1)
        k = torch.arange(1, 17, device=energy.device, dtype=torch.float32)
        return torch.cat([torch.sin(math.pi * x * k), torch.cos(math.pi * x * k), x, x * x], dim=-1)

    def forward(self, root, peaks, inten, mask, adduct, instrument, energy):
        """root [B,E] counts; peaks [B,K,E] counts; inten [B,K]; mask [B,K] bool (True = real peak);
        adduct, instrument [B] long; energy [B] float (NaN = not recorded). Returns logits [B, bits]."""
        root_f = root.float()
        loss = (root_f.unsqueeze(1) - peaks.float()).clamp(min=0)
        feats = torch.cat([self.embed(peaks), self.embed(loss), inten.unsqueeze(-1),
                           torch.log10(inten.clamp(min=1e-4)).unsqueeze(-1) / 4 + 1], dim=-1)
        tokens = self.peak_in(feats)
        missing = torch.isnan(energy)
        context = self.energy(self.energy_features(torch.nan_to_num(energy, nan=0.0)))
        context = torch.where(missing.unsqueeze(-1), self.no_energy.expand_as(context), context)
        cls = self.root_in(self.embed(root)) + self.adduct(adduct) + self.instrument(instrument) + context
        x = torch.cat([cls.unsqueeze(1), tokens], dim=1)
        forms = torch.cat([root_f.unsqueeze(1), peaks.float()], dim=1)
        diff = (forms.unsqueeze(2) - forms.unsqueeze(1)).abs()
        bias = self.pair(self.embed(diff)).permute(0, 3, 1, 2)
        valid = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        bias = bias.masked_fill(~valid[:, None, None, :], float('-inf')).to(x.dtype)
        for block in self.blocks:
            x = block(x, bias)
        return self.head(self.norm(x[:, 0]))


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def unpack_bits(packed):
    """uint8 [..., bits/8] (``np.packbits`` order) -> float [..., bits] on the same device."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2).float()


def pool_distances(logits, cand_formula, cand_bits, chunk=64):
    """Distances of one pool's candidates for each of its queries.

    logits [Q, F, bits]: the fingerprint predicted for query q under formula hypothesis f;
    cand_formula [C] long: formula index of every candidate (-1 = unsupported);
    cand_bits [C, bits] float 0/1. Candidate c is compared with the prediction made under ITS OWN
    formula. Returns (cosine distance [Q, C], mean bit cross-entropy [Q, C]); unsupported
    candidates get distance 1 / the pool's largest cross-entropy.
    """
    supported = cand_formula >= 0
    index = cand_formula.clamp(min=0)
    norm = cand_bits.norm(dim=-1).clamp(min=1e-6)
    cos, nll = [], []
    for start in range(0, logits.shape[0], chunk):
        part = logits[start:start + chunk].float()[:, index]                  # [q, C, bits]
        prob = torch.sigmoid(part)
        dot = (prob * cand_bits).sum(-1)
        cos.append(1 - dot / (prob.norm(dim=-1).clamp(min=1e-6) * norm))
        nll.append((F.softplus(part) - part * cand_bits).mean(-1))
    cos, nll = torch.cat(cos), torch.cat(nll)
    cos = torch.where(supported, cos, torch.ones_like(cos))
    if supported.any():
        nll = torch.where(supported, nll, nll[:, supported].max().expand_as(nll))
    return cos, nll


def power_distances(prob, cand_formula, cand_bits, power=1.0):
    """Cosine distance between ``prob ** power`` and the candidate bits, for one pool.

    prob [F, bits]: bit probabilities under every formula hypothesis (already averaged over the
    pool's spectra and over the ensemble members); cand_formula [C] long (-1 = unsupported);
    cand_bits [C, bits] float 0/1. ``power`` < 1 raises the weight of bits the model predicts with
    a low but non-zero probability. Returns [C]; unsupported candidates get distance 1.
    """
    supported = cand_formula >= 0
    p = prob.float()[cand_formula.clamp(min=0)]
    if power != 1.0:
        p = p.clamp(min=0) ** power
    dot = (p * cand_bits).sum(-1)
    cos = 1 - dot / (p.norm(dim=-1).clamp(min=1e-6) * cand_bits.norm(dim=-1).clamp(min=1e-6))
    return torch.where(supported, cos, torch.ones_like(cos))


# --------------------------------------------------------------------------
# set model: all spectra that share a candidate pool are merged into one annotated peak list
# --------------------------------------------------------------------------

SET_PEAKS = 32            # merged peaks given to the set model
_HASH = torch.tensor([0x1B873593A2C4D6E7, 0x2545F4914F6CDD1D, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179,
                      0x3C6EF372FE94F82B, 0x510E527FADE682D1, 0x6A09E667F3BCC909, 0x0B67AE8584CAA73B,
                      0x243F6A8885A308D3, 0x13198A2E03707345, 0x24093822299F31D1, 0x082EFA98EC4E6C89,
                      0x452821E638D01377, 0x3E5466CF34E90C6D, 0x40AC29B7C97C50DD, 0x3F84D5B5B5470917,
                      0x1216D5D98979FB1B, 0x4D2D08BA6C6E4F6B], dtype=torch.int64)


def merge_sets(peaks, inten, channel, valid, spectra, top=SET_PEAKS):
    """Merge the annotated peaks of several spectra of one precursor (GPU, batched).

    peaks [B, T, E] long sub-formula counts; inten [B, T] float; channel [B, T] long (adduct index
    of the source spectrum); valid [B, T] bool; spectra [B, 2] float = number of merged spectra
    per adduct. Peaks with the same sub-formula are combined; channel c of a merged peak is its
    mean intensity over the spectra of adduct c (absent = 0). The ``top`` peaks with the largest
    mean intensity over all spectra are returned: (peaks [B, top, E], inten [B, top, 2], mask).
    """
    b, t, e = peaks.shape
    device = peaks.device
    code = (peaks * _HASH.to(device)).sum(-1)
    code = torch.where(valid, code, torch.full_like(code, torch.iinfo(torch.int64).max))
    code, order = torch.sort(code, dim=1)
    peaks = peaks.gather(1, order.unsqueeze(-1).expand(-1, -1, e))
    inten = inten.gather(1, order)
    channel = channel.gather(1, order)
    valid = valid.gather(1, order)
    first = torch.ones_like(valid)
    first[:, 1:] = code[:, 1:] != code[:, :-1]
    segment = first.long().cumsum(1) - 1
    value = F.one_hot(channel, 2).to(inten.dtype) * (inten * valid).unsqueeze(-1)
    sums = torch.zeros(b, t, 2, device=device, dtype=inten.dtype).scatter_add_(1, segment.unsqueeze(-1).expand(-1, -1, 2), value)
    live = torch.zeros(b, t, device=device, dtype=torch.bool).scatter_(1, segment, valid)   # sorted: the padding is one last segment
    live &= torch.zeros(b, t, device=device, dtype=torch.bool).scatter_(1, segment, torch.ones_like(valid))
    merged = torch.zeros_like(peaks).scatter_(1, segment.unsqueeze(-1).expand(-1, -1, e), peaks)
    overall = sums.sum(-1) / spectra.sum(-1, keepdim=True).clamp(min=1)
    overall = torch.where(live, overall, torch.full_like(overall, -1.0))
    top = min(top, t)
    _, pick = torch.topk(overall, top, dim=1)
    mask = live.gather(1, pick)
    out = (sums / spectra.clamp(min=1).unsqueeze(1)).gather(1, pick.unsqueeze(-1).expand(-1, -1, 2)) * mask.unsqueeze(-1)
    return merged.gather(1, pick.unsqueeze(-1).expand(-1, -1, e)) * mask.unsqueeze(-1), out, mask


class SetFormer(nn.Module):
    """Formula transformer over a merged peak list with one intensity channel per adduct."""

    def __init__(self, dim=512, layers=6, heads=8, dropout=0.1, pair_dim=64, fp_bits=FP_BITS, max_energy=200.0):
        super().__init__()
        self.config = dict(dim=dim, layers=layers, heads=heads, dropout=dropout, pair_dim=pair_dim, fp_bits=fp_bits,
                           max_energy=max_energy)
        self.embed = CountEmbedding()
        self.peak_in = nn.Sequential(nn.Linear(2 * self.embed.dim + 4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.root_in = nn.Sequential(nn.Linear(self.embed.dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.context = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.instrument = nn.Embedding(len(INSTRUMENTS) + 1, dim)
        self.energy = nn.Sequential(nn.Linear(34, dim), nn.GELU(), nn.Linear(dim, dim))
        self.no_energy = nn.Parameter(torch.zeros(dim))
        self.pair = nn.Sequential(nn.Linear(self.embed.dim, pair_dim), nn.GELU(), nn.Linear(pair_dim, heads))
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, fp_bits))
        self.max_energy = max_energy

    energy_features = FormulaFormer.energy_features

    def forward(self, root, peaks, inten, mask, spectra, instrument, energy):
        """root [B,E]; peaks [B,K,E]; inten [B,K,2]; mask [B,K]; spectra [B,2] spectra merged per adduct;
        instrument [B] long; energy [B] mean recorded collision energy (NaN = none). Returns logits."""
        root_f = root.float()
        loss = (root_f.unsqueeze(1) - peaks.float()).clamp(min=0)
        feats = torch.cat([self.embed(peaks), self.embed(loss), inten, torch.log10(inten.clamp(min=1e-4)) / 4 + 1], dim=-1)
        tokens = self.peak_in(feats)
        missing = torch.isnan(energy)
        context = self.energy(self.energy_features(torch.nan_to_num(energy, nan=0.0)))
        context = torch.where(missing.unsqueeze(-1), self.no_energy.expand_as(context), context)
        total = spectra.sum(-1, keepdim=True).clamp(min=1)
        described = torch.cat([(spectra > 0).float(), spectra / total, torch.log2(total) / 8, (total == 1).float()], dim=-1)
        cls = self.root_in(self.embed(root)) + self.context(described) + self.instrument(instrument) + context
        x = torch.cat([cls.unsqueeze(1), tokens], dim=1)
        forms = torch.cat([root_f.unsqueeze(1), peaks.float()], dim=1)
        diff = (forms.unsqueeze(2) - forms.unsqueeze(1)).abs()
        bias = self.pair(self.embed(diff)).permute(0, 3, 1, 2)
        valid = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        bias = bias.masked_fill(~valid[:, None, None, :], float('-inf')).to(x.dtype)
        for block in self.blocks:
            x = block(x, bias)
        return self.head(self.norm(x[:, 0]))
