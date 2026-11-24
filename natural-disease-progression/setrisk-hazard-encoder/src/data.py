"""GPU-resident token store, label store and panel-eligibility helpers."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch



def _scorer():
    """Official panel rules (training-time model selection only; never needed for inference)."""
    if "/workspace/evaluation" not in sys.path:
        sys.path.insert(0, "/workspace/evaluation")
    import panel_scoring
    return panel_scoring

HORIZONS = tuple(range(30, 361, 30)) + (365,)
NUMF = 16  # numeric token features


def token_features(t: dict) -> np.ndarray:
    cnt, tt, z = t["cnt"], t["tt"], t["z"]
    f = np.zeros((len(cnt), NUMF), np.float32)
    f[:, 0] = np.log1p(cnt[:, 0]) / 3
    f[:, 1] = np.log1p(cnt[:, 1]) / 3
    f[:, 2] = np.log1p(cnt[:, 2]) / 3
    f[:, 3] = np.log1p(cnt[:, 3]) / 3
    f[:, 4] = np.log1p(np.maximum(tt[:, 0], 0)) / 4
    f[:, 5] = np.log1p(np.maximum(tt[:, 1], 0)) / 4
    f[:, 6:13] = np.nan_to_num(z, nan=0.0) / 2
    f[:, 13] = np.isnan(z[:, 0])
    f[:, 14] = np.isnan(z[:, 5])
    f[:, 15] = np.isnan(z[:, 6])
    return f


class TokenStore:
    """Flat per-(patient, code) summary tokens with offsets; batches are padded on the GPU."""

    def __init__(self, tok: dict, n_samples: int, device, max_len: int = 512):
        si = tok["si"]
        assert (np.diff(si) >= 0).all()
        counts = np.bincount(si, minlength=n_samples)
        if len(si) == 0:   # no patient has any event: one all-zero padding row keeps the padded gathers valid
            tok = {k: np.zeros((1,) + np.asarray(v).shape[1:], np.asarray(v).dtype) for k, v in tok.items()}
        self.off = torch.from_numpy(np.r_[0, np.cumsum(counts)]).to(device)
        self.kid = torch.from_numpy(tok["kid"].astype(np.int64)).to(device)
        self.pid = torch.from_numpy(tok["pid"].astype(np.int64)).to(device)
        self.ty = torch.from_numpy(tok["ty"].astype(np.int64)).to(device)
        self.f = torch.from_numpy(token_features(tok)).to(device)
        self.z = torch.from_numpy(np.nan_to_num(tok["z"][:, :5], nan=0.0)).to(device)  # last, first, min, max, mean
        self.zok = torch.from_numpy(~np.isnan(tok["z"][:, 0])).to(device)
        self.max_len = max_len
        self.device = device
        self.length = (self.off[1:] - self.off[:-1]).clamp(max=max_len)

    def bucketed(self, idx: torch.Tensor, bs: int, chunk: int) -> list:
        """Shuffle, then sort by token count inside chunks of `chunk` batches (less padding);
        the batch order is shuffled again. Drops the last partial batch."""
        perm = idx[torch.randperm(len(idx), device=idx.device)]
        perm = perm[:(len(perm) // bs) * bs]
        if chunk <= 1:
            return list(perm.split(bs))
        out = []
        for a in range(0, len(perm), bs * chunk):
            c = perm[a:a + bs * chunk]
            out.extend(c[torch.argsort(self.length[c])].split(bs))
        order = torch.randperm(len(out)).tolist()
        return [out[i] for i in order]

    def batch(self, idx: torch.Tensor) -> dict:
        start = self.off[idx]
        length = (self.off[idx + 1] - start).clamp(max=self.max_len)
        L = int(length.max().clamp(min=1))
        pos = torch.arange(L, device=self.device)[None]
        m = pos < length[:, None]
        rows = (start[:, None] + pos).clamp(max=self.kid.numel() - 1)
        rows = torch.where(m, rows, torch.zeros_like(rows))
        return {"kid": self.kid[rows] * m, "pid": self.pid[rows] * m, "ty": self.ty[rows] * m,
                "f": self.f[rows] * m[..., None], "z": self.z[rows] * m[..., None],
                "zok": self.zok[rows] & m, "mask": m}


def num_slots(art: dict) -> torch.Tensor:
    """vocabulary id -> index of its numeric (quantile-normalised) value slot, 0 = none."""
    slot = np.zeros(max(art["vocab"].values()) + 1, np.int64)
    for i, k in enumerate(sorted(art["quantiles"])):
        slot[art["vocab"][k]] = i + 1
    return torch.from_numpy(slot)


def alias_table(art: dict, width: int = 3) -> torch.Tensor:
    """vocabulary id of a raw ICD-9 diagnosis code -> ids of its candidate ICD-10 category codes
    (train-derived map in the artifact; 0 = none). Used for shared ICD-9/ICD-10 embeddings."""
    tab = np.zeros((max(art["vocab"].values()) + 1, width), np.int64)
    for k, cands in art.get("alias", {}).items():
        ids = [art["vocab"][c] for c in cands if c in art["vocab"]][:width]
        tab[art["vocab"][k], :len(ids)] = ids
    return torch.from_numpy(tab)


def demo_features(s: dict) -> np.ndarray:
    """Patient-level scalars: demographics and stay timing (all cutoff-bounded)."""
    los2 = np.nan_to_num(s["adm2"] - s["dis2"], nan=0.0)
    los1 = np.nan_to_num(s["adm1"] - s["dis1"], nan=0.0)
    gap = np.nan_to_num(s["dis1"] - s["adm2"], nan=0.0)
    f = np.stack([(s["age"] - 60) / 20, s["female"], s["old89"],
                  np.log1p(np.clip(los2, 0, 400)) / 2, np.log1p(np.clip(los1, 0, 400)) / 2,
                  np.log1p(np.clip(gap, 0, 6000)) / 4, np.isnan(s["dis1"]).astype(np.float32),
                  ((s["age"] - 60) / 20) ** 2], 1).astype(np.float32)
    return f


def demo_features_first(s: dict) -> np.ndarray:
    """Same scalars for the pseudo-index view, which ends with the stay before the index stay."""
    los1 = np.nan_to_num(s["adm1"] - s["dis1"], nan=0.0)
    age = s["age"] - np.nan_to_num(s["dis1"], nan=0.0) / 365.25
    f = np.stack([(age - 60) / 20, s["female"], s["old89"],
                  np.log1p(np.clip(los1, 0, 400)) / 2, np.zeros_like(age),
                  np.zeros_like(age), np.ones_like(age), ((age - 60) / 20) ** 2], 1).astype(np.float32)
    return f


def fold_of(ids: list[str], k: int) -> np.ndarray:
    return np.asarray([int(hashlib.sha256(x.encode()).hexdigest()[:8], 16) % k for x in ids])


def panel_exclusions(history: list, diseases: list[str]) -> tuple[np.ndarray, list[int], list[str]]:
    """excluded[n, P] for each PANEL endpoint present in the vocabulary (scorer semantics)."""
    ps = _scorer()
    PANEL, has_family_history = ps.PANEL, ps.has_family_history
    codes = [c for c in PANEL if c in diseases]
    cols = [diseases.index(c) for c in codes]
    ex = np.zeros((len(history), len(codes)), bool)
    for p, c in enumerate(codes):
        fam = PANEL[c][1]
        ex[:, p] = np.fromiter((has_family_history(set(h), fam) for h in history), bool, count=len(history))
    return ex, cols, codes


class Split:
    """Everything about one partition, loaded from the prep cache."""

    def __init__(self, cache: Path, diseases: list[str], with_labels: bool = True, scope: str = "full"):
        cache = Path(cache)
        self.ids = json.loads((cache / "ids.json").read_text())
        self.n = len(self.ids)
        self.s = dict(np.load(cache / "samples.npz"))
        self.tok = dict(np.load(cache / f"tok_{scope}.npz"))
        self.demo = demo_features(self.s) if scope == "full" else demo_features_first(self.s)
        self.era10 = self.s["era10"]
        if with_labels:
            self.history = json.loads((cache / "history.json").read_text())
            self.excl, self.panel_cols, self.panel_codes = panel_exclusions(self.history, diseases)
            lab = np.load(cache / "labels.npz")
            self.lab = {k: lab[k] for k in lab.files}


def horizon_labels(L: dict, horizons) -> tuple:
    """Disease / death labels and validity masks at arbitrary horizons (days) from the training
    label table, following data/label_rules.py exactly (reproduces the supplied 13 horizons)."""
    ev, obs, dd = L["event_days"], L["obs_dx"][:, None], L["death_days"][:, None]
    ok = L["risk_set"] & ~L["ambiguous_prior"]
    ev_ok = ok & ~np.isnan(ev) & (ev >= 0) & (ev <= obs) & (np.isnan(dd) | (ev <= dd))
    term = ~np.isnan(dd) & (dd >= 0) & (dd <= obs)
    y = np.zeros(ev.shape + (len(horizons),), np.uint8)
    m = np.zeros_like(y)
    for k, h in enumerate(horizons):
        pos = ev_ok & (ev <= h)
        y[..., k] = pos
        m[..., k] = ok & (pos | (obs >= h) | (term & (dd <= h)))
    hh = np.asarray(horizons, np.float32)[None]
    dy = ~np.isnan(dd) & (dd >= 0) & (dd <= hh)
    dm = dy | (L["obs_death"][:, None] >= hh)
    return y, m, dy.astype(np.uint8), dm.astype(np.uint8)


def fast_panel(y365: np.ndarray, valid365: np.ndarray, p365: np.ndarray, complete: np.ndarray,
               excl: np.ndarray, cols: list[int], codes: list[str], min_pos: int = 20) -> dict:
    """panel_score restricted to what model selection needs; same eligibility and tie rules."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    recall_at = _scorer().recall_at
    out = {}
    for p, (j, code) in enumerate(zip(cols, codes)):
        el = valid365[:, j].astype(bool) & complete & ~excl[:, p]
        y = y365[el, j].astype(np.int64)
        pr = p365[el, j].astype(np.float64)
        e = {"n": int(el.sum()), "pos": int(y.sum())}
        if 0 < y.sum() < len(y):
            e["r5"] = recall_at(y, pr, 0.05)[0]
            e["r1"] = recall_at(y, pr, 0.01)[0]
            e["auc"] = float(roc_auc_score(y, pr))
            e["ap"] = float(average_precision_score(y, pr))
        out[code] = e
    return out


def all_disease(y365: np.ndarray, valid365: np.ndarray, p365: np.ndarray, complete: np.ndarray,
                min_pos: int = 30) -> dict:
    """Macro recall@5 % / AUROC over EVERY scored disease with >= min_pos eligible cases (same
    eligibility as the panel minus the panel-specific family-history exclusions). Selection aid
    only: ~10x more cases than the 17 panel endpoints, so far less noisy for general changes."""
    from scipy.stats import rankdata
    recall_at = _scorer().recall_at
    r5, auc = [], []
    for j in range(y365.shape[1]):
        el = valid365[:, j].astype(bool) & complete
        y = y365[el, j].astype(np.int64)
        n1 = int(y.sum())
        if n1 < min_pos or n1 == len(y):
            continue
        pr = p365[el, j].astype(np.float64)
        r5.append(recall_at(y, pr, 0.05)[0])
        auc.append((rankdata(pr)[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))
    return {"r5": float(np.mean(r5)), "auc": float(np.mean(auc)), "k": len(r5)}


TEST17 = ["I50", "I48", "I21", "I26", "I82", "E11", "N18", "N17", "A41", "J18", "J96", "K72", "J44", "C78",
          "I63", "F03", "C79"]


def summarize(panel: dict, min_pos: int = 20, codes: list[str] | None = None) -> dict:
    use = [c for c, e in panel.items() if e["pos"] >= min_pos and "r5" in e and (codes is None or c in codes)]
    m = lambda k: float(np.mean([panel[c][k] for c in use])) if use else float("nan")
    return {"r5": m("r5"), "r1": m("r1"), "auc": m("auc"), "ap": m("ap"), "k": len(use)}
