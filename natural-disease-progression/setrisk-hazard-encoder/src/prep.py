"""Preprocessing: cutoff-bounded events -> per-(patient, code) summary tokens + raw event store.

Everything fitted here (vocabulary, value quantiles) is fitted on the training partition only and
saved as a plain JSON/NPZ artifact that inference reloads. sample_id is used for keyed alignment
only (rows are sorted by it so every array shares one order).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np

HORIZONS = tuple(range(30, 361, 30)) + (365,)
TYPES = {"diagnosis": 1, "lab": 2, "prescription": 3, "administration": 4}
N_UNK = 5          # ids 0 pad, 1..4 unknown per type
NQ = 201           # quantile grid per numeric key
MIN_PATIENTS = 5
MIN_NUMERIC = 50

KEY_SQL = """
CASE event_type
  WHEN 'diagnosis' THEN 'D:' || code
  WHEN 'lab' THEN 'L:' || code || '|' || coalesce(unit,'')
  ELSE 'N:' || replace(code,'NDC:','') END"""
# parent (coarser) key used for a hierarchical embedding
PARENT_SQL = """
CASE event_type
  WHEN 'diagnosis' THEN CASE
      WHEN code LIKE 'ICD9:E%' THEN 'DP:9:' || substr(code,6,4)
      WHEN code LIKE 'ICD9:%' THEN 'DP:9:' || substr(code,6,3)
      ELSE 'DP:' || substr(code,1,2) END
  WHEN 'lab' THEN 'LP:' || code
  ELSE 'NP:' || substr(replace(code,'NDC:',''),1,9) END"""


def connect():
    db = duckdb.connect()
    db.execute("PRAGMA threads=10")
    return db


def load_events(db, input_dir: Path, text_keys=None):
    """Create tables smp(si, ...), ev(si, ty, key, pkey, v, sbc, role)."""
    ev = str(input_dir / "events.parquet")
    sm = str(input_dir / "samples.parquet")
    db.execute(f"""CREATE TABLE smp AS SELECT (row_number() OVER (ORDER BY sample_id))-1 AS si,
        sample_id, gender, approx_age, older_than_89 FROM read_parquet('{sm}')""")
    db.execute(f"""CREATE TABLE raw AS SELECT s.si, e.event_type, e.code, e.unit, e.value,
        try_cast(e.value AS DOUBLE) AS v, greatest(e.seconds_before_cutoff,0) AS sbc,
        e.stay_key, e.mapping_status
        FROM read_parquet('{ev}') e JOIN smp s USING(sample_id)""")
    # stay roles: 2 = index stay (closest to the cutoff), 1 = the earlier stay, 3 = any other
    # (ties in the discharge offset are broken by admission offset and event count before the opaque key;
    #  no such tie exists in the training or validation partition)
    db.execute("""CREATE TABLE stays AS SELECT si, stay_key, min(sbc) AS dis, max(sbc) AS adm,
        row_number() OVER (PARTITION BY si ORDER BY min(sbc), max(sbc), count(*) DESC, stay_key) AS rk
        FROM raw WHERE stay_key IS NOT NULL GROUP BY si, stay_key""")
    db.execute("""CREATE TABLE ev0 AS SELECT r.si, r.event_type, r.code, r.unit, r.value, r.v, r.sbc,
        CASE WHEN st.rk IS NULL THEN 0 WHEN st.rk=1 THEN 2 WHEN st.rk=2 THEN 1 ELSE 3 END AS role,
        r.mapping_status
        FROM raw r LEFT JOIN stays st ON r.si=st.si AND r.stay_key=st.stay_key""")
    db.execute("DROP TABLE raw")
    if text_keys is None:  # fit: frequent non-numeric lab results become their own tokens
        db.execute(f"""CREATE TABLE textkeys AS SELECT code, coalesce(unit,'') AS unit, value
            FROM ev0 WHERE event_type='lab' AND v IS NULL AND value IS NOT NULL
            GROUP BY 1,2,3 HAVING count(DISTINCT si) >= {MIN_PATIENTS * 4}""")
    else:
        db.execute("CREATE TABLE textkeys(code VARCHAR, unit VARCHAR, value VARCHAR)")
        if text_keys:
            db.executemany("INSERT INTO textkeys VALUES (?,?,?)", text_keys)
    db.execute(f"""CREATE TABLE ev AS SELECT e.si,
        CASE e.event_type WHEN 'diagnosis' THEN 1 WHEN 'lab' THEN 2 WHEN 'prescription' THEN 3 ELSE 4 END AS ty,
        CASE WHEN t.value IS NOT NULL THEN 'L:' || e.code || '|' || coalesce(e.unit,'') || '|=' || e.value
             ELSE {KEY_SQL.replace('event_type','e.event_type').replace('code','e.code').replace('unit','e.unit')} END AS key,
        CASE WHEN t.value IS NOT NULL THEN 'L:' || e.code || '|' || coalesce(e.unit,'')
             ELSE {PARENT_SQL.replace('event_type','e.event_type').replace('code','e.code')} END AS pkey,
        e.v, e.sbc, e.role
        FROM ev0 e LEFT JOIN textkeys t ON e.event_type='lab' AND e.v IS NULL
             AND e.code=t.code AND coalesce(e.unit,'')=t.unit AND e.value=t.value""")


def fit_artifacts(db) -> dict:
    rows = db.execute(f"""SELECT key, min(ty) ty, count(DISTINCT si) s FROM ev GROUP BY key
        HAVING s >= {MIN_PATIENTS} ORDER BY s DESC, key""").fetchall()
    vocab = {k: i + N_UNK for i, (k, _, _) in enumerate(rows)}
    prow = db.execute(f"""SELECT pkey, count(DISTINCT si) s FROM ev GROUP BY pkey
        HAVING s >= {MIN_PATIENTS} ORDER BY s DESC, pkey""").fetchall()
    pvocab = {k: i + 1 for i, (k, _) in enumerate(prow)}
    probs = np.linspace(0, 1, NQ).tolist()
    qrows = db.execute(f"""SELECT key, quantile_cont(v, {probs}) q, avg(v), stddev_pop(v) FROM ev
        WHERE v IS NOT NULL AND isfinite(v) GROUP BY key HAVING count(*) >= {MIN_NUMERIC}
        ORDER BY key""").fetchall()
    quant = {k: [float(x) for x in q] for k, q, _, _ in qrows if k in vocab}
    text = db.execute("SELECT code, unit, value FROM textkeys ORDER BY 1,2,3").fetchall()
    return {"schema": "ndp-token-adapter/v1", "vocab": vocab, "pvocab": pvocab,
            "quantiles": quant, "text_keys": [list(t) for t in text]}


def _register_vocab(db, art):
    import pyarrow as pa
    db.register("vocab_t", pa.table({"key": list(art["vocab"].keys()),
                                     "kid": np.asarray(list(art["vocab"].values()), np.int32)}))
    db.register("pvocab_t", pa.table({"pkey": list(art["pvocab"].keys()),
                                      "pid": np.asarray(list(art["pvocab"].values()), np.int32)}))


def _znorm(values: np.ndarray, kid: np.ndarray, art: dict) -> np.ndarray:
    """Map raw values to train-quantile normal scores per key. NaN stays NaN."""
    try:
        from scipy.special import ndtri
    except Exception:  # scipy is optional at inference time
        import torch
        ndtri = lambda u: torch.special.ndtri(torch.from_numpy(np.asarray(u, np.float64))).numpy()
    out = np.full(values.shape, np.nan, np.float32)
    if len(kid) == 0:          # input without a single event row
        return out
    probs = np.linspace(0, 1, NQ)
    order = np.argsort(kid, kind="stable")
    ks = kid[order]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    inv = {i: k for k, i in art["vocab"].items()}
    for a, b in zip(bounds[:-1], bounds[1:]):
        key = inv.get(int(ks[a]))
        q = art["quantiles"].get(key) if key is not None else None
        if q is None:
            continue
        q = np.asarray(q)
        uq, first = np.unique(q, return_index=True)
        last = len(q) - 1 - np.unique(q[::-1], return_index=True)[1]
        pu = (probs[first] + probs[last]) / 2
        rows = order[a:b]
        x = values[rows] if values.ndim == 1 else values[rows, :]
        if len(uq) == 1:
            u = np.where(np.isnan(x), np.nan, 0.5)
        else:
            u = np.interp(x, uq, pu)
            u = np.where(np.isnan(x), np.nan, u)
        out[rows] = ndtri(np.clip(u, 0.002, 0.998)).astype(np.float32)
    return out


def summary_tokens(db, art, scope: str = "full") -> dict:
    """One row per (patient, type, key). scope='full' uses the whole history; scope='first' truncates
    the history at the last recorded event of the stay before the index stay (role 1; the pseudo-index
    view of the auxiliary task)."""
    if scope == "full":
        src, shift = "ev e", "0"
        role_idx, role_first = "e.role=2", "e.role=1"
    else:
        # history up to the earlier stay's last recorded event (stays.dis); time is re-based to it
        src = "ev e JOIN (SELECT si, dis FROM stays WHERE rk=2) f ON e.si=f.si AND e.sbc>=f.dis"
        shift = "f.dis"
        role_idx, role_first = "e.role=1", "false"
    # Order-invariant by construction: "last" / "first" value = mean of the values recorded at the latest /
    # earliest second (several results of one code can share a timestamp; picking one of them with
    # arg_min / arg_max would depend on the row order of the input file); means are taken over the sorted
    # values (a parallel avg() depends on the summation order in the last bit, which the quantile map can
    # amplify); the token order is a total order (kid and pid break ties), so the max_len cut never
    # depends on row order either.
    q = f"""WITH j AS (
          SELECT e.si, e.ty, coalesce(v.kid, e.ty) AS kid, coalesce(p.pid, 0) AS pid, e.v, e.sbc-{shift} AS t,
                 ({role_idx}) AS r_idx, ({role_first}) AS r_first
          FROM {src} LEFT JOIN vocab_t v ON e.key=v.key LEFT JOIN pvocab_t p ON e.pkey=p.pkey),
        w AS (
          SELECT *, min(t) FILTER (WHERE v IS NOT NULL) OVER g AS t_lv,
                    max(t) FILTER (WHERE v IS NOT NULL) OVER g AS t_fv
          FROM j WINDOW g AS (PARTITION BY si, ty, kid, pid))
        SELECT si, ty, kid, pid,
        count(*) n, sum(r_idx::int) n_idx, sum(r_first::int) n_first,
        min(t)/86400.0 t_last, max(t)/86400.0 t_first,
        list_avg(list_sort(list(v) FILTER (WHERE v IS NOT NULL AND t = t_lv))) v_last,
        list_avg(list_sort(list(v) FILTER (WHERE v IS NOT NULL AND t = t_fv))) v_first,
        min(v) v_min, max(v) v_max, list_avg(list_sort(list(v) FILTER (WHERE v IS NOT NULL))) v_mean,
        list_avg(list_sort(list(v) FILTER (WHERE v IS NOT NULL AND r_idx))) v_mean_idx,
        list_avg(list_sort(list(v) FILTER (WHERE v IS NOT NULL AND NOT r_idx))) v_mean_pre,
        count(v) n_num
        FROM w GROUP BY si, ty, kid, pid
        ORDER BY si, ty, n DESC, kid, pid"""
    r = db.execute(q).fetchnumpy()
    kid = np.asarray(r["kid"], np.int32)
    raw = np.stack([np.asarray(np.ma.filled(r[c].astype(np.float64) if not np.ma.isMaskedArray(r[c])
                    else r[c].astype(np.float64).filled(np.nan), np.nan), np.float64)
                    for c in ("v_last", "v_first", "v_min", "v_max", "v_mean", "v_mean_idx", "v_mean_pre")], 1)
    z = _znorm(raw, kid, art)
    cnt = np.stack([np.asarray(r[c], np.float32) for c in ("n", "n_idx", "n_first", "n_num")], 1)
    tt = np.stack([np.asarray(r[c], np.float32) for c in ("t_last", "t_first")], 1)
    return {"si": np.asarray(r["si"], np.int32), "ty": np.asarray(r["ty"], np.int8), "kid": kid,
            "pid": np.asarray(r["pid"], np.int32), "cnt": cnt, "tt": tt, "z": z}


def sample_table(db) -> dict:
    # a missing age reads as 60 (the centre of the age feature), a missing flag as false, a missing or unknown
    # gender as "not F" (below): defined values instead of whatever lies under a NULL mask
    r = db.execute("""SELECT s.si, s.sample_id, s.gender, coalesce(s.approx_age, 60) AS approx_age,
        coalesce(s.older_than_89, false) AS older_than_89,
        a.dis AS dis2, a.adm AS adm2, b.dis AS dis1, b.adm AS adm1,
        coalesce(d.era10, false) era10, coalesce(d.ndx, 0) ndx_idx
        FROM smp s
        LEFT JOIN (SELECT * FROM stays WHERE rk=1) a USING(si)
        LEFT JOIN (SELECT * FROM stays WHERE rk=2) b USING(si)
        LEFT JOIN (SELECT si, bool_or(mapping_status='direct') era10, count(*) ndx FROM ev0
                   WHERE event_type='diagnosis' AND role=2 GROUP BY si) d USING(si)
        ORDER BY s.si""").fetchnumpy()
    f = lambda c: np.asarray(np.ma.filled(r[c].astype(np.float64), np.nan), np.float32) / 86400.0
    return {"ids": [str(x) for x in r["sample_id"]],
            "age": np.asarray(r["approx_age"], np.float32),
            "female": (np.asarray(r["gender"]) == "F").astype(np.float32),
            "old89": np.asarray(r["older_than_89"], np.float32),
            "dis2": f("dis2"), "adm2": f("adm2"), "dis1": f("dis1"), "adm1": f("adm1"),
            "era10": np.asarray(r["era10"], bool)}


def history_codes(db) -> list[set]:
    """Diagnosis history tokens exactly as the panel scorer builds them."""
    n = db.execute("SELECT count(*) FROM smp").fetchone()[0]
    hist = [set() for _ in range(n)]
    for si, code in db.execute("SELECT DISTINCT si, code FROM ev0 WHERE event_type='diagnosis' "
                               "AND code IS NOT NULL").fetchall():   # a row without a code names no family
        hist[si].add(code if code.startswith("ICD9:") else code[:3])
    return hist


def first_stay_dx(db) -> dict:
    """Diagnosis codes per stay role (for the pseudo-index auxiliary targets)."""
    r = db.execute("""SELECT DISTINCT si, role, code, mapping_status FROM ev0
        WHERE event_type='diagnosis' ORDER BY si, role, code, mapping_status""").fetchnumpy()   # total order: replayable bytes
    return {"si": np.asarray(r["si"], np.int32), "role": np.asarray(r["role"], np.int8),
            "code": np.asarray(r["code"], object), "status": np.asarray(r["mapping_status"], object)}


def load_labels(db, label_path: Path, ids: list[str], diseases: list[str]) -> dict:
    import pyarrow as pa
    db.register("s_ord", pa.table({"sample_id": ids, "i": np.arange(len(ids), dtype=np.int32)}))
    db.register("d_ord", pa.table({"disease_code": diseases, "j": np.arange(len(diseases), dtype=np.int16)}))
    fields = ",".join(f"l.disease_label_{h}, l.disease_valid_{h}, l.death_label_{h}, l.death_valid_{h}"
                      for h in HORIZONS)
    r = db.execute(f"""SELECT {fields}, l.risk_set, l.ambiguous_prior, l.event_days, l.death_days,
        date_diff('day', l.cutoff, l.diagnosis_observation_end) obs_dx,
        date_diff('day', l.cutoff, l.death_observation_end) obs_death
        FROM s_ord s CROSS JOIN d_ord d JOIN read_parquet('{label_path}') l USING(sample_id, disease_code)
        ORDER BY s.i, d.j""").fetchnumpy()
    n, m = len(ids), len(diseases)
    assert len(r["risk_set"]) == n * m, "label grid mismatch"
    g = lambda c, t: np.asarray(np.ma.filled(r[c], 0)).astype(t).reshape(n, m)
    y = np.stack([g(f"disease_label_{h}", np.uint8) for h in HORIZONS], 2)
    mask = np.stack([g(f"disease_valid_{h}", np.uint8) for h in HORIZONS], 2)
    dy = np.stack([g(f"death_label_{h}", np.uint8)[:, 0] for h in HORIZONS], 1)
    dm = np.stack([g(f"death_valid_{h}", np.uint8)[:, 0] for h in HORIZONS], 1)
    fl = lambda c: np.asarray(np.ma.filled(r[c].astype(np.float64), np.nan), np.float32).reshape(n, m)
    obs_dx, obs_death = fl("obs_dx")[:, 0], fl("obs_death")[:, 0]
    return {"y": y, "mask": mask, "death_y": dy, "death_mask": dm,
            "risk_set": g("risk_set", bool), "ambiguous_prior": g("ambiguous_prior", bool),
            "event_days": fl("event_days"), "death_days": fl("death_days")[:, 0],
            "obs_dx": obs_dx, "obs_death": obs_death,
            "complete_year": (obs_dx >= 365) & (obs_death >= 365)}


def raw_events(db, art) -> dict:
    r = db.execute("""SELECT e.si, e.ty, coalesce(v.kid, e.ty) AS kid, coalesce(p.pid,0) AS pid,
        e.v, e.sbc/86400.0 AS t, e.role
        FROM ev e LEFT JOIN vocab_t v ON e.key=v.key LEFT JOIN pvocab_t p ON e.pkey=p.pkey
        ORDER BY e.si, e.sbc DESC, e.ty, kid""").fetchnumpy()
    kid = np.asarray(r["kid"], np.int32)
    v = np.asarray(np.ma.filled(r["v"].astype(np.float64), np.nan), np.float64)
    return {"si": np.asarray(r["si"], np.int32), "ty": np.asarray(r["ty"], np.int8), "kid": kid,
            "pid": np.asarray(r["pid"], np.int32), "z": _znorm(v, kid, art),
            "t": np.asarray(r["t"], np.float32), "role": np.asarray(r["role"], np.int8)}


def build(input_dir: Path, out: Path, art_path: Path, fit: bool, labels: Path | None = None,
          manifest: Path | None = None, with_first: bool = False, with_raw: bool = False) -> None:
    t0 = time.time()
    db = connect()
    art = None if fit else json.loads(art_path.read_text())
    load_events(db, input_dir, None if fit else [tuple(t) for t in art["text_keys"]])
    if fit:
        art = fit_artifacts(db)
        art_path.parent.mkdir(parents=True, exist_ok=True)
        art_path.write_text(json.dumps(art))
    _register_vocab(db, art)
    out.mkdir(parents=True, exist_ok=True)
    smp = sample_table(db)
    ids = smp.pop("ids")
    (out / "ids.json").write_text(json.dumps(ids))
    np.savez(out / "samples.npz", **smp)
    np.savez(out / "tok_full.npz", **summary_tokens(db, art, "full"))
    print("tokens full", round(time.time() - t0, 1), flush=True)
    if with_first:
        np.savez(out / "tok_first.npz", **summary_tokens(db, art, "first"))
        dx = first_stay_dx(db)
        np.savez(out / "dx_roles.npz", si=dx["si"], role=dx["role"],
                 code=dx["code"].astype(str), status=dx["status"].astype(str))
    if with_raw:
        np.savez(out / "raw.npz", **raw_events(db, art))
    hist = history_codes(db)
    (out / "history.json").write_text(json.dumps([sorted(h) for h in hist]))
    if labels is not None:
        diseases = json.loads(manifest.read_text())["scored_diseases"]
        np.savez(out / "labels.npz", **load_labels(db, labels, ids, diseases))
    db.close()
    print("done", out, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--labels", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("/workspace/data/manifest.json"))
    p.add_argument("--with-first", action="store_true")
    p.add_argument("--with-raw", action="store_true")
    a = p.parse_args()
    build(a.input, a.out, a.artifacts, a.fit, a.labels, a.manifest, a.with_first, a.with_raw)
