#!/usr/bin/env python3
"""Inference: INPUT_DIR (samples.parquet, events.parquet) -> OUTPUT_DIR/predictions.parquet.

The only predictor is the packaged SetRisk network (model.py); preprocessing uses the packaged
train-fit vocabulary/quantile artifact. sample_id is used for keyed alignment only: predictions are
invariant to the row order of both input files and to any relabelling of sample_id / stay_key /
event_group_key (tested; see README "Invariance and robustness").

The forward pass runs on the GPU when one is visible and is repeated on the CPU if the GPU fails; both
paths evaluate the same network on the same tokens (README "Invariance and robustness").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep  # noqa: E402
from data import Split, TokenStore, alias_table, num_slots  # noqa: E402
from model import SetRisk  # noqa: E402


def load_model(pkg: Path, device):
    ck = torch.load(pkg / "model.pt", map_location="cpu")
    art = json.loads((pkg / "artifacts.json").read_text())
    model = SetRisk(ck["n_vocab"], ck["n_pvocab"], len(ck["diseases"]), num_slots(art), ck["cfg"],
                    alias=alias_table(art))
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict(model, store: TokenStore, demo: torch.Tensor, n: int, device, bs: int = 512):
    """Full [n, D, 13] disease and [n, 13] death risks, batched by token count."""
    # float32 on every device (no mixed precision): a patient's risks then do not depend on which other
    # patients share the batch beyond float32 rounding (~1e-6), and CPU / GPU runs agree to that level.
    order = torch.argsort(store.length, stable=True).cpu().numpy()
    dis = np.zeros((n, model.n_dis, 13), np.float32)
    dth = np.zeros((n, 13), np.float32)
    # The same batches as range(0, n, bs), longest first (risks bit-identical): the first batch then sizes the
    # allocator's blocks and the later ones reuse them. Shortest first, every batch needed new, larger blocks
    # and the reserved GPU memory grew with the number of patients (23 GB at 11,745; 7 GB in this order).
    for a in reversed(range(0, n, bs)):
        ii = torch.from_numpy(order[a:a + bs]).to(device)
        b = store.batch(ii)
        b["demo"] = demo[ii]
        r, _ = model(b)
        r = r.float().cpu().numpy()
        dis[order[a:a + bs]] = r[:, :-1]
        dth[order[a:a + bs]] = r[:, -1]
    return dis, dth


def run(pkg: Path, sp: Split, device):
    """Load the packaged network on `device` and run the one forward pass."""
    model, ck = load_model(pkg, device)
    store = TokenStore(sp.tok, sp.n, device, int(ck["cfg"]["max_len"]))
    demo = torch.from_numpy(sp.demo).to(device)
    return predict(model, store, demo, sp.n, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--package", type=Path, default=HERE.parent)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    diseases = torch.load(a.package / "model.pt", map_location="cpu")["diseases"]
    with tempfile.TemporaryDirectory() as tmp:
        prep.build(a.input, Path(tmp), a.package / "artifacts.json", fit=False)
        sp = Split(Path(tmp), diseases, with_labels=False)
    failed = None
    try:
        dis, dth = run(a.package, sp, device)
    except Exception as e:
        if device.type == "cpu":
            raise
        failed = f"{type(e).__name__}: {str(e)[:200]}"
    if failed is not None:
        # A GPU that is visible but cannot serve the forward pass (out of memory on a shared card, driver or
        # context failure) must not cost the whole output: the same network and the same tokens are run on
        # the CPU instead (risks agree with the GPU's to float32 rounding, ~2e-6). Errors on the CPU are real.
        print(f"infer.py: forward pass on {device} failed ({failed}); repeating on cpu", file=sys.stderr, flush=True)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        dis, dth = run(a.package, sp, torch.device("cpu"))
    # contract: finite, in [0,1], nondecreasing over the 13 horizons (the head is monotone by
    # construction; the cumulative maximum only removes float rounding)
    dis = np.maximum.accumulate(np.clip(np.nan_to_num(dis, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), axis=2)
    dth = np.maximum.accumulate(np.clip(np.nan_to_num(dth, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), axis=1)
    import pyarrow as pa
    import pyarrow.parquet as pq
    want = pq.read_table(a.input / "samples.parquet", columns=["sample_id"]).column("sample_id").to_pylist()
    pos = {s: i for i, s in enumerate(sp.ids)}
    rows = np.asarray([pos[s] for s in want])
    D, H = dis.shape[1], dis.shape[2]
    flat = pa.FixedSizeListArray.from_arrays(pa.array(dis[rows].reshape(-1), pa.float32()), D * H)
    dflat = pa.FixedSizeListArray.from_arrays(pa.array(dth[rows].reshape(-1), pa.float32()), H)
    table = pa.table({"sample_id": pa.array(want, pa.string()), "disease_risk": flat, "death_risk": dflat})
    a.output.mkdir(parents=True, exist_ok=True)
    part = a.output / "predictions.parquet.part"      # written under another name and renamed: a run that is
    pq.write_table(table, part, compression="zstd")   # killed while writing leaves no truncated predictions file
    os.replace(part, a.output / "predictions.parquet")
    print(f"wrote {len(want)} rows -> {a.output / 'predictions.parquet'}", flush=True)


if __name__ == "__main__":
    main()
