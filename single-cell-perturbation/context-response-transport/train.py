#!/usr/bin/env python3
"""Build the model directory from the training contexts.

    python train.py --data /workspace/data --contexts k562 jurkat hct116 hek293t [--out model]
                    [--table-cache DIR] [--config config.json]

Only files under DATA/train/<context>/ and DATA/priors are read; a held-out context is simply not listed.
"""
import os
# numpy would ask for transparent huge pages (MADV_HUGEPAGE) for every large array; on a host with fragmented
# memory each such page fault stalls in direct compaction (seconds per GiB become minutes).  Must be set before
# numpy is imported; changes no result.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vcz.tables import build_context_table, build_lowrank  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


PER_TARGET = ("targets", "target_ensembl", "n_cells", "knockdown_frac", "n_sig_genes_z", "effect_l2_delta")


def drop_targets(table_dir: Path, names) -> int:
    """Remove the rows of the given target symbols from a table directory (delta.npy and the per-target
    arrays of meta.npz); the caller rebuilds lowrank.npz.  Returns the number of rows removed."""
    import numpy as np
    m = dict(np.load(table_dir / "meta.npz", allow_pickle=False))
    keep = ~np.isin(m["targets"].astype(str), np.array(list(names), dtype=str))
    if keep.all():
        return 0
    delta = np.load(table_dir / "delta.npy")
    np.save(table_dir / "delta.npy", delta[keep])
    for k in PER_TARGET:
        m[k] = m[k][keep]
    np.savez(table_dir / "meta.npz", **m)
    return int((~keep).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--contexts", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "model")
    ap.add_argument("--table-cache", type=Path, help="reuse/build per-context tables here (they do not depend on the fold)")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--withhold-file", type=Path,
                    help="evaluation only: target symbols (one per line) removed from every training table, so "
                         "that the model has never seen them perturbed (hold-out of targets, question Q3)")
    a = ap.parse_args()
    t0 = time.time()
    cfg = json.loads(a.config.read_text()) if a.config.exists() else {}
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "tables").mkdir(parents=True)
    hashes = {}
    withheld = []
    if a.withhold_file is not None:
        withheld = sorted({x.strip() for x in a.withhold_file.read_text().split("\n") if x.strip()})
        print(f"[train] {len(withheld)} targets withheld from every table ({a.withhold_file})", flush=True)
    for c in a.contexts:
        dst = a.out / "tables" / c
        if a.table_cache is not None:
            src = a.table_cache / c
            if not (src / "meta.npz").exists():
                build_context_table(a.data, c, src, screen_match=bool(cfg.get("screen_match", True)))
            if not (src / "lowrank.npz").exists():
                build_lowrank(src)
            shutil.copytree(src, dst)
        else:
            build_context_table(a.data, c, dst, screen_match=bool(cfg.get("screen_match", True)))
            build_lowrank(dst)        # gene programs of this context's own table (does not depend on the fold)
        if withheld:
            n_drop = drop_targets(dst, withheld)
            build_lowrank(dst)        # programs of the table without the withheld targets
            print(f"[train] table {c}: {n_drop} withheld targets removed", flush=True)
        hashes[c] = {f.name: sha256(f) for f in sorted(dst.iterdir())}
        print(f"[train] table {c} ready ({time.time() - t0:.0f}s)", flush=True)
    # gene annotation used to find functional neighbours of never-perturbed targets
    go = a.data / "priors" / "go_annotations.tsv.gz"
    (a.out / "priors").mkdir()
    priors = {}
    if go.exists():                       # without it the neighbour search falls back to co-regulation alone
        shutil.copy(go, a.out / "priors" / go.name)
        priors[go.name] = sha256(a.out / "priors" / go.name)
    # gene dependency prior: mean Chronos score over the training contexts that DepMap covers (used only to
    # estimate how strong a never-perturbed target is likely to be); a held-out context's column is not read
    dep = a.data / "priors" / "depmap_train_lines.csv"
    if dep.exists():
        import pandas as pd
        d = pd.read_csv(dep).set_index("symbol")
        lines = [c for c in a.contexts if c in d.columns]
        if lines:
            m = d[lines].mean(1).dropna()
            out = a.out / "priors" / "dependency.tsv"
            with open(out, "w") as f:
                f.write("symbol\tdependency\n")
                for g, v in m.items():
                    f.write(f"{g}\t{v:.5f}\n")
            priors[out.name] = sha256(out)
            print(f"[train] dependency prior from {lines}: {len(m)} genes", flush=True)
    meta = {"contexts": list(a.contexts), "config": cfg, "seed": a.seed, "table_sha256": hashes,
            "priors_sha256": priors}
    if withheld:
        meta["withheld_targets"] = withheld
    (a.out / "model.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"[train] model written to {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
