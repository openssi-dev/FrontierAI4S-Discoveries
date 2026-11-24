#!/usr/bin/env python3
"""Assemble a self-contained submission package from a full-training run directory.

    python src/package.py RUN_DIR OUT_DIR [--readme README.md]
"""
import argparse
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
INFER = """#!/usr/bin/env bash
# infer.sh INPUT_DIR OUTPUT_DIR  -> OUTPUT_DIR/predictions.parquet
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
unset MKL_THREADING_LAYER || true
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
if ! python3 "$HERE/src/infer.py" --input "$1" --output "$2" --package "$HERE"; then
    # the process died (e.g. inside the GPU libraries): the same network once more with the GPU hidden;
    # a failure that has nothing to do with the device fails again and the script exits non-zero
    echo "infer.sh: first attempt failed; repeating with the GPU hidden" >&2
    CUDA_VISIBLE_DEVICES= python3 "$HERE/src/infer.py" --input "$1" --output "$2" --package "$HERE" --device cpu
fi
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--readme", type=Path, default=ROOT / "README_submission.md")
    ap.add_argument("--evidence", type=Path, default=None)
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "src").mkdir(parents=True)
    for f in ("prep.py", "data.py", "model.py", "train.py", "infer.py", "package.py", "pseudo.py", "ambig_map.py"):
        shutil.copy(SRC / f, a.out / "src" / f)
    shutil.copy(a.run / "model.pt", a.out / "model.pt")
    shutil.copy(a.run / "config.json", a.out / "config.json")
    if (a.run / "teacher_config.json").exists():      # stage-1 configuration of a distilled release
        shutil.copy(a.run / "teacher_config.json", a.out / "teacher_config.json")
    shutil.copy(ROOT / "cache" / "artifacts.json", a.out / "artifacts.json")
    amb = ROOT / "cache" / "icd9_ambig_map.json"      # training-time only (pseudo targets, phenotype task)
    if amb.exists():
        shutil.copy(amb, a.out / "icd9_ambig_map.json")
    shutil.copy(a.readme, a.out / "README.md")
    if a.evidence is not None:
        shutil.copy(a.evidence, a.out / "EVIDENCE.md")
    (a.out / "infer.sh").write_text(INFER)
    (a.out / "infer.sh").chmod(0o755)
    print("packaged", a.run, "->", a.out)


if __name__ == "__main__":
    main()
