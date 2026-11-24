#!/usr/bin/env python3
"""Entry point: python predict.py INPUT_ROOT OUTPUT_ROOT  (model read from ./model next to this file)."""
import os
# numpy would ask for transparent huge pages (MADV_HUGEPAGE) for every large array; on a host with fragmented
# memory each such page fault stalls in direct compaction (seconds per GiB become minutes).  Must be set before
# numpy is imported; changes no result.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vcz.pipeline import run  # noqa: E402

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], str(HERE / "model"))
