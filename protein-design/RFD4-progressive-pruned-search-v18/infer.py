#!/usr/bin/env python3
"""Unified inference-time search entry point for RFD4-Proteina (v18_unified_search)."""

from __future__ import annotations

import time

_T_BOOT = time.perf_counter()

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="RFD4-Proteina unified inference-time search")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    request = json.loads(args.request.read_text())
    if request.get("version") != 1 or request.get("kind") not in ("conditioned_design", "unconditional_monomer"):
        sys.exit(64)

    from engine import run_unified_search

    source = args.request.parent / request["input"]["file"]
    run_unified_search(request, source, args.output, t_boot=_T_BOOT)


if __name__ == "__main__":
    main()
