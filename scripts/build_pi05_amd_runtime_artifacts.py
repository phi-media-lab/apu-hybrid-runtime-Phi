#!/usr/bin/env python3
"""Compatibility shim for packaged Pi0.5 AMD runtime artifact builds."""

from __future__ import annotations

import pathlib
import sys

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pi05_amd_runtime.build import main


if __name__ == "__main__":
    raise SystemExit(main())
