#!/usr/bin/env python3
"""Compatibility shim for the packaged SO101 Pi0.5 processor smoke helper."""

from __future__ import annotations

import pathlib
import sys


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pi05_amd_runtime.so101_pi05_candidate_processor_smoke import *  # noqa: F403
from pi05_amd_runtime.so101_pi05_candidate_processor_smoke import main


if __name__ == "__main__":
    main()
