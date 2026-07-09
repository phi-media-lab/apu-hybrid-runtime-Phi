#!/usr/bin/env python3
"""Compatibility shim for the packaged SO101 SigLIP warm runtime."""

from __future__ import annotations

import pathlib
import sys

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pi05_amd_runtime.vision_runtime import DD_MODES, FP32_MODES, WarmSO101SiglipRuntime, sum_timing

__all__ = [
    "DD_MODES",
    "FP32_MODES",
    "WarmSO101SiglipRuntime",
    "sum_timing",
]
