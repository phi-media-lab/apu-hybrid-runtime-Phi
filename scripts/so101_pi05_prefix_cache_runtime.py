#!/usr/bin/env python3
"""Compatibility shim for the packaged SO101 Pi0.5 prefix-cache helpers."""

from __future__ import annotations

import pathlib
import sys


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pi05_amd_runtime.so101_pi05_prefix_cache_runtime import *  # noqa: F403
