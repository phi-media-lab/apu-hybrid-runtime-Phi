#!/usr/bin/env python3
"""Compatibility shim for the packaged layer16 fc2 bridge runtime."""

from __future__ import annotations

import pathlib
import sys


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pi05_amd_runtime.so101_pi05_g214_l16_fc2_bridge_runtime import *  # noqa: F403
