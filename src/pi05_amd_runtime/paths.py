"""Repository path helpers for packaged runtime entrypoints and legacy shims."""

from __future__ import annotations

import os
from pathlib import Path
import sys


ENV_REPO_ROOT = "PI05_AMD_REPO_ROOT"


def default_repo_root() -> Path:
    env_root = os.environ.get(ENV_REPO_ROOT)
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def ensure_scripts_path(repo_root: Path | None = None) -> Path:
    """Add the legacy scripts directory to ``sys.path`` for historical probes.

    Packaged runtime modules should not call this; accepted runtime entrypoints
    import from ``pi05_amd_runtime`` directly.
    """
    root = (repo_root or default_repo_root()).resolve()
    scripts = root / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    return root
