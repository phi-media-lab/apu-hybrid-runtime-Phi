"""Thin package boundary for the AMD APU-specialized Pi0.5/SO101 runtime."""

from .artifacts import ArtifactManifest, ArtifactStatus
from .config import RuntimeConfig
from .runtime import Pi05So101Runtime, run_deploy_rollout
from .vision import SiglipRuntimeConfig, create_siglip_runtime

__all__ = [
    "ArtifactManifest",
    "ArtifactStatus",
    "Pi05So101Runtime",
    "RuntimeConfig",
    "SiglipRuntimeConfig",
    "WarmSO101SiglipRuntime",
    "create_siglip_runtime",
    "run_deploy_rollout",
]


def __getattr__(name: str) -> object:
    if name == "WarmSO101SiglipRuntime":
        from .vision_runtime import WarmSO101SiglipRuntime

        return WarmSO101SiglipRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
