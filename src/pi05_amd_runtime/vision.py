"""Vision-route adapters for the packaged runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import default_repo_root


@dataclass(frozen=True)
class SiglipRuntimeConfig:
    repo_root: Path = field(default_factory=default_repo_root)
    checkpoint: Path = Path("external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors")
    post_layernorm_weights: Path = Path("reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz")
    dd_prefix: str = "reports/so101_amd_npu_dd_siglip"
    lib_path: str = "build/libamd_siglip_kernels.so"
    attention_impl: str = "fused"
    linear_binary: str = "build/amd_gpu_linear_hipblas"
    linear_iters: int = 1

    def resolved_checkpoint(self) -> Path:
        return self.checkpoint if self.checkpoint.is_absolute() else self.repo_root / self.checkpoint

    def resolved_post_layernorm_weights(self) -> Path:
        if self.post_layernorm_weights.is_absolute():
            return self.post_layernorm_weights
        return self.repo_root / self.post_layernorm_weights


def create_siglip_runtime(
    config: SiglipRuntimeConfig | None = None,
    *,
    fc2_backend_by_layer: dict[int, Any] | None = None,
) -> Any:
    """Create the current warm hybrid/pure-GPU SigLIP runtime.

    The implementation still delegates to the validated script class while the
    native source is migrated into the package.
    """

    cfg = config or SiglipRuntimeConfig()
    from .vision_runtime import WarmSO101SiglipRuntime

    return WarmSO101SiglipRuntime(
        checkpoint=cfg.resolved_checkpoint(),
        post_layernorm_weights=cfg.resolved_post_layernorm_weights(),
        dd_prefix=cfg.dd_prefix,
        lib_path=cfg.lib_path,
        attention_impl=cfg.attention_impl,
        linear_binary=cfg.linear_binary,
        linear_iters=cfg.linear_iters,
        fc2_backend_by_layer=fc2_backend_by_layer,
    )
