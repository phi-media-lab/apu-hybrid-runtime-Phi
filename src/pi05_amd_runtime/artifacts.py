"""Artifact manifest for the accepted local runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .paths import default_repo_root


OPTIONAL_ARTIFACT_NAMES = {
    "warm_loop_legacy_shim",
    "so101_motor_adapter_legacy_shim",
    "so101_mujoco_env_legacy_shim",
    "candidate_processor_smoke_legacy_shim",
    "candidate_model_smoke_legacy_shim",
    "exact_siglip_reference_export_legacy_shim",
    "live_hybrid_rollout_smoke_legacy_shim",
    "prefix_cache_runtime_legacy_shim",
    "warm_hybrid_gpu_compare_legacy_shim",
    "l16_fc2_bridge_runtime_legacy_shim",
    "warm_steady_benchmark_legacy_shim",
    "rocm_smi_power_helper_legacy_shim",
    "runtime_build_script",
    "runtime_build_legacy_shim",
    "siglip_runtime_legacy_shim",
    "siglip_compact_range_legacy_shim",
    "siglip_block_legacy_shim",
    "npu_block_runner_legacy_shim",
    "siglip_range_legacy_shim",
}


@dataclass(frozen=True)
class ArtifactStatus:
    name: str
    path: Path
    required: bool
    exists: bool
    kind: str

    @property
    def ok(self) -> bool:
        return self.exists or not self.required


@dataclass(frozen=True)
class ArtifactManifest:
    repo_root: Path = field(default_factory=default_repo_root)

    def artifact_paths(self) -> dict[str, Path]:
        root = self.repo_root
        return {
            "warm_loop": root / "src/pi05_amd_runtime/warm_multichunk_action_loop.py",
            "warm_loop_legacy_shim": root / "scripts/so101_pi05_warm_multichunk_action_loop.py",
            "so101_motor_adapter": root / "src/pi05_amd_runtime/so101_motor_mujoco_adapter.py",
            "so101_motor_adapter_legacy_shim": root / "scripts/so101_motor_mujoco_adapter.py",
            "so101_mujoco_env": root / "src/pi05_amd_runtime/so101_mujoco_env.py",
            "so101_mujoco_env_legacy_shim": root / "scripts/so101_mujoco_env.py",
            "candidate_processor_smoke": root / "src/pi05_amd_runtime/so101_pi05_candidate_processor_smoke.py",
            "candidate_processor_smoke_legacy_shim": root / "scripts/so101_pi05_candidate_processor_smoke.py",
            "candidate_model_smoke": root / "src/pi05_amd_runtime/so101_pi05_candidate_model_smoke.py",
            "candidate_model_smoke_legacy_shim": root / "scripts/so101_pi05_candidate_model_smoke.py",
            "exact_siglip_reference_export": root / "src/pi05_amd_runtime/so101_pi05_exact_siglip_reference_export.py",
            "exact_siglip_reference_export_legacy_shim": root / "scripts/so101_pi05_exact_siglip_reference_export.py",
            "live_hybrid_rollout_smoke": root / "src/pi05_amd_runtime/so101_pi05_live_hybrid_rollout_smoke.py",
            "live_hybrid_rollout_smoke_legacy_shim": root / "scripts/so101_pi05_live_hybrid_rollout_smoke.py",
            "prefix_cache_runtime": root / "src/pi05_amd_runtime/so101_pi05_prefix_cache_runtime.py",
            "prefix_cache_runtime_legacy_shim": root / "scripts/so101_pi05_prefix_cache_runtime.py",
            "warm_hybrid_gpu_compare": root / "src/pi05_amd_runtime/so101_pi05_warm_hybrid_gpu_compare.py",
            "warm_hybrid_gpu_compare_legacy_shim": root / "scripts/so101_pi05_warm_hybrid_gpu_compare.py",
            "l16_fc2_bridge_runtime": root / "src/pi05_amd_runtime/so101_pi05_g214_l16_fc2_bridge_runtime.py",
            "l16_fc2_bridge_runtime_legacy_shim": root / "scripts/so101_pi05_g214_l16_fc2_bridge_runtime.py",
            "native_action_slab_runtime": root / "src/pi05_amd_runtime/native_action_slab.py",
            "warm_steady_benchmark": root / "src/pi05_amd_runtime/so101_pi05_warm_steady_benchmark.py",
            "warm_steady_benchmark_legacy_shim": root / "scripts/so101_pi05_warm_steady_benchmark.py",
            "rocm_smi_power_helper": root / "src/pi05_amd_runtime/measure_rocm_smi_power.py",
            "rocm_smi_power_helper_legacy_shim": root / "scripts/measure_rocm_smi_power.py",
            "runtime_build_module": root / "src/pi05_amd_runtime/build.py",
            "runtime_migration_audit_module": root / "src/pi05_amd_runtime/migration_audit.py",
            "runtime_benchmark_summary_module": root / "src/pi05_amd_runtime/benchmark_summary.py",
            "runtime_completion_audit_module": root / "src/pi05_amd_runtime/completion_audit.py",
            "runtime_build_script": root / "scripts/build_pi05_amd_runtime_artifacts.py",
            "runtime_build_legacy_shim": root / "scripts/build_pi05_amd_runtime_artifacts.py",
            "siglip_runtime": root / "src/pi05_amd_runtime/vision_runtime.py",
            "siglip_runtime_legacy_shim": root / "scripts/so101_siglip_warm_runtime.py",
            "siglip_compact_range_runtime": root / "src/pi05_amd_runtime/siglip_compact_range.py",
            "siglip_compact_range_legacy_shim": root / "scripts/run_amd_gpu_compact_siglip_range_inprocess.py",
            "siglip_block_runtime": root / "src/pi05_amd_runtime/siglip_block.py",
            "siglip_block_legacy_shim": root / "scripts/run_amd_gpu_fp32_oneblock.py",
            "npu_block_runner": root / "src/pi05_amd_runtime/npu_block_runner.py",
            "npu_block_runner_legacy_shim": root / "scripts/amd_gpu_npu_oneblock_runner.py",
            "siglip_range_runtime": root / "src/pi05_amd_runtime/siglip_range.py",
            "siglip_range_legacy_shim": root / "scripts/run_amd_gpu_mixed_siglip_range.py",
            "siglip_gpu_kernels_source": root / "native/siglip/amd_gpu_siglip_kernels_lib.cpp",
            "siglip_gpu_kernels_so": root / "build/libamd_siglip_kernels.so",
            "action_slab_backend_source": root / "native/action_slab/g346_full_slab_backend.cpp",
            "action_slab_backend_so": root
            / "build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so",
            "action_dispatcher_source": root / "native/torch_ops/action_slab_dispatcher.cpp",
            "action_dispatcher_so": root
            / "build/g389_dispatcher_native_op_prefix_compile_deploy_integration_preflight/so101_pi05_g389_dispatcher_full_slab_reuse_g384_ext.so",
            "action_slab_weight_manifest": root
            / "reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json",
            "action_slab_weight_cache_dir": root
            / "reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/weights_bf16",
            "model_weight": root / "external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/model.safetensors",
            "runner_checkpoint": root
            / "external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors",
            "post_layernorm_weights": root / "reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz",
            "g110_top": root / "reports/pi05_g110_so101_exact_siglip_reference_20260705_top.npz",
            "g110_wrist": root / "reports/pi05_g110_so101_exact_siglip_reference_20260705_wrist.npz",
            "g110_actions": root / "reports/pi05_g110_so101_exact_siglip_reference_20260705_actions.npz",
            "goal_completion_report": root
            / "reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.json",
        }

    def required_paths(self) -> dict[str, Path]:
        return {name: path for name, path in self.artifact_paths().items() if name not in OPTIONAL_ARTIFACT_NAMES}

    def optional_paths(self) -> dict[str, Path]:
        return {name: path for name, path in self.artifact_paths().items() if name in OPTIONAL_ARTIFACT_NAMES}

    def statuses(self) -> list[ArtifactStatus]:
        return [
            ArtifactStatus(
                name=name,
                path=path,
                required=name not in OPTIONAL_ARTIFACT_NAMES,
                exists=path.exists(),
                kind="directory" if path.is_dir() else "file",
            )
            for name, path in self.artifact_paths().items()
        ]

    def missing_required(self) -> list[ArtifactStatus]:
        return [status for status in self.statuses() if not status.ok]

    def as_dict(self) -> dict[str, dict[str, object]]:
        return {
            status.name: {
                "path": str(status.path),
                "required": status.required,
                "exists": status.exists,
                "kind": status.kind,
            }
            for status in self.statuses()
        }

    def assert_ready(self, names: Iterable[str] | None = None) -> None:
        selected = set(names or self.required_paths().keys())
        missing = [status for status in self.statuses() if status.name in selected and not status.ok]
        if missing:
            details = ", ".join(f"{status.name}={status.path}" for status in missing)
            raise FileNotFoundError(f"missing required Pi0.5 AMD runtime artifacts: {details}")
