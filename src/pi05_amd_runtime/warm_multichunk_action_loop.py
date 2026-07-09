#!/usr/bin/env python3
"""G68.44 production-style multi-chunk SO101 G47 hybrid/NPU action-loop benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import json
import os
import pathlib
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
from .action_expert import apply_dispatcher_plus_prefix_compile_candidate
from .so101_motor_mujoco_adapter import ACTION_RANGE_PRESETS, JOINT_NAMES, SO101MotorMuJoCoAdapter, action_motor_range_preset, run_self_test
from .so101_mujoco_env import AVAILABLE_CAMERAS, CUBE_NAMES, DEFAULT_SCENE, SO101MuJoCoEnv
from .so101_pi05_candidate_model_smoke import DEFAULT_G95_JSON, DEFAULT_LOCAL_DIR, DEFAULT_REPO, LARGE_WEIGHT_FILE, cuda_memory_summary, runtime_probe
from .so101_pi05_candidate_processor_smoke import jsonable, make_candidate_observation, tensor_summary
from .so101_pi05_exact_siglip_reference_export import compare_arrays, export_image_reference, load_policy_bundle, sample_actions_with_optional_projected_overrides, set_torch_seed
from .so101_pi05_live_hybrid_rollout_smoke import QueueAction, add_joint_bool_counts, add_joint_float_values, vector_dict, zero_joint_counts, zero_joint_values
from .so101_pi05_prefix_cache_runtime import to_numpy_f32
from .so101_pi05_warm_hybrid_gpu_compare import (
    action_cache_keyword_mode_summary,
    apply_action_cache_keyword_mode,
    np_stats,
    restore_action_cache_keyword_mode,
)
from .so101_pi05_g214_l16_fc2_bridge_runtime import (
    DEFAULT_BRIDGE_SO,
    DEFAULT_DD_BASE_DIR,
    DEFAULT_XCLBIN,
    SO101Layer16FC2BridgeBackend,
)
from .so101_pi05_warm_steady_benchmark import PowerSampler
from .vision_runtime import WarmSO101SiglipRuntime


DEFAULT_JSON_OUT = pathlib.Path("reports/pi05_g116_so101_warm_multichunk_action_loop_20260705.json")
DEFAULT_MD_OUT = pathlib.Path("reports/pi05_g116_so101_warm_multichunk_action_loop_20260705.md")
DEFAULT_RUNNER_CHECKPOINT = pathlib.Path(
    "external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors"
)
DEFAULT_POST_LN = pathlib.Path("reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz")
DEFAULT_G110_TOP = pathlib.Path("reports/pi05_g110_so101_exact_siglip_reference_20260705_top.npz")
DEFAULT_G110_WRIST = pathlib.Path("reports/pi05_g110_so101_exact_siglip_reference_20260705_wrist.npz")
DEFAULT_G110_ACTIONS = pathlib.Path("reports/pi05_g110_so101_exact_siglip_reference_20260705_actions.npz")
DEFAULT_FC2_BACKEND_PREWARM_ROUTE_NPZ = pathlib.Path("reports/pi05_g211_so101_l16_fc2_route_probe_20260707.npz")
DEFAULT_ACTION_NATIVE_SLAB_SOURCE = pathlib.Path(
    "native/action_slab/g346_full_slab_backend.cpp"
)
DEFAULT_ACTION_NATIVE_SLAB_BUILD_DIR = pathlib.Path(
    "build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend"
)
DEFAULT_ACTION_NATIVE_SLAB_LIB = (
    DEFAULT_ACTION_NATIVE_SLAB_BUILD_DIR / "libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so"
)
DEFAULT_ACTION_DISPATCHER_SLAB_SOURCE = pathlib.Path(
    "native/torch_ops/action_slab_dispatcher.cpp"
)
DEFAULT_ACTION_DISPATCHER_SLAB_BUILD_DIR = pathlib.Path(
    "build/g389_dispatcher_native_op_prefix_compile_deploy_integration_preflight"
)
DEFAULT_ACTION_DISPATCHER_SLAB_WEIGHT_MANIFEST = pathlib.Path(
    "reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json"
)
DISPATCHER_PLUS_PREFIX_CANDIDATE = "four_layer_slab_dispatcher_native_op_plus_prefix_compile"
DEPLOY_DEFAULT_CANDIDATE_POLICY_OFF = "off"
DEPLOY_DEFAULT_CANDIDATE_POLICY_DISPATCHER = "dispatcher_native_op_plus_prefix_compile"
DEPLOY_DEFAULT_CANDIDATE_REQUIREMENTS = {
    "measurement_mode": "deploy",
    "action_cache_keyword_mode": "legacy",
    "action_runtime_candidate": DISPATCHER_PLUS_PREFIX_CANDIDATE,
    "action_runtime_prewarm_requests": 1,
}
DEPLOY_DEFAULT_CANDIDATE_LOW_LEVEL_FIELDS = {
    "action_cache_keyword_mode",
    "action_runtime_candidate",
    "action_runtime_prewarm_requests",
}


def stat(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def argv_has_option(argv: list[str], option: str) -> bool:
    return any(token == option or token.startswith(option + "=") for token in argv)


def resolve_deploy_default_candidate_policy(args: argparse.Namespace, argv: list[str]) -> argparse.Namespace:
    policy = str(args.deploy_default_candidate_policy)
    policy_option_present = argv_has_option(argv, "--deploy-default-candidate-policy")
    tracked_options = {
        "measurement_mode": "--measurement-mode",
        "action_cache_keyword_mode": "--action-cache-keyword-mode",
        "action_runtime_candidate": "--action-runtime-candidate",
        "action_runtime_prewarm_requests": "--action-runtime-prewarm-requests",
    }
    explicit_fields = {
        field: getattr(args, field)
        for field, option in tracked_options.items()
        if argv_has_option(argv, option)
    }
    resolution: dict[str, Any] = {
        "policy": policy,
        "applied": False,
        "required": dict(DEPLOY_DEFAULT_CANDIDATE_REQUIREMENTS),
        "explicit_fields": dict(explicit_fields),
        "policy_option_present": bool(policy_option_present),
        "conflicts": {},
        "mode": "disabled",
    }
    if policy == DEPLOY_DEFAULT_CANDIDATE_POLICY_OFF:
        if policy_option_present:
            resolution["mode"] = "explicit_policy_off"
            args.deploy_default_candidate_policy_resolved = resolution
            return args
        explicit_low_level_fields = {
            field: value
            for field, value in explicit_fields.items()
            if field in DEPLOY_DEFAULT_CANDIDATE_LOW_LEVEL_FIELDS
        }
        if args.measurement_mode == "deploy" and not explicit_low_level_fields:
            for field, value in DEPLOY_DEFAULT_CANDIDATE_REQUIREMENTS.items():
                setattr(args, field, value)
            resolution.update(
                {
                    "applied": True,
                    "mode": "deploy_mode_default_profile",
                    "explicit_low_level_fields": {},
                }
            )
            args.deploy_default_candidate_policy_resolved = resolution
            return args
        if args.measurement_mode == "deploy" and explicit_low_level_fields:
            resolution.update(
                {
                    "mode": "manual_explicit_low_level_override",
                    "explicit_low_level_fields": dict(explicit_low_level_fields),
                }
            )
        args.deploy_default_candidate_policy_resolved = resolution
        return args
    if policy != DEPLOY_DEFAULT_CANDIDATE_POLICY_DISPATCHER:
        raise ValueError(f"unsupported deploy default candidate policy: {policy}")

    conflicts = {
        field: {
            "explicit": value,
            "required": DEPLOY_DEFAULT_CANDIDATE_REQUIREMENTS[field],
        }
        for field, value in explicit_fields.items()
        if value != DEPLOY_DEFAULT_CANDIDATE_REQUIREMENTS[field]
    }
    if conflicts:
        conflict_text = ", ".join(
            f"{field}={entry['explicit']!r} requires {entry['required']!r}"
            for field, entry in conflicts.items()
        )
        raise ValueError(
            "--deploy-default-candidate-policy refuses to silently override explicit conflicting "
            f"arguments: {conflict_text}"
        )

    for field, value in DEPLOY_DEFAULT_CANDIDATE_REQUIREMENTS.items():
        setattr(args, field, value)
    resolution.update(
        {
            "applied": True,
            "conflicts": {},
            "mode": "guarded_no_silent_override",
        }
    )
    args.deploy_default_candidate_policy_resolved = resolution
    return args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--local-dir", type=pathlib.Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--g95-json", type=pathlib.Path, default=DEFAULT_G95_JSON)
    parser.add_argument("--scene", type=pathlib.Path, default=DEFAULT_SCENE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--noise", choices=["zeros", "random"], default="zeros")
    parser.add_argument("--noise-seed", type=int, default=116000)
    parser.add_argument("--settle-steps", type=int, default=500)
    parser.add_argument("--control-steps", type=int, default=9)
    parser.add_argument("--sim-steps-per-control", type=int, default=17)
    parser.add_argument("--refresh-threshold", type=int, default=0)
    parser.add_argument("--n-action-steps", type=int, default=3)
    parser.add_argument("--min-model-requests", type=int, default=3)
    parser.add_argument(
        "--route-warmup-requests",
        type=int,
        default=0,
        help="Run this many hybrid/NPU action requests after runtime setup but before measured rollout timing.",
    )
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--top-camera", choices=AVAILABLE_CAMERAS, default="top")
    parser.add_argument("--wrist-camera", choices=AVAILABLE_CAMERAS, default="wrist")
    parser.add_argument("--task", default="pick up the cube")
    parser.add_argument("--adapter-preset", choices=sorted(ACTION_RANGE_PRESETS), default="observed_center_scale_p10_g80")
    parser.add_argument("--history-tail", type=int, default=12)
    parser.add_argument("--runner-checkpoint", type=pathlib.Path, default=DEFAULT_RUNNER_CHECKPOINT)
    parser.add_argument("--post-layernorm-weights", type=pathlib.Path, default=DEFAULT_POST_LN)
    parser.add_argument("--dd-prefix", default="reports/so101_amd_npu_dd_siglip")
    parser.add_argument("--lib", default="build/libamd_siglip_kernels.so")
    parser.add_argument(
        "--siglip-fc2-backend",
        choices=["none", "g214_l16_cabi"],
        default="none",
        help="Explicit opt-in SigLIP fc2 backend override. Default keeps the production route unchanged.",
    )
    parser.add_argument("--siglip-fc2-backend-bridge-so", type=pathlib.Path, default=DEFAULT_BRIDGE_SO)
    parser.add_argument("--siglip-fc2-backend-dd-base-dir", type=pathlib.Path, default=DEFAULT_DD_BASE_DIR)
    parser.add_argument("--siglip-fc2-backend-xclbin", type=pathlib.Path, default=DEFAULT_XCLBIN)
    parser.add_argument("--siglip-fc2-backend-kernel-prefix", default="DPU")
    parser.add_argument(
        "--siglip-fc2-backend-prewarm-iters",
        type=int,
        default=0,
        help="Opt-in deploy-context prewarm calls for the layer16 fc2 backend before measured rollout.",
    )
    parser.add_argument(
        "--siglip-fc2-backend-prewarm-route-npz",
        type=pathlib.Path,
        default=DEFAULT_FC2_BACKEND_PREWARM_ROUTE_NPZ,
        help="Route probe NPZ used for opt-in fc2 backend prewarm.",
    )
    parser.add_argument(
        "--siglip-fc2-backend-xrt-schedule-mode",
        type=int,
        choices=[0, 3],
        default=0,
        help="Explicit fc2 backend XRT schedule mode. 0 keeps the restored baseline; 3 uses chunk-major wait=true.",
    )
    parser.add_argument("--g110-top-npz", type=pathlib.Path, default=DEFAULT_G110_TOP)
    parser.add_argument("--g110-wrist-npz", type=pathlib.Path, default=DEFAULT_G110_WRIST)
    parser.add_argument("--g110-actions-npz", type=pathlib.Path, default=DEFAULT_G110_ACTIONS)
    parser.add_argument(
        "--measurement-mode",
        choices=["verify", "deploy"],
        default="verify",
        help="verify runs exact/pure/action drift side branches; deploy runs only the selected hybrid route and action path.",
    )
    parser.add_argument(
        "--action-cache-keyword-mode",
        choices=["source", "legacy"],
        default="source",
        help="source uses current PiGemma source; legacy temporarily restores the old attention cache keyword behavior.",
    )
    parser.add_argument(
        "--action-runtime-candidate",
        choices=[
            "none",
            "prefix_language_model_torch_compile_reduce_overhead",
            "four_layer_slab_native_guarded",
            "four_layer_slab_native_guarded_plus_prefix_compile",
            "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
            DISPATCHER_PLUS_PREFIX_CANDIDATE,
        ],
        default="none",
    )
    parser.add_argument("--compile-backend", default="inductor")
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--compile-fullgraph", action="store_true")
    parser.add_argument("--action-native-slab-source", type=pathlib.Path, default=DEFAULT_ACTION_NATIVE_SLAB_SOURCE)
    parser.add_argument("--action-native-slab-build-dir", type=pathlib.Path, default=DEFAULT_ACTION_NATIVE_SLAB_BUILD_DIR)
    parser.add_argument("--action-native-slab-lib", type=pathlib.Path, default=DEFAULT_ACTION_NATIVE_SLAB_LIB)
    parser.add_argument("--action-native-slab-hipcc", type=pathlib.Path, default=pathlib.Path("/opt/rocm-7.2.1/bin/hipcc"))
    parser.add_argument("--action-native-slab-rocm-lib", type=pathlib.Path, default=pathlib.Path("/opt/rocm-7.2.1/lib"))
    parser.add_argument("--action-native-slab-offload-arch", default="gfx1150")
    parser.add_argument("--action-native-slab-build-timeout-s", type=float, default=900.0)
    parser.add_argument("--action-native-slab-rebuild", action="store_true")
    parser.add_argument("--action-native-slab-sync", action="store_true", default=True)
    parser.add_argument("--action-native-slab-pointer-preserve", action="store_true")
    parser.add_argument("--action-dispatcher-slab-source", type=pathlib.Path, default=DEFAULT_ACTION_DISPATCHER_SLAB_SOURCE)
    parser.add_argument("--action-dispatcher-slab-build-dir", type=pathlib.Path, default=DEFAULT_ACTION_DISPATCHER_SLAB_BUILD_DIR)
    parser.add_argument("--action-dispatcher-slab-extension-name", default="so101_pi05_g389_dispatcher_full_slab_reuse_g384_ext")
    parser.add_argument("--action-dispatcher-slab-runner-lib", type=pathlib.Path, default=DEFAULT_ACTION_NATIVE_SLAB_LIB)
    parser.add_argument(
        "--action-dispatcher-slab-weight-manifest",
        type=pathlib.Path,
        default=DEFAULT_ACTION_DISPATCHER_SLAB_WEIGHT_MANIFEST,
    )
    parser.add_argument(
        "--action-runtime-prewarm-requests",
        type=int,
        default=0,
        help="Run this many action requests before measured rollout timing to pay candidate compile/warmup cost explicitly.",
    )
    parser.add_argument(
        "--deploy-default-candidate-policy",
        choices=[DEPLOY_DEFAULT_CANDIDATE_POLICY_OFF, DEPLOY_DEFAULT_CANDIDATE_POLICY_DISPATCHER],
        default=DEPLOY_DEFAULT_CANDIDATE_POLICY_OFF,
        help=(
            "Guarded deploy default-candidate policy. The dispatcher policy resolves to "
            "deploy/legacy/prewarm1 plus the dispatcher native-op plus prefix-compile candidate, "
            "and refuses explicit conflicting low-level arguments."
        ),
    )
    parser.add_argument("--power-sample-interval", type=float, default=0.5)
    parser.add_argument("--rocm-smi", default="rocm-smi")
    parser.add_argument("--json-out", type=pathlib.Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=pathlib.Path, default=DEFAULT_MD_OUT)
    return resolve_deploy_default_candidate_policy(parser.parse_args(), sys.argv[1:])


def apply_action_runtime_candidate(args: argparse.Namespace, torch: Any, policy: Any) -> tuple[dict[str, Any], Any]:
    started = time.perf_counter()
    if args.action_runtime_candidate == "none":
        return (
            {
                "candidate": "none",
                "applied": False,
                "setup_s": time.perf_counter() - started,
            },
            lambda: None,
        )
    if args.action_runtime_candidate == "prefix_language_model_torch_compile_reduce_overhead":
        language_model = policy.model.paligemma_with_expert.paligemma.model.language_model
        original = language_model.forward
        compile_kwargs = {
            "backend": args.compile_backend,
            "mode": args.compile_mode,
            "fullgraph": bool(args.compile_fullgraph),
        }
        try:
            compiled = torch.compile(original, dynamic=False, **compile_kwargs)
        except TypeError:
            compiled = torch.compile(original, **compile_kwargs)
        language_model.forward = compiled
        setup_s = time.perf_counter() - started

        def restore_language_model_forward() -> None:
            language_model.forward = original

        return (
            {
                "candidate": args.action_runtime_candidate,
                "applied": True,
                "target": "policy.model.paligemma_with_expert.paligemma.model.language_model.forward",
                "torch_compile": True,
                "compile_kwargs": compile_kwargs,
                "dynamic": False,
                "setup_s": setup_s,
            },
            restore_language_model_forward,
        )
    if args.action_runtime_candidate == "four_layer_slab_dispatcher_native_op_plus_prefix_compile":
        return apply_dispatcher_plus_prefix_compile_candidate(
            args=args,
            torch=torch,
            policy=policy,
            started=started,
            stat_fn=stat,
        )
    if args.action_runtime_candidate in {
        "four_layer_slab_native_guarded_plus_prefix_compile",
        "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
    }:
        native_selector_args = SimpleNamespace(**vars(args))
        native_selector_args.action_runtime_candidate = "four_layer_slab_native_guarded"
        native_selector_args.action_native_slab_pointer_preserve = bool(
            args.action_native_slab_pointer_preserve
            or args.action_runtime_candidate == "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve"
        )
        native_summary, restore_native = apply_action_runtime_candidate(native_selector_args, torch, policy)
        language_model = policy.model.paligemma_with_expert.paligemma.model.language_model
        original_forward = language_model.forward
        compile_kwargs = {
            "backend": args.compile_backend,
            "mode": args.compile_mode,
            "fullgraph": bool(args.compile_fullgraph),
        }
        compile_t0 = time.perf_counter()
        try:
            try:
                compiled = torch.compile(original_forward, dynamic=False, **compile_kwargs)
            except TypeError:
                compiled = torch.compile(original_forward, **compile_kwargs)
        except Exception:
            restore_native()
            raise
        language_model.forward = compiled
        setup_s = time.perf_counter() - started
        summary: dict[str, Any] = {
            "candidate": args.action_runtime_candidate,
            "applied": True,
            "target": (
                "policy.model.paligemma_with_expert.paligemma.model.language_model.forward "
                "with layers[0:4] native slab wrapper"
            ),
            "torch_compile": True,
            "compile_kwargs": compile_kwargs,
            "dynamic": False,
            "compile_setup_s": time.perf_counter() - compile_t0,
            "setup_s": setup_s,
            "native_four_layer_slab": True,
            "pointer_preserving_boundary": bool(native_selector_args.action_native_slab_pointer_preserve),
            "native_component": native_summary,
            "native_runner": native_summary.get("native_runner", {}),
            "native_wrapper": native_summary.get("native_wrapper", {}),
            "composition_order": "install_native_slab_wrapper_then_compile_language_model_forward",
            "deployment_default_change_allowed_now": False,
            "production_route_change_allowed_now": False,
            "npu_route_allowed_now": False,
        }

        def restore_composite_action_candidate() -> None:
            language_model.forward = original_forward
            restore_native()
            summary["native_runner"] = native_summary.get("native_runner", {})
            summary["native_wrapper"] = native_summary.get("native_wrapper", {})
            summary["native_component"] = native_summary
            summary["restore_order"] = "restore_compiled_forward_then_native_slab_wrapper"

        return summary, restore_composite_action_candidate
    if args.action_runtime_candidate == "four_layer_slab_native_guarded":
        import ctypes

        from pi05_amd_runtime.native_action_slab import (
            EXPECTED_PROFILE_DEBUG_BYTES,
            EXPECTED_WORKSPACE_BYTES,
            G267_WEIGHT_MANIFEST,
            build_lib,
            configure_runner,
            install_native_slab_wrapper,
            last_error,
            runner_stat_queries,
        )

        native_args = SimpleNamespace(
            source=args.action_native_slab_source,
            build_dir=args.action_native_slab_build_dir,
            lib=args.action_native_slab_lib,
            hipcc=args.action_native_slab_hipcc,
            rocm_lib=args.action_native_slab_rocm_lib,
            offload_arch=args.action_native_slab_offload_arch,
            timeout_s=float(args.action_native_slab_build_timeout_s),
            skip_build_lib=(not bool(args.action_native_slab_rebuild) and args.action_native_slab_lib.exists()),
            slab_start=0,
            slab_layers=4,
            sync_native_wrapper=bool(args.action_native_slab_sync),
            pointer_preserving_boundary=bool(args.action_native_slab_pointer_preserve),
        )
        build = build_lib(native_args)
        if build.get("returncode") != 0 or not native_args.lib.exists():
            raise RuntimeError(f"native action slab build/load failed: {build}")
        lib = configure_runner(native_args.lib)
        handle = ctypes.c_void_p()
        create_t0 = time.perf_counter()
        create_rc = lib.so101_pi05_g346_full_slab_no_profile_runner_create(
            str(G267_WEIGHT_MANIFEST).encode("utf-8"),
            ctypes.byref(handle),
        )
        create_ms = (time.perf_counter() - create_t0) * 1000.0
        if int(create_rc) != 0 or not handle.value:
            raise RuntimeError(f"native action slab runner create failed rc={create_rc}: {last_error(lib)}")

        lm = policy.model.paligemma_with_expert.paligemma.model.language_model
        capture: dict[str, Any] = {
            "phase": "measured",
            "prewarm_native_slab_call_count": 0,
            "measured_native_slab_call_count": 0,
            "prewarm_identity_call_count_by_layer": {str(index): 0 for index in range(1, 4)},
            "measured_identity_call_count_by_layer": {str(index): 0 for index in range(1, 4)},
            "prewarm_native_run_records": [],
            "measured_native_run_records": [],
            "prewarm_conversion_records": [],
            "measured_conversion_records": [],
            "prewarm_conversion_copy_bytes": 0,
            "measured_conversion_copy_bytes": 0,
            "prewarm_pointer_summaries": [],
            "measured_pointer_summaries": [],
        }
        original_forwards, restore_native_wrapper = install_native_slab_wrapper(
            args=native_args,
            torch=torch,
            layers=lm.layers,
            lib=lib,
            handle=handle,
            capture=capture,
        )
        del original_forwards
        setup_s = time.perf_counter() - started
        summary: dict[str, Any] = {
            "candidate": args.action_runtime_candidate,
            "applied": True,
            "target": "policy.model.paligemma_with_expert.paligemma.model.language_model.layers[0:4]",
            "native_four_layer_slab": True,
            "torch_compile": False,
            "setup_s": setup_s,
            "build": build,
            "native_runner": {
                "lib": str(native_args.lib),
                "create_rc": int(create_rc),
                "create_ms": float(create_ms),
                "workspace_expected_bytes": int(EXPECTED_WORKSPACE_BYTES),
                "profile_debug_expected_bytes": int(EXPECTED_PROFILE_DEBUG_BYTES),
            },
            "native_wrapper": {
                "sync_native_wrapper": bool(native_args.sync_native_wrapper),
                "pointer_preserving_boundary": bool(native_args.pointer_preserving_boundary),
                "capture": capture,
            },
            "deployment_default_change_allowed_now": False,
            "production_route_change_allowed_now": False,
            "npu_route_allowed_now": False,
        }

        def restore_native_action_candidate() -> None:
            capture["phase"] = "restored"
            runner_stats: dict[str, Any] = {}
            try:
                runner_stats = runner_stat_queries(lib, handle)
            except Exception as exc:  # noqa: BLE001
                runner_stats = {"query_error": repr(exc)}
            measured_run_ms = [float(row["wall_ms"]) for row in capture.get("measured_native_run_records", [])]
            prewarm_run_ms = [float(row["wall_ms"]) for row in capture.get("prewarm_native_run_records", [])]
            summary["native_runner"].update(runner_stats)
            summary["native_wrapper"].update(
                {
                    "timing_ms": {
                        "prewarm": stat(prewarm_run_ms),
                        "measured": stat(measured_run_ms),
                    },
                    "copy_accounting": {
                        "prewarm_conversion_copy_bytes": int(capture.get("prewarm_conversion_copy_bytes", 0)),
                        "measured_conversion_copy_bytes": int(capture.get("measured_conversion_copy_bytes", 0)),
                        "measured_conversion_copy_mib": float(
                            int(capture.get("measured_conversion_copy_bytes", 0)) / (1024.0 * 1024.0)
                        ),
                    },
                    "measured_native_slab_call_count": int(capture.get("measured_native_slab_call_count", 0)),
                    "measured_identity_call_count_by_layer": capture.get("measured_identity_call_count_by_layer", {}),
                }
            )
            restore_native_wrapper()
            lib.so101_pi05_g346_full_slab_no_profile_runner_destroy(handle)
            summary["native_runner"]["destroy_called"] = True

        return summary, restore_native_action_candidate
    raise ValueError(f"unsupported action runtime candidate: {args.action_runtime_candidate}")


def action_chunk(
    *,
    args: argparse.Namespace,
    torch: Any,
    policy: Any,
    images: list[Any],
    img_masks: list[Any],
    tokens: Any,
    masks: Any,
    noise: Any,
    overrides: dict[int, Any] | None,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    actions, captured, elapsed_s = sample_actions_with_optional_projected_overrides(
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        projected_overrides=overrides,
        num_inference_steps=args.num_inference_steps,
    )
    return to_numpy_f32(actions), captured, elapsed_s


def action_tensor_deploy(
    *,
    args: argparse.Namespace,
    torch: Any,
    policy: Any,
    images: list[Any],
    img_masks: list[Any],
    tokens: Any,
    masks: Any,
    noise: Any,
    overrides: dict[int, Any],
) -> tuple[Any, float, dict[str, Any]]:
    module = policy.model.paligemma_with_expert
    original = module.embed_image
    call_idx = 0

    def patched_embed_image(img):
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        if idx not in overrides:
            raise RuntimeError(f"deploy action path missing projected override for image index {idx}")
        return overrides[idx].to(device=img.device, dtype=img.dtype)

    module.embed_image = patched_embed_image
    try:
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            actions = policy.model.sample_actions(
                images,
                img_masks,
                tokens,
                masks,
                noise=noise,
                num_steps=args.num_inference_steps,
            )
            original_action_dim = policy.config.output_features["action"].shape[0]
            actions = actions[:, :, :original_action_dim]
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - start
    finally:
        module.embed_image = original
    return actions, elapsed_s, {"embed_image_calls": call_idx, "captured_projected_to_numpy": False}


def extract_layer1_only(*, torch: Any, policy: Any, image: Any) -> Any:
    vision_model = policy.model.paligemma_with_expert.paligemma.model.vision_tower.vision_model
    with torch.inference_mode():
        image_f32 = image.to(torch.float32)
        hidden = vision_model.embeddings(image_f32, interpolate_pos_encoding=False)
        layers = vision_model.encoder.layers
        if len(layers) > 0 and layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            hidden = hidden.to(torch.bfloat16)
        for layer in layers[:2]:
            hidden = layer(hidden, None, output_attentions=False)[0]
    return hidden


def value_nbytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if hasattr(value, "element_size") and hasattr(value, "nelement"):
        return int(value.element_size() * value.nelement())
    if isinstance(value, dict):
        return int(sum(value_nbytes(item) for item in value.values()))
    if isinstance(value, (list, tuple)):
        return int(sum(value_nbytes(item) for item in value))
    return 0


def copy_entry(
    *,
    name: str,
    direction: str,
    bytes_count: int,
    count: int = 1,
    source: str | None = None,
    target: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "direction": direction,
        "bytes": int(bytes_count),
        "count": int(count),
        "source": source,
        "target": target,
        "note": note,
    }


def summarize_copy_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    by_direction: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    total_count = 0
    for entry in entries:
        direction = str(entry.get("direction"))
        name = str(entry.get("name"))
        bytes_count = int(entry.get("bytes", 0))
        count = int(entry.get("count", 1))
        total_bytes += bytes_count
        total_count += count
        by_direction.setdefault(direction, {"count": 0, "bytes": 0})
        by_direction[direction]["count"] += count
        by_direction[direction]["bytes"] += bytes_count
        by_name.setdefault(name, {"count": 0, "bytes": 0, "directions": sorted({direction})})
        by_name[name]["count"] += count
        by_name[name]["bytes"] += bytes_count
        by_name[name]["directions"] = sorted(set(by_name[name]["directions"]) | {direction})
    return {
        "entry_count": len(entries),
        "copy_count": int(total_count),
        "total_bytes": int(total_bytes),
        "total_mib": float(total_bytes / (1024 * 1024)),
        "by_direction": by_direction,
        "by_name": by_name,
    }


def summarize_chunk_copy_accounting(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for chunk in chunks:
        entries.extend(chunk.get("copy_accounting", {}).get("entries", []))
    return summarize_copy_entries(entries)


def bytes_from_record(copy_record: dict[str, Any], key: str = "total_boundary_bytes") -> int:
    bytes_map = copy_record.get("bytes", {}) if isinstance(copy_record, dict) else {}
    return int(bytes_map.get(key, 0))


@contextmanager
def layer16_fc2_backend_scope(args: argparse.Namespace):
    summary: dict[str, Any] = {
        "mode": args.siglip_fc2_backend,
        "enabled": False,
        "layers": [],
        "production_default": args.siglip_fc2_backend == "none",
    }
    if args.siglip_fc2_backend == "none":
        yield {}, summary
        return

    if args.siglip_fc2_backend != "g214_l16_cabi":
        raise ValueError(f"unsupported SigLIP fc2 backend: {args.siglip_fc2_backend}")

    with SO101Layer16FC2BridgeBackend(
        bridge_so=args.siglip_fc2_backend_bridge_so,
        dd_base_dir=args.siglip_fc2_backend_dd_base_dir,
        xclbin=args.siglip_fc2_backend_xclbin,
        kernel_prefix=args.siglip_fc2_backend_kernel_prefix,
        xrt_schedule_mode=args.siglip_fc2_backend_xrt_schedule_mode,
    ) as backend:
        summary = {
            "mode": args.siglip_fc2_backend,
            "enabled": True,
            "layers": [16],
            "production_default": False,
            "bridge_so": str(args.siglip_fc2_backend_bridge_so),
            "dd_base_dir": str(args.siglip_fc2_backend_dd_base_dir),
            "xclbin": str(args.siglip_fc2_backend_xclbin),
            "kernel_prefix": args.siglip_fc2_backend_kernel_prefix,
            "impl": "g214_ctypes_cabi_layer16_fc2_bridge"
            if args.siglip_fc2_backend_xrt_schedule_mode == 0
            else "g220_ctypes_cabi_layer16_fc2_bridge_chunk_major_wait_true",
            "xrt_schedule_mode": args.siglip_fc2_backend_xrt_schedule_mode,
            "bridge_info": dict(backend.info),
            "host_ptr_xrt_bo_sync_required": True,
            "device_resident_hip_xrt_zero_copy": False,
        }
        yield {16: backend}, summary


def load_fc2_backend_prewarm_inputs(path: pathlib.Path) -> dict[str, Any]:
    data = np.load(path)
    required = [
        "tile0_input_fp32",
        "tile1_input_fp32",
        "tile2_input_fp32",
        "tile3_input_fp32",
        "layer16_fc2_bias",
        "after_attn",
        "current_mlp",
        "current_full",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"fc2 backend prewarm route npz missing keys: {missing}")
    return {
        "tiles": [np.ascontiguousarray(data[f"tile{tile}_input_fp32"], dtype=np.float32) for tile in range(4)],
        "bias": np.ascontiguousarray(data["layer16_fc2_bias"], dtype=np.float32),
        "after_attn": np.ascontiguousarray(data["after_attn"], dtype=np.float32),
        "current_mlp": np.ascontiguousarray(data["current_mlp"], dtype=np.float32),
        "current_full": np.ascontiguousarray(data["current_full"], dtype=np.float32),
    }


def summarize_fc2_backend_latency(entries: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["total", "hip_rne", "xrt", "hip_bf16_sum", "python_wall"]
    return {
        key: stat([float(entry.get("latency_ms", {}).get(key, 0.0)) for entry in entries])
        for key in keys
    }


def run_fc2_backend_prewarm(
    fc2_backend_by_layer: dict[int, SO101Layer16FC2BridgeBackend],
    args: argparse.Namespace,
) -> dict[str, Any]:
    requested = int(args.siglip_fc2_backend_prewarm_iters)
    result: dict[str, Any] = {
        "requested": requested,
        "completed": 0,
        "enabled": requested > 0,
        "route_npz": str(args.siglip_fc2_backend_prewarm_route_npz),
        "entries": [],
        "timing_summary_ms": {},
        "comparison": {},
    }
    if requested <= 0:
        return result
    if 16 not in fc2_backend_by_layer:
        raise ValueError("--siglip-fc2-backend-prewarm-iters requires --siglip-fc2-backend g214_l16_cabi")
    payload = load_fc2_backend_prewarm_inputs(args.siglip_fc2_backend_prewarm_route_npz)
    backend = fc2_backend_by_layer[16]
    last_full: np.ndarray | None = None
    last_mlp: np.ndarray | None = None
    for index in range(requested):
        full, mlp, backend_entry = backend.run_layer16_fc2(
            tiles=payload["tiles"],
            bias=payload["bias"],
            after_attn=payload["after_attn"],
            want_mlp=True,
        )
        latency_ms = dict(backend_entry.get("latency_ms", {}))
        result["entries"].append(
            {
                "index": index,
                "latency_ms": latency_ms,
                "impl": backend_entry.get("impl"),
                "xrt_schedule_mode": backend_entry.get("xrt_schedule_mode"),
                "xrt_schedule_description": backend_entry.get("xrt_schedule_description"),
                "copy_bytes": backend_entry.get("copy_bytes", {}),
            }
        )
        last_full = full
        last_mlp = mlp
    result["completed"] = len(result["entries"])
    result["timing_summary_ms"] = summarize_fc2_backend_latency(result["entries"])
    if last_full is not None and last_mlp is not None:
        result["comparison"] = {
            "mlp_vs_current_route": compare_arrays(last_mlp, payload["current_mlp"]),
            "full_vs_current_route": compare_arrays(last_full, payload["current_full"]),
        }
    return result


def runtime_record_copy_entries(feature_key: str, record: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for layer, layer_record in sorted(record.get("range_entries", {}).items(), key=lambda item: int(item[0])):
        copy_record = layer_record.get("timings", {}).get("device_block_copy_bytes", {})
        entries.append(
            copy_entry(
                name=f"{feature_key}.range_layer{layer}.device_cached_fp32",
                direction="runtime_internal_hip_workspace_boundary",
                bytes_count=bytes_from_record(copy_record),
                source="host_visible_numpy_or_weights",
                target="HIP_workspace",
                note="Runtime-visible HIP workspace/weight boundary estimate, not physical DRAM traffic.",
            )
        )
    for layer, layer_record in sorted(record.get("suffix_entries", {}).items(), key=lambda item: int(item[0])):
        timings = layer_record.get("timings", {})
        dd_copy = timings.get("dd_copy_total_bytes", {})
        gpu_glue_copy = timings.get("gpu_glue_copy_total_bytes", {})
        linear_copy = timings.get("linear_copy_bytes", {})
        fc2_backend_copy = timings.get("fc2_backend_copy_total_bytes", {})
        entries.append(
            copy_entry(
                name=f"{feature_key}.suffix_layer{layer}.dd_visible",
                direction="runtime_internal_dd_visible_boundary",
                bytes_count=bytes_from_record(dd_copy, "visible_boundary_bytes"),
                source="ORT_CPU_visible_input",
                target="ORT_CPU_visible_output",
                note="DD/ORT visible input/output boundary estimate.",
            )
        )
        entries.append(
            copy_entry(
                name=f"{feature_key}.suffix_layer{layer}.gpu_glue",
                direction="runtime_internal_hip_glue_boundary",
                bytes_count=bytes_from_record(gpu_glue_copy),
                source="host_visible_numpy",
                target="HIP_glue_kernels",
                note="HIP glue visible input/output boundary estimate.",
            )
        )
        entries.append(
            copy_entry(
                name=f"{feature_key}.suffix_layer{layer}.linear_cached",
                direction="runtime_internal_cached_linear_boundary",
                bytes_count=bytes_from_record(linear_copy),
                source="host_visible_numpy",
                target="cached_HIP_linear",
                note="Expected to be zero after persistent cached linears.",
            )
        )
        fc2_backend_bytes = bytes_from_record(fc2_backend_copy)
        if fc2_backend_bytes > 0:
            entries.append(
                copy_entry(
                    name=f"{feature_key}.suffix_layer{layer}.fc2_backend",
                    direction="runtime_internal_fc2_backend_boundary",
                    bytes_count=fc2_backend_bytes,
                    source="host_ptr_bf16_bridge",
                    target="XRT_direct_bo_and_HIP_sum",
                    note="Runtime-visible G214 C ABI layer16 fc2 backend XRT activation sync boundary.",
                )
            )
    return entries


def summarize_side_branches(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for chunk in chunks for key in chunk.get("side_branches", {})})
    return {
        key: {
            "count_true": int(sum(bool(chunk.get("side_branches", {}).get(key)) for chunk in chunks)),
            "any_true": bool(any(bool(chunk.get("side_branches", {}).get(key)) for chunk in chunks)),
        }
        for key in keys
    }


def build_processed_observation(
    *,
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    policy_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    torch = policy_bundle["torch"]
    preprocessor = policy_bundle["preprocessor"]
    policy = policy_bundle["policy"]
    observation, obs_meta = make_candidate_observation(
        env,
        adapter,
        width=args.render_width,
        height=args.render_height,
        task=args.task,
        top_camera=args.top_camera,
        wrist_camera=args.wrist_camera,
    )
    preprocess_t0 = time.perf_counter()
    processed = preprocessor(observation)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    preprocess_s = time.perf_counter() - preprocess_t0
    images, img_masks = policy._preprocess_images(processed)  # noqa: SLF001
    return {
        "observation_meta": obs_meta,
        "preprocess_s": preprocess_s,
        "processed": processed,
        "images": images,
        "img_masks": img_masks,
        "tokens": processed["observation.language.tokens"],
        "masks": processed["observation.language.attention_mask"],
    }


def make_policy_noise(*, args: argparse.Namespace, policy_bundle: dict[str, Any], chunk_id: int) -> Any:
    torch = policy_bundle["torch"]
    cfg = policy_bundle["cfg"]
    if args.noise == "zeros":
        return torch.zeros((1, cfg.chunk_size, cfg.max_action_dim), dtype=torch.float32, device=args.device)
    set_torch_seed(torch, args.noise_seed + chunk_id)
    return policy_bundle["policy"].model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), args.device)


def set_action_candidate_capture_phase(action_candidate_patch: dict[str, Any] | None, phase: str) -> int:
    if not isinstance(action_candidate_patch, dict):
        return 0
    candidates = [
        action_candidate_patch.get("native_wrapper", {}).get("capture"),
        action_candidate_patch.get("dispatcher_wrapper", {}).get("capture"),
        action_candidate_patch.get("native_component", {}).get("native_wrapper", {}).get("capture"),
        action_candidate_patch.get("native_component", {}).get("dispatcher_wrapper", {}).get("capture"),
    ]
    seen: set[int] = set()
    count = 0
    for capture in candidates:
        if not isinstance(capture, dict):
            continue
        identity = id(capture)
        if identity in seen:
            continue
        seen.add(identity)
        capture["phase"] = phase
        count += 1
    return count


def prewarm_action_runtime(
    *,
    args: argparse.Namespace,
    policy_bundle: dict[str, Any],
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    action_candidate_patch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requested = int(args.action_runtime_prewarm_requests)
    summary: dict[str, Any] = {
        "requested": requested,
        "completed": 0,
        "enabled": requested > 0,
        "excluded_from_rollout_timing": True,
        "candidate_capture_phase_set_count": 0,
        "action_elapsed_s": [],
        "wall_s": 0.0,
    }
    if requested <= 0:
        return summary

    torch = policy_bundle["torch"]
    cfg = policy_bundle["cfg"]
    preprocessor = policy_bundle["preprocessor"]
    policy = policy_bundle["policy"]
    started = time.perf_counter()
    summary["candidate_capture_phase_set_count"] = set_action_candidate_capture_phase(action_candidate_patch, "prewarm")

    for run_idx in range(requested):
        observation, _ = make_candidate_observation(
            env,
            adapter,
            width=args.render_width,
            height=args.render_height,
            task=args.task,
            top_camera=args.top_camera,
            wrist_camera=args.wrist_camera,
        )
        processed = preprocessor(observation)
        images, img_masks = policy._preprocess_images(processed)  # noqa: SLF001
        tokens = processed["observation.language.tokens"]
        masks = processed["observation.language.attention_mask"]
        if args.noise == "zeros":
            noise = torch.zeros((1, cfg.chunk_size, cfg.max_action_dim), dtype=torch.float32, device=args.device)
        else:
            set_torch_seed(torch, args.noise_seed + 100000 + run_idx)
            noise = policy.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), args.device)
        _, _, elapsed_s = action_chunk(
            args=args,
            torch=torch,
            policy=policy,
            images=images,
            img_masks=img_masks,
            tokens=tokens,
            masks=masks,
            noise=noise,
            overrides=None,
        )
        summary["completed"] = run_idx + 1
        summary["action_elapsed_s"].append(elapsed_s)

    summary["wall_s"] = time.perf_counter() - started
    summary["action_elapsed_summary_s"] = stat([float(value) for value in summary["action_elapsed_s"]])
    return summary


def route_steps_ms(record: dict[str, Any]) -> float:
    timing = record["timing_summary"]
    if record["route"] == "warm_hybrid_npu":
        return float(timing["range_plus_suffix_steps_total_ms"])
    return float(timing["range_steps_total_ms"])


def g110_artifact_summary(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "top": args.g110_top_npz,
        "wrist": args.g110_wrist_npz,
        "actions": args.g110_actions_npz,
    }
    out: dict[str, Any] = {}
    for name, path in paths.items():
        entry: dict[str, Any] = {"path": str(path), "exists": path.exists()}
        if path.exists():
            with np.load(path) as data:
                entry["keys"] = sorted(data.files)
                entry["shapes"] = {key: list(data[key].shape) for key in data.files}
        out[name] = entry
    return out


def probe_power_counter_availability() -> dict[str, Any]:
    hwmon: list[dict[str, Any]] = []
    for root in sorted(pathlib.Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            name = (root / "name").read_text(encoding="utf-8").strip()
        except OSError:
            name = None
        power_inputs = []
        for power_input in sorted(root.glob("power*_input")):
            label = None
            label_path = power_input.with_name(power_input.name.replace("_input", "_label"))
            if label_path.exists():
                try:
                    label = label_path.read_text(encoding="utf-8").strip()
                except OSError:
                    label = None
            power_inputs.append({"path": str(power_input), "label": label})
        if power_inputs:
            hwmon.append({"path": str(root), "name": name, "power_inputs": power_inputs})
    return {
        "xrt_smi": shutil.which("xrt-smi"),
        "xbutil": shutil.which("xbutil"),
        "hwmon_power_inputs": hwmon,
        "note": "Only rocm-smi GPU package proxy is sampled in this benchmark unless another source is explicitly added later.",
    }


def request_deploy_action(
    *,
    step: int,
    chunk_id: int,
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    policy_bundle: dict[str, Any],
    runtime: WarmSO101SiglipRuntime,
    args: argparse.Namespace,
) -> tuple[list[QueueAction], dict[str, Any]]:
    chunk_t0 = time.perf_counter()
    torch = policy_bundle["torch"]
    cfg = policy_bundle["cfg"]
    policy = policy_bundle["policy"]
    postprocessor = policy_bundle["postprocessor"]
    projector = policy.model.paligemma_with_expert.paligemma.model.multi_modal_projector
    projector_dtype = next(projector.parameters()).dtype
    image_feature_order = [key for key in cfg.image_features if key in cfg.input_features]
    copy_entries: list[dict[str, Any]] = []

    obs = build_processed_observation(env=env, adapter=adapter, policy_bundle=policy_bundle, args=args)
    noise = make_policy_noise(args=args, policy_bundle=policy_bundle, chunk_id=chunk_id)
    processed_keys = {
        "observation.images.top",
        "observation.images.wrist",
        "observation.state",
        "observation.language.tokens",
        "observation.language.attention_mask",
    }
    for key, value in obs["processed"].items():
        if key in processed_keys:
            copy_entries.append(
                copy_entry(
                    name=f"processed.{key}",
                    direction="processor_output_to_policy_input",
                    bytes_count=value_nbytes(value),
                    note="Logical accounting of preprocessor output consumed by policy preprocessing.",
                )
            )
    for image_idx, feature_key in enumerate(image_feature_order):
        copy_entries.append(
            copy_entry(
                name=f"{feature_key}.policy_image_tensor",
                direction="policy_image_to_gpu_vision",
                bytes_count=value_nbytes(obs["images"][image_idx]),
                source="policy_preprocess",
                target=str(getattr(obs["images"][image_idx], "device", args.device)),
            )
        )

    layer1_outputs: dict[str, np.ndarray] = {}
    feature_records: dict[str, Any] = {}
    layer1_t0 = time.perf_counter()
    for image_idx, feature_key in enumerate(image_feature_order):
        layer1 = extract_layer1_only(torch=torch, policy=policy, image=obs["images"][image_idx])
        layer1_np = to_numpy_f32(layer1)
        layer1_outputs[feature_key] = layer1_np
        copy_entries.append(
            copy_entry(
                name=f"{feature_key}.layer1",
                direction="gpu_to_host_for_hybrid_runtime",
                bytes_count=value_nbytes(layer1),
                source=str(getattr(layer1, "device", args.device)),
                target="host_numpy",
            )
        )
        feature_records[feature_key] = {
            "layer1_summary": np_stats(layer1_np),
            "route": "hybrid_npu",
        }
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    layer1_extract_s = time.perf_counter() - layer1_t0

    hybrid_siglips: dict[str, np.ndarray] = {}
    hybrid_records: dict[str, dict[str, Any]] = {}
    hybrid_t0 = time.perf_counter()
    for feature_key in image_feature_order:
        copy_entries.append(
            copy_entry(
                name=f"{feature_key}.hybrid_runtime_input_layer1",
                direction="host_to_hybrid_gpu_npu_runtime",
                bytes_count=value_nbytes(layer1_outputs[feature_key]),
                source="host_numpy",
                target="WarmSO101SiglipRuntime.run_hybrid",
            )
        )
        hybrid_siglip, hybrid_record = runtime.run_hybrid(layer1_outputs[feature_key], exact_siglip=None)
        hybrid_siglips[feature_key] = hybrid_siglip
        hybrid_records[feature_key] = hybrid_record
        runtime_entries = runtime_record_copy_entries(feature_key, hybrid_record)
        copy_entries.extend(runtime_entries)
        copy_entries.append(
            copy_entry(
                name=f"{feature_key}.hybrid_runtime_output_siglip",
                direction="hybrid_gpu_npu_runtime_to_host",
                bytes_count=value_nbytes(hybrid_siglip),
                source="WarmSO101SiglipRuntime.run_hybrid",
                target="host_numpy",
            )
        )
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    hybrid_route_s = time.perf_counter() - hybrid_t0

    hybrid_overrides: dict[int, Any] = {}
    projector_t0 = time.perf_counter()
    with torch.inference_mode():
        for image_idx, feature_key in enumerate(image_feature_order):
            copy_entries.append(
                copy_entry(
                    name=f"{feature_key}.siglip_projector_input",
                    direction="host_to_gpu_projector",
                    bytes_count=value_nbytes(hybrid_siglips[feature_key]),
                    source="host_numpy",
                    target=args.device,
                )
            )
            hybrid_projected = projector(torch.as_tensor(hybrid_siglips[feature_key], device=args.device, dtype=projector_dtype)).detach()
            hybrid_overrides[image_idx] = hybrid_projected
            copy_entries.append(
                copy_entry(
                    name=f"{feature_key}.projector_output_action_embed",
                    direction="gpu_resident_projector_to_action",
                    bytes_count=value_nbytes(hybrid_projected),
                    source=str(getattr(hybrid_projected, "device", args.device)),
                    target="action_embed_override",
                    note="No host copy intended in deploy path.",
                )
            )
            feature_records[feature_key].update(
                {
                    "hybrid_siglip_summary": np_stats(hybrid_siglips[feature_key]),
                    "hybrid_runtime": hybrid_records[feature_key],
                    "hybrid_steps_ms": route_steps_ms(hybrid_records[feature_key]),
                    "route_steps_ms": route_steps_ms(hybrid_records[feature_key]),
                    "hybrid_runtime_copy_summary": summarize_copy_entries(runtime_record_copy_entries(feature_key, hybrid_records[feature_key])),
                }
            )
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    projector_s = time.perf_counter() - projector_t0

    hybrid_action_tensor, hybrid_action_s, action_injection = action_tensor_deploy(
        args=args,
        torch=torch,
        policy=policy,
        images=obs["images"],
        img_masks=obs["img_masks"],
        tokens=obs["tokens"],
        masks=obs["masks"],
        noise=noise,
        overrides=hybrid_overrides,
    )
    copy_entries.append(
        copy_entry(
            name="action_tensor",
            direction="gpu_resident_action_to_postprocessor",
            bytes_count=value_nbytes(hybrid_action_tensor),
            source=str(getattr(hybrid_action_tensor, "device", args.device)),
            target="postprocessor",
            note="Action tensor remains on-device until postprocessor/final motor extraction.",
        )
    )

    post_t0 = time.perf_counter()
    hybrid_motor_tensor = postprocessor(hybrid_action_tensor)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    postprocess_s = time.perf_counter() - post_t0
    motor_actions = hybrid_motor_tensor.detach().cpu().float().numpy()[0]
    copy_entries.append(
        copy_entry(
            name="motor_actions",
            direction="postprocessor_to_host_motor_adapter",
            bytes_count=value_nbytes(hybrid_motor_tensor),
            source=str(getattr(hybrid_motor_tensor, "device", "unknown")),
            target="host_numpy",
        )
    )

    queued: list[QueueAction] = []
    input_outside_counts: list[float] = []
    output_saturation_counts: list[float] = []
    input_outside_by_joint = zero_joint_counts()
    output_saturation_by_joint = zero_joint_counts()
    input_clip_abs_sum_by_joint = zero_joint_values()
    input_clip_abs_max_by_joint = zero_joint_values()
    for action_index, motor_action in enumerate(motor_actions[: args.n_action_steps]):
        conversion = adapter.motor_action_to_mujoco(motor_action.tolist())
        clip_abs = {joint: abs(conversion.input[joint] - conversion.clipped_input[joint]) for joint in JOINT_NAMES}
        input_outside_counts.append(float(conversion.input_outside_count))
        output_saturation_counts.append(float(conversion.output_saturation_count))
        add_joint_bool_counts(input_outside_by_joint, conversion.input_outside_range)
        add_joint_bool_counts(output_saturation_by_joint, conversion.output_saturated)
        add_joint_float_values(input_clip_abs_sum_by_joint, clip_abs)
        for joint in JOINT_NAMES:
            input_clip_abs_max_by_joint[joint] = max(input_clip_abs_max_by_joint[joint], clip_abs[joint])
        queued.append(
            QueueAction(
                motor_action=[float(value) for value in motor_action.tolist()],
                mujoco_action=conversion.output_clamped,
                chunk_id=chunk_id,
                action_index=action_index,
                request_step=step,
                adapter_input_outside_count=conversion.input_outside_count,
                adapter_output_saturation_count=conversion.output_saturation_count,
                adapter_input_outside_by_joint=conversion.input_outside_range,
                adapter_output_saturation_by_joint=conversion.output_saturated,
                adapter_input_clip_abs_by_joint=clip_abs,
            )
        )

    chunk_arr = np.asarray([item.motor_action for item in queued], dtype=np.float64)
    mujoco_arr = np.asarray([vector_dict(item.mujoco_action) for item in queued], dtype=np.float64)
    chunk_total_s = time.perf_counter() - chunk_t0
    return queued, {
        "chunk_id": chunk_id,
        "request_step": step,
        "queued_actions": len(queued),
        "measurement_mode": "deploy",
        "measured_mode": "deploy",
        "executed_route": "hybrid_npu",
        "baseline_route": None,
        "observation": obs["observation_meta"],
        "timing": {
            "render_s": obs["observation_meta"]["render_elapsed_s"],
            "preprocess_s": obs["preprocess_s"],
            "layer1_extract_s": layer1_extract_s,
            "hybrid_route_s": hybrid_route_s,
            "route_s": hybrid_route_s,
            "projector_s": projector_s,
            "hybrid_action_s": hybrid_action_s,
            "action_s": hybrid_action_s,
            "postprocess_s": postprocess_s,
            "chunk_total_s": chunk_total_s,
        },
        "processed_tensor_summary": {
            key: tensor_summary(value)
            for key, value in obs["processed"].items()
            if key in processed_keys
        },
        "feature_records": feature_records,
        "action_injection": action_injection,
        "side_branches": {
            "exact_reference_executed": False,
            "pure_gpu_route_executed": False,
            "raw_action_executed": False,
            "exact_action_executed": False,
            "pure_gpu_action_executed": False,
            "projected_token_capture_executed": False,
        },
        "copy_accounting": {
            "entries": copy_entries,
            "summary": summarize_copy_entries(copy_entries),
            "scope": "instrumented logical deploy-path boundaries including external Python/Torch/NumPy handoffs and runtime-visible HIP/DD boundaries; not a whole-system memory-traffic counter",
        },
        "motor_action": {
            "shape": list(chunk_arr.shape),
            "finite": bool(np.isfinite(chunk_arr).all()),
            "min": float(np.min(chunk_arr)) if chunk_arr.size else 0.0,
            "max": float(np.max(chunk_arr)) if chunk_arr.size else 0.0,
            "mean": float(np.mean(chunk_arr)) if chunk_arr.size else 0.0,
            "first": chunk_arr[0].tolist() if len(chunk_arr) else [],
            "last": chunk_arr[-1].tolist() if len(chunk_arr) else [],
        },
        "mujoco_action": {
            "shape": list(mujoco_arr.shape),
            "finite": bool(np.isfinite(mujoco_arr).all()),
            "min": float(np.min(mujoco_arr)) if mujoco_arr.size else 0.0,
            "max": float(np.max(mujoco_arr)) if mujoco_arr.size else 0.0,
            "mean": float(np.mean(mujoco_arr)) if mujoco_arr.size else 0.0,
            "first": mujoco_arr[0].tolist() if len(mujoco_arr) else [],
            "last": mujoco_arr[-1].tolist() if len(mujoco_arr) else [],
        },
        "adapter_input_outside_count": stat(input_outside_counts),
        "adapter_output_saturation_count": stat(output_saturation_counts),
        "adapter_input_outside_by_joint": input_outside_by_joint,
        "adapter_output_saturation_by_joint": output_saturation_by_joint,
        "adapter_input_clip_abs_sum_by_joint": input_clip_abs_sum_by_joint,
        "adapter_input_clip_abs_max_by_joint": input_clip_abs_max_by_joint,
    }


def request_multichunk_action(
    *,
    step: int,
    chunk_id: int,
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    policy_bundle: dict[str, Any],
    runtime: WarmSO101SiglipRuntime,
    args: argparse.Namespace,
) -> tuple[list[QueueAction], dict[str, Any]]:
    if args.measurement_mode == "deploy":
        return request_deploy_action(
            step=step,
            chunk_id=chunk_id,
            env=env,
            adapter=adapter,
            policy_bundle=policy_bundle,
            runtime=runtime,
            args=args,
        )

    chunk_t0 = time.perf_counter()
    torch = policy_bundle["torch"]
    cfg = policy_bundle["cfg"]
    preprocessor = policy_bundle["preprocessor"]
    postprocessor = policy_bundle["postprocessor"]
    policy = policy_bundle["policy"]
    projector = policy.model.paligemma_with_expert.paligemma.model.multi_modal_projector
    projector_dtype = next(projector.parameters()).dtype
    image_feature_order = [key for key in cfg.image_features if key in cfg.input_features]

    observation, obs_meta = make_candidate_observation(
        env,
        adapter,
        width=args.render_width,
        height=args.render_height,
        task=args.task,
        top_camera=args.top_camera,
        wrist_camera=args.wrist_camera,
    )
    preprocess_t0 = time.perf_counter()
    processed = preprocessor(observation)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    preprocess_s = time.perf_counter() - preprocess_t0
    images, img_masks = policy._preprocess_images(processed)  # noqa: SLF001
    tokens = processed["observation.language.tokens"]
    masks = processed["observation.language.attention_mask"]

    if args.noise == "zeros":
        noise = torch.zeros((1, cfg.chunk_size, cfg.max_action_dim), dtype=torch.float32, device=args.device)
    else:
        set_torch_seed(torch, args.noise_seed + chunk_id)
        noise = policy.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), args.device)

    exact_overrides: dict[int, Any] = {}
    hybrid_overrides: dict[int, Any] = {}
    pure_gpu_overrides: dict[int, Any] = {}
    exact_refs: dict[str, dict[str, Any]] = {}

    exact_t0 = time.perf_counter()
    for image_idx, feature_key in enumerate(image_feature_order):
        exact = export_image_reference(torch=torch, policy=policy, image=images[image_idx])
        exact_refs[feature_key] = {
            "image_idx": image_idx,
            "layer1": to_numpy_f32(exact["layer1_output_hybrid"]),
            "siglip": to_numpy_f32(exact["siglip_output"]),
            "projected": to_numpy_f32(exact["projected_output"]),
        }
        exact_overrides[image_idx] = exact["projected_output"].detach()
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    exact_vision_export_s = time.perf_counter() - exact_t0

    hybrid_siglips: dict[str, np.ndarray] = {}
    hybrid_records: dict[str, dict[str, Any]] = {}
    hybrid_t0 = time.perf_counter()
    for feature_key in image_feature_order:
        ref = exact_refs[feature_key]
        hybrid_siglip, hybrid_record = runtime.run_hybrid(ref["layer1"], exact_siglip=ref["siglip"])
        hybrid_siglips[feature_key] = hybrid_siglip
        hybrid_records[feature_key] = hybrid_record
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    hybrid_route_s = time.perf_counter() - hybrid_t0

    pure_siglips: dict[str, np.ndarray] = {}
    pure_records: dict[str, dict[str, Any]] = {}
    pure_t0 = time.perf_counter()
    for feature_key in image_feature_order:
        ref = exact_refs[feature_key]
        pure_siglip, pure_record = runtime.run_pure_gpu(ref["layer1"], exact_siglip=ref["siglip"])
        pure_siglips[feature_key] = pure_siglip
        pure_records[feature_key] = pure_record
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    pure_gpu_route_s = time.perf_counter() - pure_t0

    feature_checks: dict[str, Any] = {}
    projector_t0 = time.perf_counter()
    with torch.inference_mode():
        for feature_key in image_feature_order:
            image_idx = int(exact_refs[feature_key]["image_idx"])
            hybrid_projected = projector(torch.as_tensor(hybrid_siglips[feature_key], device=args.device, dtype=projector_dtype)).detach()
            pure_projected = projector(torch.as_tensor(pure_siglips[feature_key], device=args.device, dtype=projector_dtype)).detach()
            hybrid_overrides[image_idx] = hybrid_projected
            pure_gpu_overrides[image_idx] = pure_projected
            hybrid_projected_np = to_numpy_f32(hybrid_projected)
            pure_projected_np = to_numpy_f32(pure_projected)
            exact_projected_np = exact_refs[feature_key]["projected"]
            feature_checks[feature_key] = {
                "exact_siglip_summary": np_stats(exact_refs[feature_key]["siglip"]),
                "hybrid_siglip_summary": np_stats(hybrid_siglips[feature_key]),
                "pure_gpu_siglip_summary": np_stats(pure_siglips[feature_key]),
                "hybrid_siglip_vs_exact": compare_arrays(hybrid_siglips[feature_key], exact_refs[feature_key]["siglip"]),
                "pure_gpu_siglip_vs_exact": compare_arrays(pure_siglips[feature_key], exact_refs[feature_key]["siglip"]),
                "hybrid_siglip_vs_pure_gpu": compare_arrays(hybrid_siglips[feature_key], pure_siglips[feature_key]),
                "hybrid_projected_vs_exact": compare_arrays(hybrid_projected_np, exact_projected_np),
                "pure_gpu_projected_vs_exact": compare_arrays(pure_projected_np, exact_projected_np),
                "hybrid_projected_vs_pure_gpu": compare_arrays(hybrid_projected_np, pure_projected_np),
                "hybrid_runtime": hybrid_records[feature_key],
                "pure_gpu_runtime": pure_records[feature_key],
                "hybrid_steps_ms": route_steps_ms(hybrid_records[feature_key]),
                "pure_gpu_steps_ms": route_steps_ms(pure_records[feature_key]),
            }
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    projector_s = time.perf_counter() - projector_t0

    action_t0 = time.perf_counter()
    raw_action, raw_projected, raw_action_s = action_chunk(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        overrides=None,
    )
    exact_action, exact_projected_capture, exact_action_s = action_chunk(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        overrides=exact_overrides,
    )
    hybrid_action, hybrid_projected_capture, hybrid_action_s = action_chunk(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        overrides=hybrid_overrides,
    )
    pure_gpu_action, pure_projected_capture, pure_gpu_action_s = action_chunk(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        overrides=pure_gpu_overrides,
    )
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    action_total_s = time.perf_counter() - action_t0

    post_t0 = time.perf_counter()
    hybrid_motor_tensor = postprocessor(torch.as_tensor(hybrid_action, device=args.device))
    pure_motor_tensor = postprocessor(torch.as_tensor(pure_gpu_action, device=args.device))
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    postprocess_s = time.perf_counter() - post_t0
    motor_actions = hybrid_motor_tensor.detach().cpu().float().numpy()[0]
    pure_motor_actions = pure_motor_tensor.detach().cpu().float().numpy()[0]

    queued: list[QueueAction] = []
    input_outside_counts: list[float] = []
    output_saturation_counts: list[float] = []
    input_outside_by_joint = zero_joint_counts()
    output_saturation_by_joint = zero_joint_counts()
    input_clip_abs_sum_by_joint = zero_joint_values()
    input_clip_abs_max_by_joint = zero_joint_values()
    for action_index, motor_action in enumerate(motor_actions[: args.n_action_steps]):
        conversion = adapter.motor_action_to_mujoco(motor_action.tolist())
        clip_abs = {joint: abs(conversion.input[joint] - conversion.clipped_input[joint]) for joint in JOINT_NAMES}
        input_outside_counts.append(float(conversion.input_outside_count))
        output_saturation_counts.append(float(conversion.output_saturation_count))
        add_joint_bool_counts(input_outside_by_joint, conversion.input_outside_range)
        add_joint_bool_counts(output_saturation_by_joint, conversion.output_saturated)
        add_joint_float_values(input_clip_abs_sum_by_joint, clip_abs)
        for joint in JOINT_NAMES:
            input_clip_abs_max_by_joint[joint] = max(input_clip_abs_max_by_joint[joint], clip_abs[joint])
        queued.append(
            QueueAction(
                motor_action=[float(value) for value in motor_action.tolist()],
                mujoco_action=conversion.output_clamped,
                chunk_id=chunk_id,
                action_index=action_index,
                request_step=step,
                adapter_input_outside_count=conversion.input_outside_count,
                adapter_output_saturation_count=conversion.output_saturation_count,
                adapter_input_outside_by_joint=conversion.input_outside_range,
                adapter_output_saturation_by_joint=conversion.output_saturated,
                adapter_input_clip_abs_by_joint=clip_abs,
            )
        )

    for image_idx, feature_key in enumerate(image_feature_order):
        feature_checks[feature_key]["exact_projected_injected_vs_raw"] = compare_arrays(exact_projected_capture[image_idx], raw_projected[image_idx])
        feature_checks[feature_key]["hybrid_projected_injected_vs_precomputed"] = compare_arrays(
            hybrid_projected_capture[image_idx],
            to_numpy_f32(hybrid_overrides[image_idx]),
        )
        feature_checks[feature_key]["pure_gpu_projected_injected_vs_precomputed"] = compare_arrays(
            pure_projected_capture[image_idx],
            to_numpy_f32(pure_gpu_overrides[image_idx]),
        )

    chunk_arr = np.asarray([item.motor_action for item in queued], dtype=np.float64)
    mujoco_arr = np.asarray([vector_dict(item.mujoco_action) for item in queued], dtype=np.float64)
    hybrid_motor = motor_actions[None, ...].astype(np.float32)
    pure_motor = pure_motor_actions[None, ...].astype(np.float32)
    chunk_total_s = time.perf_counter() - chunk_t0

    return queued, {
        "chunk_id": chunk_id,
        "request_step": step,
        "queued_actions": len(queued),
        "measurement_mode": "verify",
        "measured_mode": "verify",
        "executed_route": "hybrid_npu",
        "baseline_route": "pure_gpu",
        "observation": obs_meta,
        "timing": {
            "render_s": obs_meta["render_elapsed_s"],
            "preprocess_s": preprocess_s,
            "exact_vision_export_s": exact_vision_export_s,
            "hybrid_route_s": hybrid_route_s,
            "pure_gpu_route_s": pure_gpu_route_s,
            "projector_s": projector_s,
            "raw_action_s": raw_action_s,
            "exact_action_s": exact_action_s,
            "hybrid_action_s": hybrid_action_s,
            "pure_gpu_action_s": pure_gpu_action_s,
            "action_total_s": action_total_s,
            "postprocess_s": postprocess_s,
            "chunk_total_s": chunk_total_s,
        },
        "processed_tensor_summary": {
            key: tensor_summary(value)
            for key, value in processed.items()
            if key
            in {
                "observation.images.top",
                "observation.images.wrist",
                "observation.state",
                "observation.language.tokens",
                "observation.language.attention_mask",
            }
        },
        "feature_checks": feature_checks,
        "side_branches": {
            "exact_reference_executed": True,
            "pure_gpu_route_executed": True,
            "raw_action_executed": True,
            "exact_action_executed": True,
            "pure_gpu_action_executed": True,
            "projected_token_capture_executed": True,
        },
        "action_exact_vs_raw": compare_arrays(exact_action, raw_action),
        "action_hybrid_vs_raw": compare_arrays(hybrid_action, raw_action),
        "action_pure_gpu_vs_raw": compare_arrays(pure_gpu_action, raw_action),
        "action_hybrid_vs_pure_gpu": compare_arrays(hybrid_action, pure_gpu_action),
        "motor_hybrid_vs_pure_gpu": compare_arrays(hybrid_motor, pure_motor),
        "motor_action": {
            "shape": list(chunk_arr.shape),
            "finite": bool(np.isfinite(chunk_arr).all()),
            "min": float(np.min(chunk_arr)) if chunk_arr.size else 0.0,
            "max": float(np.max(chunk_arr)) if chunk_arr.size else 0.0,
            "mean": float(np.mean(chunk_arr)) if chunk_arr.size else 0.0,
            "first": chunk_arr[0].tolist() if len(chunk_arr) else [],
            "last": chunk_arr[-1].tolist() if len(chunk_arr) else [],
        },
        "mujoco_action": {
            "shape": list(mujoco_arr.shape),
            "finite": bool(np.isfinite(mujoco_arr).all()),
            "min": float(np.min(mujoco_arr)) if mujoco_arr.size else 0.0,
            "max": float(np.max(mujoco_arr)) if mujoco_arr.size else 0.0,
            "mean": float(np.mean(mujoco_arr)) if mujoco_arr.size else 0.0,
            "first": mujoco_arr[0].tolist() if len(mujoco_arr) else [],
            "last": mujoco_arr[-1].tolist() if len(mujoco_arr) else [],
        },
        "adapter_input_outside_count": stat(input_outside_counts),
        "adapter_output_saturation_count": stat(output_saturation_counts),
        "adapter_input_outside_by_joint": input_outside_by_joint,
        "adapter_output_saturation_by_joint": output_saturation_by_joint,
        "adapter_input_clip_abs_sum_by_joint": input_clip_abs_sum_by_joint,
        "adapter_input_clip_abs_max_by_joint": input_clip_abs_max_by_joint,
    }


def summarize_chunk_timings(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    preferred_keys = [
        "render_s",
        "preprocess_s",
        "layer1_extract_s",
        "exact_vision_export_s",
        "route_s",
        "hybrid_route_s",
        "pure_gpu_route_s",
        "projector_s",
        "action_s",
        "raw_action_s",
        "exact_action_s",
        "hybrid_action_s",
        "pure_gpu_action_s",
        "action_total_s",
        "postprocess_s",
        "chunk_total_s",
    ]
    present = {key for chunk in chunks for key in chunk.get("timing", {})}
    keys = [key for key in preferred_keys if key in present]
    keys += sorted(present - set(keys))
    return {key: stat([float(chunk["timing"][key]) for chunk in chunks if key in chunk.get("timing", {})]) for key in keys}


def summarize_feature_routes(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for chunk in chunks:
        feature_map = chunk.get("feature_checks") or chunk.get("feature_records") or {}
        for feature_key, checks in feature_map.items():
            out.setdefault(feature_key, {})
            for key, value in checks.items():
                if key.endswith("_steps_ms") or key == "route_steps_ms":
                    out[feature_key].setdefault(key, []).append(float(value))
            comparison_keys = {
                "hybrid_siglip_vs_exact": "hybrid_siglip_rel_l2",
                "pure_gpu_siglip_vs_exact": "pure_gpu_siglip_rel_l2",
                "hybrid_projected_vs_exact": "hybrid_projected_rel_l2",
                "pure_gpu_projected_vs_exact": "pure_gpu_projected_rel_l2",
                "hybrid_siglip_vs_pure_gpu": "hybrid_siglip_vs_pure_gpu_rel_l2",
                "hybrid_projected_vs_pure_gpu": "hybrid_projected_vs_pure_gpu_rel_l2",
            }
            for source_key, metric_key in comparison_keys.items():
                if source_key in checks and "relative_l2" in checks[source_key]:
                    out[feature_key].setdefault(metric_key, []).append(float(checks[source_key]["relative_l2"]))
    return {feature_key: {metric: stat(values) for metric, values in metrics.items()} for feature_key, metrics in out.items()}


def run_route_warmup_requests(
    *,
    args: argparse.Namespace,
    policy_bundle: dict[str, Any],
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    runtime: WarmSO101SiglipRuntime,
    action_candidate_patch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requested = int(args.route_warmup_requests)
    summary: dict[str, Any] = {
        "requested": requested,
        "completed": 0,
        "enabled": requested > 0,
        "excluded_from_rollout_timing": True,
        "candidate_capture_phase_set_count": 0,
        "wall_s": 0.0,
        "request_wall_s": stat([]),
        "chunk_timing_summary": {},
        "feature_route_summary": {},
        "copy_accounting_summary": {},
        "side_branch_summary": {},
        "chunks": [],
    }
    if requested <= 0:
        return summary

    summary["candidate_capture_phase_set_count"] = set_action_candidate_capture_phase(
        action_candidate_patch,
        "route_warmup",
    )
    request_wall_times: list[float] = []
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for warmup_idx in range(requested):
        request_t0 = time.perf_counter()
        _, record = request_multichunk_action(
            step=-(requested - warmup_idx),
            chunk_id=-(requested - warmup_idx),
            env=env,
            adapter=adapter,
            policy_bundle=policy_bundle,
            runtime=runtime,
            args=args,
        )
        request_wall_times.append(time.perf_counter() - request_t0)
        record["warmup"] = True
        record["measurement_scope"] = "route_warmup"
        records.append(record)
    summary.update(
        {
            "completed": len(records),
            "wall_s": time.perf_counter() - started,
            "request_wall_s": stat(request_wall_times),
            "chunk_timing_summary": summarize_chunk_timings(records),
            "feature_route_summary": summarize_feature_routes(records),
            "copy_accounting_summary": summarize_chunk_copy_accounting(records),
            "side_branch_summary": summarize_side_branches(records),
            "chunks": records,
        }
    )
    return summary


def run_rollout(args: argparse.Namespace) -> dict[str, Any]:
    policy_bundle = load_policy_bundle(args)
    torch = policy_bundle["torch"]
    policy = policy_bundle["policy"]
    action_runtime_patch = apply_action_cache_keyword_mode(policy, args.action_cache_keyword_mode)
    action_runtime_summary = action_cache_keyword_mode_summary(action_runtime_patch)
    action_candidate_patch, restore_action_candidate = apply_action_runtime_candidate(args, torch, policy)
    try:
        return _run_rollout_with_action_runtime(
            args=args,
            policy_bundle=policy_bundle,
            action_runtime_summary=action_runtime_summary,
            action_candidate_patch=action_candidate_patch,
        )
    finally:
        restore_action_candidate()
        restore_action_cache_keyword_mode(action_runtime_patch)


def _run_rollout_with_action_runtime(
    *,
    args: argparse.Namespace,
    policy_bundle: dict[str, Any],
    action_runtime_summary: dict[str, Any],
    action_candidate_patch: dict[str, Any],
) -> dict[str, Any]:
    adapter_selftest = run_self_test()
    cfg = policy_bundle["cfg"]
    torch = policy_bundle["torch"]
    adapter = SO101MotorMuJoCoAdapter(action_motor_range=action_motor_range_preset(args.adapter_preset))
    env = SO101MuJoCoEnv(
        scene_path=args.scene,
        control_dt=args.sim_steps_per_control * 0.002,
        apply_wrist_roll_offset=False,
    )
    reset_t0 = time.perf_counter()
    initial_obs = env.reset(seed=args.seed, settle_steps=args.settle_steps)
    reset_elapsed_s = time.perf_counter() - reset_t0
    initial_cubes = {name: initial_obs["cubes"][name]["xyz"] for name in CUBE_NAMES}
    action_runtime_prewarm = prewarm_action_runtime(
        args=args,
        policy_bundle=policy_bundle,
        env=env,
        adapter=adapter,
        action_candidate_patch=action_candidate_patch,
    )
    action_runtime_measured_phase_set_count = 0

    queue: list[QueueAction] = []
    chunk_records: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    history_tail: list[dict[str, Any]] = []
    queue_lengths: list[float] = []
    action_ages: list[float] = []
    action_jump_l2: list[float] = []
    action_jump_max_abs: list[float] = []
    joint_delta_max: list[float] = []
    contact_counts: list[float] = []
    cube_displacements_step: list[float] = []
    sim_step_times: list[float] = []
    control_step_times: list[float] = []
    request_wall_times: list[float] = []
    env_saturation_total = 0
    adapter_input_outside_total = 0
    adapter_output_saturation_total = 0
    adapter_input_outside_by_joint_total = zero_joint_counts()
    adapter_output_saturation_by_joint_total = zero_joint_counts()
    adapter_input_clip_abs_sum_by_joint_total = zero_joint_values()
    adapter_input_clip_abs_max_by_joint_total = zero_joint_values()
    starvation_count = 0
    previous_action: QueueAction | None = None
    next_chunk_id = 0

    power = PowerSampler(args.rocm_smi, args.power_sample_interval)
    with layer16_fc2_backend_scope(args) as (fc2_backend_by_layer, fc2_backend_summary):
        with WarmSO101SiglipRuntime(
            checkpoint=args.runner_checkpoint,
            post_layernorm_weights=args.post_layernorm_weights,
            dd_prefix=args.dd_prefix,
            lib_path=args.lib,
            fc2_backend_by_layer=fc2_backend_by_layer,
        ) as runtime:
            runtime_setup = runtime.setup_summary()
            runtime_setup["fc2_backend"] = fc2_backend_summary
            runtime_setup["fc2_backend_prewarm"] = run_fc2_backend_prewarm(fc2_backend_by_layer, args)
            route_warmup = run_route_warmup_requests(
                args=args,
                policy_bundle=policy_bundle,
                env=env,
                adapter=adapter,
                runtime=runtime,
                action_candidate_patch=action_candidate_patch,
            )
            action_runtime_measured_phase_set_count = set_action_candidate_capture_phase(action_candidate_patch, "measured")
            rollout_t0 = time.perf_counter()
            power.start()
            try:
                for step in range(args.control_steps):
                    step_t0 = time.perf_counter()
                    request_started = False
                    request_wall_s = 0.0
                    if len(queue) <= args.refresh_threshold:
                        request_t0 = time.perf_counter()
                        requested, record = request_multichunk_action(
                            step=step,
                            chunk_id=next_chunk_id,
                            env=env,
                            adapter=adapter,
                            policy_bundle=policy_bundle,
                            runtime=runtime,
                            args=args,
                        )
                        request_wall_s = time.perf_counter() - request_t0
                        request_wall_times.append(request_wall_s)
                        queue.extend(requested)
                        chunk_records.append(record)
                        next_chunk_id += 1
                        request_started = True

                    if not queue:
                        starvation_count += 1
                        control_step_times.append(time.perf_counter() - step_t0)
                        continue

                    item = queue.pop(0)
                    action_ages.append(float(step - item.request_step))
                    adapter_input_outside_total += item.adapter_input_outside_count
                    adapter_output_saturation_total += item.adapter_output_saturation_count
                    add_joint_bool_counts(adapter_input_outside_by_joint_total, item.adapter_input_outside_by_joint)
                    add_joint_bool_counts(adapter_output_saturation_by_joint_total, item.adapter_output_saturation_by_joint)
                    add_joint_float_values(adapter_input_clip_abs_sum_by_joint_total, item.adapter_input_clip_abs_by_joint)
                    for joint in JOINT_NAMES:
                        adapter_input_clip_abs_max_by_joint_total[joint] = max(
                            adapter_input_clip_abs_max_by_joint_total[joint],
                            item.adapter_input_clip_abs_by_joint[joint],
                        )

                    if previous_action is not None:
                        diff = np.abs(vector_dict(item.mujoco_action) - vector_dict(previous_action.mujoco_action))
                        action_jump_l2.append(float(np.linalg.norm(diff)))
                        action_jump_max_abs.append(float(np.max(diff)))

                    sim_t0 = time.perf_counter()
                    _, metrics = env.step(item.mujoco_action, nsteps=args.sim_steps_per_control)
                    sim_step_s = time.perf_counter() - sim_t0
                    sim_step_times.append(sim_step_s)
                    queue_lengths.append(float(len(queue)))
                    joint_delta_max.append(float(metrics["joint_delta_abs"]["max"]))
                    contact_counts.append(float(metrics["contacts"]["count"]))
                    cube_displacements_step.append(float(max(metrics["cube_displacement"].values())))
                    env_saturation_total += int(metrics["action"]["saturation_count"])

                    control_step_s = time.perf_counter() - step_t0
                    control_step_times.append(control_step_s)
                    step_record = {
                        "step": step,
                        "request_started": request_started,
                        "request_wall_s": request_wall_s,
                        "control_step_wall_s": control_step_s,
                        "sim_step_s": sim_step_s,
                        "queue_len_after_pop": len(queue),
                        "chunk_id": item.chunk_id,
                        "action_index": item.action_index,
                        "action_age": int(step - item.request_step),
                        "adapter_input_outside_count": item.adapter_input_outside_count,
                        "adapter_output_saturation_count": item.adapter_output_saturation_count,
                        "env_saturation_count": metrics["action"]["saturation_count"],
                        "joint_delta_max": metrics["joint_delta_abs"]["max"],
                        "contact_count": metrics["contacts"]["count"],
                        "cube_contact_counts": metrics["contacts"]["cube_contact_counts"],
                    }
                    step_records.append(step_record)
                    if step >= args.control_steps - args.history_tail:
                        history_tail.append(step_record)
                    previous_action = item
            finally:
                power.stop()
            rollout_elapsed_s = time.perf_counter() - rollout_t0

    final_obs = env.observe()
    final_images = env.render_observation(cameras=tuple(dict.fromkeys((args.top_camera, args.wrist_camera))), width=args.render_width, height=args.render_height)
    model_summary = env.model_summary()
    env.close()

    final_cube_displacement_from_reset = {}
    for name in CUBE_NAMES:
        before_xyz = np.asarray(initial_cubes[name], dtype=np.float64)
        after_xyz = np.asarray(final_obs["cubes"][name]["xyz"], dtype=np.float64)
        final_cube_displacement_from_reset[name] = float(np.linalg.norm(after_xyz - before_xyz))

    action_finite = all(chunk["motor_action"]["finite"] and chunk["mujoco_action"]["finite"] for chunk in chunk_records)
    result = {
        "local_dir": str(args.local_dir),
        "model_weight_path": str(args.local_dir / LARGE_WEIGHT_FILE),
        "config": {
            "type": cfg.type,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "chunk_size": int(cfg.chunk_size),
            "n_action_steps": int(cfg.n_action_steps),
            "num_inference_steps": int(cfg.num_inference_steps),
            "state_shape": list(cfg.input_features["observation.state"].shape),
            "action_shape": list(cfg.output_features["action"].shape),
            "image_feature_order": [key for key in cfg.image_features if key in cfg.input_features],
            "measurement_mode": args.measurement_mode,
            "action_cache_keyword_mode": args.action_cache_keyword_mode,
            "action_runtime_candidate": args.action_runtime_candidate,
            "action_runtime_prewarm_requests": args.action_runtime_prewarm_requests,
            "route_warmup_requests": args.route_warmup_requests,
            "deploy_default_candidate_policy": args.deploy_default_candidate_policy,
            "deploy_default_candidate_policy_resolved": args.deploy_default_candidate_policy_resolved,
            "siglip_fc2_backend": args.siglip_fc2_backend,
            "siglip_fc2_backend_xrt_schedule_mode": args.siglip_fc2_backend_xrt_schedule_mode,
            "siglip_fc2_backend_prewarm_iters": args.siglip_fc2_backend_prewarm_iters,
            "siglip_fc2_backend_prewarm_route_npz": str(args.siglip_fc2_backend_prewarm_route_npz),
        },
        "policy_load": policy_bundle["policy_load"],
        "cuda_memory": cuda_memory_summary(torch),
        "action_runtime": action_runtime_summary,
        "action_runtime_candidate": action_candidate_patch,
        "action_runtime_prewarm": action_runtime_prewarm,
        "action_runtime_measured_phase_set_count": action_runtime_measured_phase_set_count,
        "route_warmup": route_warmup,
        "adapter_selftest": adapter_selftest["checks"],
        "adapter_contract": adapter.contract(),
        "runtime_setup": runtime_setup,
        "correctness_reference": g110_artifact_summary(args),
        "power_counter_availability": probe_power_counter_availability(),
        "env": {
            "model_summary": model_summary,
            "initial_observation": initial_obs,
            "reset_elapsed_s": reset_elapsed_s,
            "apply_wrist_roll_offset": False,
        },
        "rollout": {
            "task": args.task,
            "seed": args.seed,
            "control_steps": args.control_steps,
            "sim_steps_per_control": args.sim_steps_per_control,
            "fixed_control_hz": float(1.0 / (args.sim_steps_per_control * 0.002)),
            "settle_steps": args.settle_steps,
            "render_size_hw": [args.render_height, args.render_width],
            "camera_mapping": {
                "observation.images.top": args.top_camera,
                "observation.images.wrist": args.wrist_camera,
            },
            "refresh_threshold": args.refresh_threshold,
            "n_action_steps_enqueued_per_request": args.n_action_steps,
            "adapter_preset": args.adapter_preset,
            "measurement_mode": args.measurement_mode,
            "measured_mode": args.measurement_mode,
            "executed_route": "hybrid_npu",
            "baseline_route": "pure_gpu" if args.measurement_mode == "verify" else None,
            "model_request_count": len(chunk_records),
            "chunks": chunk_records,
            "chunk_timing_summary": summarize_chunk_timings(chunk_records),
            "feature_route_summary": summarize_feature_routes(chunk_records),
            "side_branch_summary": summarize_side_branches(chunk_records),
            "copy_accounting_summary": summarize_chunk_copy_accounting(chunk_records),
            "steps": step_records,
            "rollout_elapsed_s": rollout_elapsed_s,
            "request_wall_s": stat(request_wall_times),
            "control_step_wall_s": stat(control_step_times),
            "queue_len": stat(queue_lengths),
            "queue_len_final": int(len(queue)),
            "starvation_count": starvation_count,
            "action_age": stat(action_ages),
            "action_jump_l2": stat(action_jump_l2),
            "action_jump_max_abs": stat(action_jump_max_abs),
            "joint_delta_max": stat(joint_delta_max),
            "contact_count": stat(contact_counts),
            "cube_displacement_step_max": stat(cube_displacements_step),
            "cube_displacement_from_reset": final_cube_displacement_from_reset,
            "sim_step_s": stat(sim_step_times),
            "adapter_input_outside_total": int(adapter_input_outside_total),
            "adapter_output_saturation_total": int(adapter_output_saturation_total),
            "adapter_input_outside_by_joint_total": adapter_input_outside_by_joint_total,
            "adapter_output_saturation_by_joint_total": adapter_output_saturation_by_joint_total,
            "adapter_input_clip_abs_sum_by_joint_total": adapter_input_clip_abs_sum_by_joint_total,
            "adapter_input_clip_abs_max_by_joint_total": adapter_input_clip_abs_max_by_joint_total,
            "env_saturation_total": int(env_saturation_total),
            "final_observation": final_obs,
            "final_image_stats": {
                camera: {
                    "shape": list(image.shape),
                    "dtype": str(image.dtype),
                    "sum": int(image.sum()),
                    "nonzero_ratio": float(np.count_nonzero(image) / image.size),
                    "mean": float(np.mean(image)),
                }
                for camera, image in final_images.items()
            },
            "history_tail": history_tail,
            "action_values_finite": bool(action_finite),
            "power": power.summary(),
        },
    }
    return result


def max_action_abs(chunks: list[dict[str, Any]], key: str) -> float | None:
    values = [float(chunk[key]["max_abs"]) for chunk in chunks if key in chunk]
    if not values:
        return None
    return max(values)


def all_g110_artifacts_present(reference: dict[str, Any]) -> bool:
    return all(bool(entry["exists"]) for entry in reference.values())


def render_markdown(report: dict[str, Any]) -> str:
    measurement_mode = report.get("run_args", {}).get("measurement_mode", "verify")
    lines = [
        f"# SO101 Warm Multi-Chunk Hybrid/NPU Action Loop ({measurement_mode})",
        "",
        f"Generated: `{report['generated_at_utc']}` on `{report['host']}`",
        "",
        "## Result",
        "",
    ]
    for key, value in report["checks"].items():
        lines.append(f"- {key}: `{value}`")
    if "error" in report:
        lines += [
            "",
            "## Error",
            "",
            f"- type: `{report['error'].get('type')}`",
            f"- message: `{report['error'].get('message')}`",
            "",
            "```text",
            "\n".join(report["error"].get("traceback", [])[-100:]),
            "```",
        ]
        return "\n".join(lines)

    rollout = report["rollout_result"]["rollout"]
    setup = report["rollout_result"]["runtime_setup"]
    action_runtime = report["rollout_result"]["action_runtime"]
    action_runtime_candidate = report["rollout_result"]["action_runtime_candidate"]
    action_runtime_prewarm = report["rollout_result"].get("action_runtime_prewarm", {})
    route_warmup = report["rollout_result"].get("route_warmup", {})
    lines += [
        "",
        "## Action Runtime",
        "",
        f"- cache keyword mode: `{action_runtime['cache_keyword_mode']}`",
        f"- temporary patch applied: `{action_runtime['temporary_patch_applied']}`",
        f"- patched layer count: `{action_runtime['patched_layer_count']}`",
        f"- runtime candidate: `{action_runtime_candidate}`",
        f"- prewarm: `{action_runtime_prewarm}`",
        f"- deploy default candidate policy: `{report.get('run_args', {}).get('deploy_default_candidate_policy_resolved')}`",
        "",
        "## Route Warmup",
        "",
        f"- requested: `{route_warmup.get('requested')}`",
        f"- completed: `{route_warmup.get('completed')}`",
        f"- excluded from rollout timing: `{route_warmup.get('excluded_from_rollout_timing')}`",
        f"- wall s: `{route_warmup.get('wall_s')}`",
        f"- request wall s: `{route_warmup.get('request_wall_s')}`",
        f"- chunk timing summary: `{route_warmup.get('chunk_timing_summary')}`",
        "",
        "## Warm Runtime",
        "",
        f"- init wall ms: `{setup['init_wall_ms']}`",
        f"- DD session wall ms: `{setup['dd_session_wall_ms']}`",
        f"- cached linear entries: `{setup['linear_cache_entries']}`",
        f"- fc2 backend layers: `{setup.get('fc2_backend_layers')}`",
        f"- fc2 backend: `{setup.get('fc2_backend')}`",
        f"- fc2 backend prewarm: `{setup.get('fc2_backend_prewarm')}`",
        "",
        "## Multi-Chunk Loop",
        "",
        f"- measurement mode: `{rollout.get('measurement_mode')}`",
        f"- executed route: `{rollout['executed_route']}`",
        f"- baseline route: `{rollout['baseline_route']}`",
        f"- control steps: `{rollout['control_steps']}`",
        f"- model requests: `{rollout['model_request_count']}`",
        f"- rollout elapsed s: `{rollout['rollout_elapsed_s']}`",
        f"- starvation count: `{rollout['starvation_count']}`",
        f"- adapter input outside total: `{rollout['adapter_input_outside_total']}`",
        f"- env saturation total: `{rollout['env_saturation_total']}`",
        "",
        "## Chunk Timing Summary",
        "",
    ]
    for key, value in rollout["chunk_timing_summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines += [
        "",
        "## Side Branch Summary",
        "",
    ]
    for key, value in rollout.get("side_branch_summary", {}).items():
        lines.append(f"- {key}: `{value}`")
    copy_summary = rollout.get("copy_accounting_summary") or {}
    lines += [
        "",
        "## Copy Accounting",
        "",
        f"- entry count: `{copy_summary.get('entry_count')}`",
        f"- copy count: `{copy_summary.get('copy_count')}`",
        f"- total MiB: `{copy_summary.get('total_mib')}`",
        "",
        "Scope: instrumented logical deploy-path boundaries, including runtime-visible HIP/DD boundary estimates; this is not a whole-system memory-traffic counter.",
        "",
        "| Direction | Count | MiB |",
        "|---|---:|---:|",
    ]
    for direction, row in sorted(
        (copy_summary.get("by_direction") or {}).items(),
        key=lambda item: int(item[1].get("bytes", 0)),
        reverse=True,
    ):
        mib = float(row.get("bytes", 0)) / float(1024 * 1024)
        lines.append(f"| {direction} | {int(row.get('count', 0))} | {mib:.6f} |")
    lines += [
        "",
        "## Feature Route Summary",
        "",
    ]
    for feature_key, summary in rollout["feature_route_summary"].items():
        lines.append(f"### {feature_key}")
        for metric, value in summary.items():
            lines.append(f"- {metric}: `{value}`")
    lines += [
        "",
        "## Action Drift",
        "",
        f"- max action hybrid-vs-raw max_abs: `{report['derived']['max_action_hybrid_vs_raw_abs']}`",
        f"- max action pure-GPU-vs-raw max_abs: `{report['derived']['max_action_pure_gpu_vs_raw_abs']}`",
        f"- max action hybrid-vs-pure-GPU max_abs: `{report['derived']['max_action_hybrid_vs_pure_gpu_abs']}`",
        "",
        "## Power",
        "",
        f"- measured-window GPU package proxy: `{rollout['power']['power_w']}`",
        f"- valid samples: `{rollout['power']['valid_samples']}`",
        "",
        "## Interpretation",
        "",
    ]
    if measurement_mode == "deploy":
        lines += [
            "This is a deployment-style single-path loop for the SO101 G47 hybrid/NPU route.",
            "The measured path uses hybrid/NPU tokens and does not execute pure-GPU, exact-reference, raw-action, or drift side branches.",
        ]
    else:
        lines += [
            "This is the production-style verify harness for the SO101 G47 hybrid/NPU route.",
            "The executed action queue uses hybrid/NPU tokens; pure GPU and exact/raw branches are kept in the same harness as correctness baselines.",
        ]
    lines += [
        "Power remains a rocm-smi GPU package proxy and does not measure NPU, CPU, DRAM, wall, or whole-system power.",
        "This is a runtime/action-loop benchmark only; it does not claim task success.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "host": os.uname().nodename,
        "runtime": runtime_probe(),
        "repo_id": args.repo_id,
        "run_args": vars(args),
    }
    try:
        g95 = json.loads(args.g95_json.read_text(encoding="utf-8"))
        rollout = run_rollout(args)
        chunks = rollout["rollout"]["chunks"]
        final_image_stats = rollout["rollout"]["final_image_stats"]
        final_images_nonblank = all(stats["sum"] > 0 for stats in final_image_stats.values())
        derived = {
            "max_action_hybrid_vs_raw_abs": max_action_abs(chunks, "action_hybrid_vs_raw"),
            "max_action_pure_gpu_vs_raw_abs": max_action_abs(chunks, "action_pure_gpu_vs_raw"),
            "max_action_hybrid_vs_pure_gpu_abs": max_action_abs(chunks, "action_hybrid_vs_pure_gpu"),
        }
        power = rollout["rollout"]["power"]
        side_summary = rollout["rollout"].get("side_branch_summary", {})
        copy_summary = rollout["rollout"].get("copy_accounting_summary", {})
        route_warmup = rollout.get("route_warmup", {})
        fc2_backend_setup = rollout["runtime_setup"].get("fc2_backend", {})
        fc2_backend_prewarm = rollout["runtime_setup"].get("fc2_backend_prewarm", {})
        fc2_backend_layers = rollout["runtime_setup"].get("fc2_backend_layers", [])
        fc2_backend_direction = (copy_summary.get("by_direction") or {}).get(
            "runtime_internal_fc2_backend_boundary",
            {},
        )
        fc2_backend_copy_bytes = int(fc2_backend_direction.get("bytes", 0))

        def side_branch_any(key: str) -> bool:
            return bool(side_summary.get(key, {}).get("any_true"))

        deploy_policy_requested = args.deploy_default_candidate_policy == DEPLOY_DEFAULT_CANDIDATE_POLICY_DISPATCHER
        deploy_policy_resolved = args.deploy_default_candidate_policy_resolved
        deploy_default_profile_auto_applied = (
            deploy_policy_resolved.get("mode") == "deploy_mode_default_profile"
            and bool(deploy_policy_resolved.get("applied"))
        )

        def count_fc2_backend_runtime_entries() -> int:
            count = 0
            for chunk in chunks:
                feature_map = chunk.get("feature_checks") or chunk.get("feature_records") or {}
                for record in feature_map.values():
                    hybrid_runtime = record.get("hybrid_runtime", {})
                    layer16_timing = hybrid_runtime.get("suffix_entries", {}).get("16", {}).get("timings", {})
                    if "fc2_backend" in layer16_timing:
                        count += 1
            return count

        fc2_backend_runtime_entry_count = count_fc2_backend_runtime_entries()
        derived["fc2_backend_runtime_entry_count"] = fc2_backend_runtime_entry_count

        checks = {
            "g95_baseline_pass": bool(g95["checks"]["overall_pass"]),
            "selected_candidate_matches_g95": args.repo_id == g95["repo_id"],
            "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
            "g110_reference_artifacts_present": all_g110_artifacts_present(rollout["correctness_reference"]),
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": bool(rollout["adapter_selftest"]["overall_pass"]),
            "all_keys_loaded": bool(rollout["policy_load"]["all_keys_loaded"]),
            "warm_runtime_initialized": bool(rollout["runtime_setup"]["init_wall_ms"] > 0.0),
            "dd_sessions_preloaded": bool(rollout["runtime_setup"]["dd_session_wall_ms"] > 0.0),
            "linear_weights_cached": int(rollout["runtime_setup"]["linear_cache_entries"]) >= 150,
            "closed_loop_completed": len(rollout["rollout"]["steps"]) == args.control_steps,
            "multi_chunk_requests_completed": rollout["rollout"]["model_request_count"] >= args.min_model_requests,
            "no_queue_starvation": rollout["rollout"]["starvation_count"] == 0,
            "action_values_finite": bool(rollout["rollout"]["action_values_finite"]),
            "final_images_nonblank": bool(final_images_nonblank),
            "measurement_mode_recorded": rollout["rollout"]["measurement_mode"] == args.measurement_mode,
            "hybrid_npu_executed_route": rollout["rollout"]["executed_route"] == "hybrid_npu",
            "verify_pure_gpu_baseline_present_if_verify": (
                args.measurement_mode != "verify" or rollout["rollout"]["baseline_route"] == "pure_gpu"
            ),
            "deploy_no_pure_gpu_route_if_deploy": (
                args.measurement_mode != "deploy" or not side_branch_any("pure_gpu_route_executed")
            ),
            "deploy_no_exact_reference_if_deploy": (
                args.measurement_mode != "deploy" or not side_branch_any("exact_reference_executed")
            ),
            "deploy_no_action_drift_side_branches_if_deploy": (
                args.measurement_mode != "deploy"
                or not any(
                    side_branch_any(key)
                    for key in ("raw_action_executed", "exact_action_executed", "pure_gpu_action_executed")
                )
            ),
            "deploy_projected_capture_disabled_if_deploy": (
                args.measurement_mode != "deploy" or not side_branch_any("projected_token_capture_executed")
            ),
            "deploy_copy_accounting_present_if_deploy": (
                args.measurement_mode != "deploy"
                or (int(copy_summary.get("entry_count", 0)) > 0 and int(copy_summary.get("total_bytes", 0)) > 0)
            ),
            "action_runtime_mode_recorded": rollout["action_runtime"]["cache_keyword_mode"]
            == args.action_cache_keyword_mode,
            "action_runtime_candidate_recorded": rollout["action_runtime_candidate"]["candidate"]
            == args.action_runtime_candidate,
            "action_native_slab_candidate_applied_if_requested": (
                args.action_runtime_candidate
                not in {
                    "four_layer_slab_native_guarded",
                    "four_layer_slab_native_guarded_plus_prefix_compile",
                    "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
                }
                or (
                    bool(rollout["action_runtime_candidate"].get("applied"))
                    and bool(rollout["action_runtime_candidate"].get("native_four_layer_slab"))
                )
            ),
            "action_native_slab_runner_stats_present_if_requested": (
                args.action_runtime_candidate
                not in {
                    "four_layer_slab_native_guarded",
                    "four_layer_slab_native_guarded_plus_prefix_compile",
                    "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
                }
                or int(rollout["action_runtime_candidate"].get("native_runner", {}).get("run_count", 0)) > 0
            ),
            "action_native_slab_workspace_matches_if_requested": (
                args.action_runtime_candidate
                not in {
                    "four_layer_slab_native_guarded",
                    "four_layer_slab_native_guarded_plus_prefix_compile",
                    "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
                }
                or int(rollout["action_runtime_candidate"].get("native_runner", {}).get("workspace_bytes", -1))
                == int(
                    rollout["action_runtime_candidate"]
                    .get("native_runner", {})
                    .get("workspace_expected_bytes", -2)
                )
            ),
            "action_native_slab_copy_accounting_present_if_requested": (
                args.action_runtime_candidate
                not in {
                    "four_layer_slab_native_guarded",
                    "four_layer_slab_native_guarded_plus_prefix_compile",
                    "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
                }
                or int(
                    rollout["action_runtime_candidate"]
                    .get("native_wrapper", {})
                    .get("copy_accounting", {})
                    .get("measured_conversion_copy_bytes", 0)
                )
                > 0
            ),
            "action_native_slab_timing_present_if_requested": (
                args.action_runtime_candidate
                not in {
                    "four_layer_slab_native_guarded",
                    "four_layer_slab_native_guarded_plus_prefix_compile",
                    "four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve",
                }
                or int(
                    rollout["action_runtime_candidate"]
                    .get("native_wrapper", {})
                    .get("timing_ms", {})
                    .get("measured", {})
                    .get("count", 0)
                )
                > 0
            ),
            "action_dispatcher_slab_candidate_applied_if_requested": (
                args.action_runtime_candidate != "four_layer_slab_dispatcher_native_op_plus_prefix_compile"
                or (
                    bool(rollout["action_runtime_candidate"].get("applied"))
                    and bool(rollout["action_runtime_candidate"].get("dispatcher_native_op"))
                    and bool(rollout["action_runtime_candidate"].get("native_four_layer_slab"))
                )
            ),
            "action_dispatcher_slab_timing_present_if_requested": (
                args.action_runtime_candidate != "four_layer_slab_dispatcher_native_op_plus_prefix_compile"
                or int(
                    rollout["action_runtime_candidate"]
                    .get("dispatcher_wrapper", {})
                    .get("timing_ms", {})
                    .get("measured", {})
                    .get("count", 0)
                )
                > 0
            ),
            "action_dispatcher_slab_copy_accounting_present_if_requested": (
                args.action_runtime_candidate != "four_layer_slab_dispatcher_native_op_plus_prefix_compile"
                or int(
                    rollout["action_runtime_candidate"]
                    .get("dispatcher_wrapper", {})
                    .get("copy_accounting", {})
                    .get("measured_conversion_copy_bytes", 0)
                )
                > 0
            ),
            "siglip_fc2_backend_mode_recorded": fc2_backend_setup.get("mode") == args.siglip_fc2_backend,
            "siglip_fc2_backend_default_disabled_unless_requested": (
                args.siglip_fc2_backend != "none"
                or (not bool(fc2_backend_setup.get("enabled")) and list(fc2_backend_layers) == [])
            ),
            "siglip_fc2_backend_layer16_enabled_if_requested": (
                args.siglip_fc2_backend == "none"
                or (bool(fc2_backend_setup.get("enabled")) and list(fc2_backend_layers) == [16])
            ),
            "siglip_fc2_backend_runtime_entries_present_if_requested": (
                args.siglip_fc2_backend == "none" or fc2_backend_runtime_entry_count > 0
            ),
            "siglip_fc2_backend_copy_entries_present_if_requested": (
                args.siglip_fc2_backend == "none"
                or args.measurement_mode != "deploy"
                or fc2_backend_copy_bytes > 0
            ),
            "siglip_fc2_backend_copy_entries_absent_if_disabled": (
                args.siglip_fc2_backend != "none" or fc2_backend_copy_bytes == 0
            ),
            "action_runtime_prewarm_recorded": int(rollout["action_runtime_prewarm"]["requested"])
            == int(args.action_runtime_prewarm_requests),
            "action_runtime_prewarm_completed_if_requested": (
                int(args.action_runtime_prewarm_requests) <= 0
                or int(rollout["action_runtime_prewarm"]["completed"]) == int(args.action_runtime_prewarm_requests)
            ),
            "route_warmup_recorded": int(route_warmup.get("requested", -1))
            == int(args.route_warmup_requests),
            "route_warmup_completed_if_requested": (
                int(args.route_warmup_requests) <= 0
                or int(route_warmup.get("completed", -1)) == int(args.route_warmup_requests)
            ),
            "route_warmup_excluded_from_rollout_timing": (
                int(args.route_warmup_requests) <= 0
                or bool(route_warmup.get("excluded_from_rollout_timing"))
            ),
            "siglip_fc2_backend_prewarm_recorded": int(fc2_backend_prewarm.get("requested", -1))
            == int(args.siglip_fc2_backend_prewarm_iters),
            "siglip_fc2_backend_prewarm_completed_if_requested": (
                int(args.siglip_fc2_backend_prewarm_iters) <= 0
                or int(fc2_backend_prewarm.get("completed", -1)) == int(args.siglip_fc2_backend_prewarm_iters)
            ),
            "siglip_fc2_backend_prewarm_route_equivalence_if_requested": (
                int(args.siglip_fc2_backend_prewarm_iters) <= 0
                or (
                    fc2_backend_prewarm.get("comparison", {})
                    .get("mlp_vs_current_route", {})
                    .get("max_abs")
                    == 0.0
                    and fc2_backend_prewarm.get("comparison", {})
                    .get("full_vs_current_route", {})
                    .get("max_abs")
                    == 0.0
                )
            ),
            "legacy_action_patch_applied_if_requested": (
                args.action_cache_keyword_mode != "legacy"
                or (
                    bool(rollout["action_runtime"]["temporary_patch_applied"])
                    and int(rollout["action_runtime"]["patched_layer_count"]) == 36
                )
            ),
            "deploy_default_candidate_policy_recorded": (
                rollout["config"].get("deploy_default_candidate_policy") == args.deploy_default_candidate_policy
            ),
            "deploy_default_candidate_policy_resolution_recorded": (
                rollout["config"].get("deploy_default_candidate_policy_resolved", {}).get("policy")
                == args.deploy_default_candidate_policy
            ),
            "deploy_default_candidate_policy_applied_if_requested": (
                not deploy_policy_requested
                or (
                    bool(deploy_policy_resolved.get("applied"))
                    and args.measurement_mode == "deploy"
                    and args.action_cache_keyword_mode == "legacy"
                    and args.action_runtime_candidate == DISPATCHER_PLUS_PREFIX_CANDIDATE
                    and int(args.action_runtime_prewarm_requests) == 1
                )
            ),
            "deploy_default_profile_auto_applied_if_selected": (
                not deploy_default_profile_auto_applied
                or (
                    args.measurement_mode == "deploy"
                    and args.action_cache_keyword_mode == "legacy"
                    and args.action_runtime_candidate == DISPATCHER_PLUS_PREFIX_CANDIDATE
                    and int(args.action_runtime_prewarm_requests) == 1
                )
            ),
            "deploy_default_candidate_policy_preserves_route_if_requested": (
                not deploy_policy_requested or rollout["rollout"]["executed_route"] == "hybrid_npu"
            ),
            "deploy_default_profile_preserves_route_if_selected": (
                not deploy_default_profile_auto_applied or rollout["rollout"]["executed_route"] == "hybrid_npu"
            ),
            "deploy_default_candidate_policy_no_side_branches_if_requested": (
                not deploy_policy_requested
                or (
                    not side_branch_any("pure_gpu_route_executed")
                    and not side_branch_any("exact_reference_executed")
                    and not side_branch_any("raw_action_executed")
                )
            ),
            "deploy_default_profile_no_side_branches_if_selected": (
                not deploy_default_profile_auto_applied
                or (
                    not side_branch_any("pure_gpu_route_executed")
                    and not side_branch_any("exact_reference_executed")
                    and not side_branch_any("raw_action_executed")
                )
            ),
            "verify_hybrid_action_vs_raw_zero_if_verify": (
                args.measurement_mode != "verify" or derived["max_action_hybrid_vs_raw_abs"] == 0.0
            ),
            "verify_pure_gpu_action_vs_raw_zero_if_verify": (
                args.measurement_mode != "verify" or derived["max_action_pure_gpu_vs_raw_abs"] == 0.0
            ),
            "chunk_timing_summary_present": bool(rollout["rollout"]["chunk_timing_summary"]),
            "power_samples_valid": int(power["valid_samples"]) > 0,
            "power_scope_is_gpu_package_proxy": power["scope"]["power_source"] == "rocm-smi --showpower --json",
            "quality_not_claimed": True,
            "overall_pass": False,
        }
        checks["overall_pass"] = all(bool(value) for key, value in checks.items() if key != "overall_pass")
        report.update(
            {
                "g95_baseline": {
                    "path": str(args.g95_json),
                    "overall_pass": bool(g95["checks"]["overall_pass"]),
                    "repo_id": g95["repo_id"],
                },
                "rollout_result": rollout,
                "derived": derived,
                "checks": checks,
            }
        )
    except Exception as exc:  # noqa: BLE001
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc().splitlines(),
        }
        report["checks"] = {
            "g95_baseline_pass": False,
            "selected_candidate_matches_g95": False,
            "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
            "g110_reference_artifacts_present": False,
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": False,
            "all_keys_loaded": False,
            "warm_runtime_initialized": False,
            "dd_sessions_preloaded": False,
            "linear_weights_cached": False,
            "closed_loop_completed": False,
            "multi_chunk_requests_completed": False,
            "no_queue_starvation": False,
            "action_values_finite": False,
            "final_images_nonblank": False,
            "measurement_mode_recorded": False,
            "hybrid_npu_executed_route": False,
            "verify_pure_gpu_baseline_present_if_verify": False,
            "deploy_no_pure_gpu_route_if_deploy": False,
            "deploy_no_exact_reference_if_deploy": False,
            "deploy_no_action_drift_side_branches_if_deploy": False,
            "deploy_projected_capture_disabled_if_deploy": False,
            "deploy_copy_accounting_present_if_deploy": False,
            "action_runtime_mode_recorded": False,
            "action_runtime_candidate_recorded": False,
            "action_native_slab_candidate_applied_if_requested": False,
            "action_native_slab_runner_stats_present_if_requested": False,
            "action_native_slab_workspace_matches_if_requested": False,
            "action_native_slab_copy_accounting_present_if_requested": False,
            "action_native_slab_timing_present_if_requested": False,
            "siglip_fc2_backend_mode_recorded": False,
            "siglip_fc2_backend_default_disabled_unless_requested": False,
            "siglip_fc2_backend_layer16_enabled_if_requested": False,
            "siglip_fc2_backend_runtime_entries_present_if_requested": False,
            "siglip_fc2_backend_copy_entries_present_if_requested": False,
            "siglip_fc2_backend_copy_entries_absent_if_disabled": False,
            "action_runtime_prewarm_recorded": False,
            "action_runtime_prewarm_completed_if_requested": False,
            "route_warmup_recorded": False,
            "route_warmup_completed_if_requested": False,
            "route_warmup_excluded_from_rollout_timing": False,
            "siglip_fc2_backend_prewarm_recorded": False,
            "siglip_fc2_backend_prewarm_completed_if_requested": False,
            "siglip_fc2_backend_prewarm_route_equivalence_if_requested": False,
            "legacy_action_patch_applied_if_requested": False,
            "deploy_default_candidate_policy_recorded": False,
            "deploy_default_candidate_policy_resolution_recorded": False,
            "deploy_default_candidate_policy_applied_if_requested": False,
            "deploy_default_profile_auto_applied_if_selected": False,
            "deploy_default_candidate_policy_preserves_route_if_requested": False,
            "deploy_default_profile_preserves_route_if_selected": False,
            "deploy_default_candidate_policy_no_side_branches_if_requested": False,
            "deploy_default_profile_no_side_branches_if_selected": False,
            "verify_hybrid_action_vs_raw_zero_if_verify": False,
            "verify_pure_gpu_action_vs_raw_zero_if_verify": False,
            "chunk_timing_summary_present": False,
            "power_samples_valid": False,
            "power_scope_is_gpu_package_proxy": False,
            "quality_not_claimed": True,
            "overall_pass": False,
        }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    json_report = jsonable(report)
    args.json_out.write_text(json.dumps(json_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown(json_report) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(args.json_out), "markdown": str(args.md_out), "checks": report["checks"]}, indent=2))
    if not report["checks"]["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
