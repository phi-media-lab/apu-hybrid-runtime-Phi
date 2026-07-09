#!/usr/bin/env python3
"""G68.43 repeated steady-state SO101 warm route benchmark."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import threading
import time
import traceback
from typing import Any, Callable

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .measure_rocm_smi_power import power_values, read_rocm_power_w, stats as power_stats
from .so101_motor_mujoco_adapter import ACTION_RANGE_PRESETS, SO101MotorMuJoCoAdapter, action_motor_range_preset, run_self_test
from .so101_mujoco_env import AVAILABLE_CAMERAS, DEFAULT_SCENE, SO101MuJoCoEnv
from .so101_pi05_candidate_model_smoke import DEFAULT_G95_JSON, DEFAULT_LOCAL_DIR, DEFAULT_REPO, LARGE_WEIGHT_FILE, cuda_memory_summary, runtime_probe
from .so101_pi05_candidate_processor_smoke import jsonable, make_candidate_observation, tensor_summary
from .so101_pi05_exact_siglip_reference_export import compare_arrays, export_image_reference, load_policy_bundle, sample_actions_with_optional_projected_overrides, set_torch_seed
from .vision_runtime import WarmSO101SiglipRuntime


DEFAULT_JSON_OUT = pathlib.Path("reports/pi05_g115_so101_warm_steady_benchmark_20260705.json")
DEFAULT_MD_OUT = pathlib.Path("reports/pi05_g115_so101_warm_steady_benchmark_20260705.md")
DEFAULT_RUNNER_CHECKPOINT = pathlib.Path(
    "external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors"
)
DEFAULT_POST_LN = pathlib.Path("reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz")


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


def np_stats(array: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(array)
    work = arr.astype(np.float32)
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite": bool(np.isfinite(work).all()),
        "min": float(work.min()) if work.size else 0.0,
        "max": float(work.max()) if work.size else 0.0,
        "mean": float(work.mean()) if work.size else 0.0,
        "std": float(work.std()) if work.size else 0.0,
    }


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
    parser.add_argument("--noise-seed", type=int, default=115000)
    parser.add_argument("--settle-steps", type=int, default=500)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--top-camera", choices=AVAILABLE_CAMERAS, default="top")
    parser.add_argument("--wrist-camera", choices=AVAILABLE_CAMERAS, default="wrist")
    parser.add_argument("--task", default="pick up the cube")
    parser.add_argument("--adapter-preset", choices=sorted(ACTION_RANGE_PRESETS), default="observed_center_scale_p10_g80")
    parser.add_argument("--runner-checkpoint", type=pathlib.Path, default=DEFAULT_RUNNER_CHECKPOINT)
    parser.add_argument("--post-layernorm-weights", type=pathlib.Path, default=DEFAULT_POST_LN)
    parser.add_argument("--dd-prefix", default="reports/so101_amd_npu_dd_siglip")
    parser.add_argument("--lib", default="build/libamd_siglip_kernels.so")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--power-sample-interval", type=float, default=0.5)
    parser.add_argument("--rocm-smi", default="rocm-smi")
    parser.add_argument("--json-out", type=pathlib.Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=pathlib.Path, default=DEFAULT_MD_OUT)
    return parser.parse_args()


class PowerSampler:
    def __init__(self, rocm_smi: str, interval: float) -> None:
        self.rocm_smi = rocm_smi
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(read_rocm_power_w(self.rocm_smi))
            self._stop.wait(self.interval)

    def summary(self) -> dict[str, Any]:
        values = power_values(self.samples)
        return {
            "scope": {
                "power_source": "rocm-smi --showpower --json",
                "metric": "Average Graphics Package Power (W) when available",
                "limitations": [
                    "GPU package proxy only.",
                    "Does not directly measure NPU, CPU package, DRAM, fan, display, wall, or whole-system power.",
                    "This G68.43 window starts after runtime setup and covers only repeated route benchmark/action checks.",
                ],
            },
            "sample_interval_s": self.interval,
            "valid_samples": len(values),
            "total_samples": len(self.samples),
            "power_w": power_stats(values),
            "samples": self.samples,
        }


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
    return actions.detach().float().cpu().numpy().astype(np.float32), captured, elapsed_s


def run_route(
    *,
    route: str,
    runtime: WarmSO101SiglipRuntime,
    layer1: np.ndarray,
    exact_siglip: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    if route == "hybrid":
        return runtime.run_hybrid(layer1, exact_siglip=exact_siglip)
    if route == "pure_gpu":
        return runtime.run_pure_gpu(layer1, exact_siglip=exact_siglip)
    raise ValueError(route)


def route_steps_ms(record: dict[str, Any]) -> float:
    timing = record["timing_summary"]
    if record["route"] == "warm_hybrid_npu":
        return float(timing["range_plus_suffix_steps_total_ms"])
    return float(timing["range_steps_total_ms"])


def measured_order_runs(
    *,
    runtime: WarmSO101SiglipRuntime,
    feature_refs: dict[str, dict[str, Any]],
    measured_runs: int,
    warmup_runs: int,
) -> dict[str, Any]:
    orders: dict[str, list[str]] = {
        "pure_only": ["pure_gpu"],
        "hybrid_only": ["hybrid"],
        "pure_before_hybrid": ["pure_gpu", "hybrid"],
        "hybrid_before_pure": ["hybrid", "pure_gpu"],
    }
    out: dict[str, Any] = {}
    for feature_key, refs in feature_refs.items():
        out[feature_key] = {}
        layer1 = refs["layer1_output_hybrid"]
        exact_siglip = refs["siglip_output"]
        for order_name, routes in orders.items():
            order_records: list[dict[str, Any]] = []
            for run_idx in range(warmup_runs + measured_runs):
                measured = run_idx >= warmup_runs
                for route in routes:
                    siglip, rec = run_route(route=route, runtime=runtime, layer1=layer1, exact_siglip=exact_siglip)
                    order_records.append(
                        {
                            "run_index": run_idx,
                            "measured": measured,
                            "route": route,
                            "steps_ms": route_steps_ms(rec),
                            "call_wall_ms": float(rec["call_wall_ms"]),
                            "comparison": rec["comparison"],
                            "timing_summary": rec["timing_summary"],
                            "siglip_summary": np_stats(siglip),
                        }
                    )
            measured_records = [record for record in order_records if record["measured"]]
            route_names = sorted({record["route"] for record in measured_records})
            summary = {
                route: {
                    "steps_ms": stat([float(record["steps_ms"]) for record in measured_records if record["route"] == route]),
                    "call_wall_ms": stat([float(record["call_wall_ms"]) for record in measured_records if record["route"] == route]),
                    "relative_l2": stat(
                        [
                            float(record["comparison"]["relative_l2"]["mean"])
                            for record in measured_records
                            if record["route"] == route
                        ]
                    ),
                    "cosine": stat(
                        [
                            float(record["comparison"]["cosine"]["mean"])
                            for record in measured_records
                            if record["route"] == route
                        ]
                    ),
                    "max_abs": stat(
                        [
                            float(record["comparison"]["abs_diff"]["max"])
                            for record in measured_records
                            if record["route"] == route
                        ]
                    ),
                }
                for route in route_names
            }
            out[feature_key][order_name] = {
                "records": order_records,
                "summary": summary,
            }
    return out


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    adapter_selftest = run_self_test()
    policy_bundle = load_policy_bundle(args)
    torch = policy_bundle["torch"]
    cfg = policy_bundle["cfg"]
    preprocessor = policy_bundle["preprocessor"]
    policy = policy_bundle["policy"]
    projector = policy.model.paligemma_with_expert.paligemma.model.multi_modal_projector
    projector_dtype = next(projector.parameters()).dtype
    adapter = SO101MotorMuJoCoAdapter(action_motor_range=action_motor_range_preset(args.adapter_preset))
    env = SO101MuJoCoEnv(
        scene_path=args.scene,
        control_dt=17 * 0.002,
        apply_wrist_roll_offset=False,
    )

    reset_t0 = time.perf_counter()
    initial_obs = env.reset(seed=args.seed, settle_steps=args.settle_steps)
    reset_elapsed_s = time.perf_counter() - reset_t0
    observation, obs_meta = make_candidate_observation(
        env,
        adapter,
        width=args.render_width,
        height=args.render_height,
        task=args.task,
        top_camera=args.top_camera,
        wrist_camera=args.wrist_camera,
    )
    model_summary = env.model_summary()
    env.close()

    preprocess_t0 = time.perf_counter()
    processed = preprocessor(observation)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    preprocess_elapsed_s = time.perf_counter() - preprocess_t0
    images, img_masks = policy._preprocess_images(processed)  # noqa: SLF001
    tokens = processed["observation.language.tokens"]
    masks = processed["observation.language.attention_mask"]
    image_feature_order = [key for key in cfg.image_features if key in cfg.input_features]

    exact_t0 = time.perf_counter()
    feature_refs: dict[str, dict[str, Any]] = {}
    exact_overrides: dict[int, Any] = {}
    for image_idx, feature_key in enumerate(image_feature_order):
        exact = export_image_reference(torch=torch, policy=policy, image=images[image_idx])
        feature_refs[feature_key] = {
            "layer1_output_hybrid": exact["layer1_output_hybrid"].detach().float().cpu().numpy().astype(np.float32),
            "siglip_output": exact["siglip_output"].detach().float().cpu().numpy().astype(np.float32),
            "projected_output": exact["projected_output"].detach().float().cpu().numpy().astype(np.float32),
        }
        exact_overrides[image_idx] = exact["projected_output"].detach()
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    exact_vision_elapsed_s = time.perf_counter() - exact_t0

    with WarmSO101SiglipRuntime(
        checkpoint=args.runner_checkpoint,
        post_layernorm_weights=args.post_layernorm_weights,
        dd_prefix=args.dd_prefix,
        lib_path=args.lib,
    ) as runtime:
        runtime_setup = runtime.setup_summary()
        power = PowerSampler(args.rocm_smi, args.power_sample_interval)
        measured_t0 = time.perf_counter()
        power.start()
        try:
            route_results = measured_order_runs(
                runtime=runtime,
                feature_refs=feature_refs,
                measured_runs=args.measured_runs,
                warmup_runs=args.warmup_runs,
            )

            projection_t0 = time.perf_counter()
            hybrid_overrides: dict[int, Any] = {}
            pure_gpu_overrides: dict[int, Any] = {}
            projection_records: dict[str, Any] = {}
            for image_idx, feature_key in enumerate(image_feature_order):
                refs = feature_refs[feature_key]
                hybrid_siglip, hybrid_rec = runtime.run_hybrid(refs["layer1_output_hybrid"], exact_siglip=refs["siglip_output"])
                pure_siglip, pure_rec = runtime.run_pure_gpu(refs["layer1_output_hybrid"], exact_siglip=refs["siglip_output"])
                with torch.inference_mode():
                    hybrid_projected = projector(torch.as_tensor(hybrid_siglip, device=args.device, dtype=projector_dtype)).detach()
                    pure_projected = projector(torch.as_tensor(pure_siglip, device=args.device, dtype=projector_dtype)).detach()
                hybrid_overrides[image_idx] = hybrid_projected
                pure_gpu_overrides[image_idx] = pure_projected
                hybrid_projected_np = hybrid_projected.detach().float().cpu().numpy().astype(np.float32)
                pure_projected_np = pure_projected.detach().float().cpu().numpy().astype(np.float32)
                projection_records[feature_key] = {
                    "hybrid_siglip_vs_exact": hybrid_rec["comparison"],
                    "pure_gpu_siglip_vs_exact": pure_rec["comparison"],
                    "hybrid_projected_vs_exact": compare_arrays(hybrid_projected_np, refs["projected_output"]),
                    "pure_gpu_projected_vs_exact": compare_arrays(pure_projected_np, refs["projected_output"]),
                    "hybrid_projected_vs_pure_gpu": compare_arrays(hybrid_projected_np, pure_projected_np),
                }
            if args.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            projection_elapsed_s = time.perf_counter() - projection_t0

            if args.noise == "zeros":
                noise = torch.zeros((1, cfg.chunk_size, cfg.max_action_dim), dtype=torch.float32, device=args.device)
            else:
                set_torch_seed(torch, args.noise_seed)
                noise = policy.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), args.device)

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
            action_elapsed_s = time.perf_counter() - action_t0
        finally:
            power.stop()
        measured_elapsed_s = time.perf_counter() - measured_t0

    action_checks = {
        "raw_action_s": raw_action_s,
        "exact_action_s": exact_action_s,
        "hybrid_action_s": hybrid_action_s,
        "pure_gpu_action_s": pure_gpu_action_s,
        "action_elapsed_s": action_elapsed_s,
        "action_exact_vs_raw": compare_arrays(exact_action, raw_action),
        "action_hybrid_vs_raw": compare_arrays(hybrid_action, raw_action),
        "action_pure_gpu_vs_raw": compare_arrays(pure_gpu_action, raw_action),
        "action_hybrid_vs_pure_gpu": compare_arrays(hybrid_action, pure_gpu_action),
    }
    for image_idx, feature_key in enumerate(image_feature_order):
        action_checks.setdefault("projected_injection_checks", {})[feature_key] = {
            "exact_projected_injected_vs_raw": compare_arrays(exact_projected_capture[image_idx], raw_projected[image_idx]),
            "hybrid_projected_injected_vs_precomputed": compare_arrays(
                hybrid_projected_capture[image_idx],
                hybrid_overrides[image_idx].detach().float().cpu().numpy().astype(np.float32),
            ),
            "pure_gpu_projected_injected_vs_precomputed": compare_arrays(
                pure_projected_capture[image_idx],
                pure_gpu_overrides[image_idx].detach().float().cpu().numpy().astype(np.float32),
            ),
        }

    return {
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
            "image_feature_order": image_feature_order,
        },
        "policy_load": policy_bundle["policy_load"],
        "cuda_memory": cuda_memory_summary(torch),
        "adapter_selftest": adapter_selftest["checks"],
        "runtime_setup": runtime_setup,
        "env": {
            "model_summary": model_summary,
            "initial_observation": initial_obs,
            "reset_elapsed_s": reset_elapsed_s,
        },
        "live_observation": {
            "observation_meta": obs_meta,
            "preprocess_elapsed_s": preprocess_elapsed_s,
            "exact_vision_elapsed_s": exact_vision_elapsed_s,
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
        },
        "benchmark": {
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.measured_runs,
            "measured_elapsed_s": measured_elapsed_s,
            "route_results": route_results,
            "projection_elapsed_s": projection_elapsed_s,
            "projection_records": projection_records,
            "action_checks": action_checks,
            "power": power.summary(),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# G115 SO101 Repeated Warm Steady Benchmark",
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
            "\n".join(report["error"].get("traceback", [])[-80:]),
            "```",
        ]
        return "\n".join(lines)

    bench = report["benchmark"]
    setup = report["runtime_setup"]
    lines += [
        "",
        "## Setup",
        "",
        f"- init wall ms: `{setup['init_wall_ms']}`",
        f"- DD session wall ms: `{setup['dd_session_wall_ms']}`",
        f"- cached linear entries: `{setup['linear_cache_entries']}`",
        f"- measured elapsed s: `{bench['measured_elapsed_s']}`",
        f"- power: `{bench['power']['power_w']}`",
        "",
        "## Route Summary",
        "",
    ]
    for feature_key, orders in bench["route_results"].items():
        lines.append(f"### {feature_key}")
        for order_name, payload in orders.items():
            lines.append(f"- {order_name}: `{payload['summary']}`")
    lines += [
        "",
        "## Action",
        "",
        f"- action exact-vs-raw: `{bench['action_checks']['action_exact_vs_raw']}`",
        f"- action hybrid-vs-raw: `{bench['action_checks']['action_hybrid_vs_raw']}`",
        f"- action pure-GPU-vs-raw: `{bench['action_checks']['action_pure_gpu_vs_raw']}`",
        f"- action hybrid-vs-pure-GPU: `{bench['action_checks']['action_hybrid_vs_pure_gpu']}`",
        "",
        "## Interpretation",
        "",
        "This excludes warm setup from repeated route measurements and isolates route-order effects for top and wrist.",
        "Power is rocm-smi GPU package proxy sampled only around the measured route/action window; it is not NPU or whole-system power.",
        "",
    ]
    return "\n".join(lines)


def route_check_pass(result: dict[str, Any]) -> bool:
    # Pure-GPU should remain near-exact; hybrid is intentionally approximate.
    for feature_orders in result["benchmark"]["route_results"].values():
        for order_payload in feature_orders.values():
            for route, summary in order_payload["summary"].items():
                if route == "pure_gpu" and float(summary["relative_l2"]["max"]) > 0.01:
                    return False
    return True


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
        result = run_benchmark(args)
        action = result["benchmark"]["action_checks"]
        power = result["benchmark"]["power"]
        checks = {
            "g95_baseline_pass": bool(g95["checks"]["overall_pass"]),
            "selected_candidate_matches_g95": args.repo_id == g95["repo_id"],
            "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": bool(result["adapter_selftest"]["overall_pass"]),
            "all_keys_loaded": bool(result["policy_load"]["all_keys_loaded"]),
            "warm_runtime_initialized": bool(result["runtime_setup"]["init_wall_ms"] > 0.0),
            "dd_sessions_preloaded": bool(result["runtime_setup"]["dd_session_wall_ms"] > 0.0),
            "linear_weights_cached": int(result["runtime_setup"]["linear_cache_entries"]) >= 150,
            "measured_repeats_completed": bool(args.measured_runs >= 1),
            "route_order_tests_completed": all(
                all(key in feature_orders for key in ("pure_only", "hybrid_only", "pure_before_hybrid", "hybrid_before_pure"))
                for feature_orders in result["benchmark"]["route_results"].values()
            ),
            "pure_gpu_drift_below_0p01": route_check_pass(result),
            "action_hybrid_vs_raw_zero": float(action["action_hybrid_vs_raw"]["max_abs"]) == 0.0,
            "action_pure_gpu_vs_raw_zero": float(action["action_pure_gpu_vs_raw"]["max_abs"]) == 0.0,
            "power_samples_valid": int(power["valid_samples"]) > 0,
            "power_scope_is_gpu_package_proxy": power["scope"]["power_source"] == "rocm-smi --showpower --json",
            "quality_not_claimed": True,
            "overall_pass": False,
        }
        checks["overall_pass"] = all(bool(value) for key, value in checks.items() if key != "overall_pass")
        report.update({"g95_baseline": {"path": str(args.g95_json), "overall_pass": bool(g95["checks"]["overall_pass"]), "repo_id": g95["repo_id"]}, **result, "checks": checks})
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
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": False,
            "all_keys_loaded": False,
            "warm_runtime_initialized": False,
            "dd_sessions_preloaded": False,
            "linear_weights_cached": False,
            "measured_repeats_completed": False,
            "route_order_tests_completed": False,
            "pure_gpu_drift_below_0p01": False,
            "action_hybrid_vs_raw_zero": False,
            "action_pure_gpu_vs_raw_zero": False,
            "power_samples_valid": False,
            "power_scope_is_gpu_package_proxy": False,
            "quality_not_claimed": True,
            "overall_pass": False,
        }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown(jsonable(report)) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(args.json_out), "markdown": str(args.md_out), "checks": report["checks"]}, indent=2))
    if not report["checks"]["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
