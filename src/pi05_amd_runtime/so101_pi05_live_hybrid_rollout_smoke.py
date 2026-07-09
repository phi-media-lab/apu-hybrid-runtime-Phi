#!/usr/bin/env python3
"""G68.41 live SO101 G47 hybrid/NPU action and rollout smoke."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .so101_motor_mujoco_adapter import ACTION_RANGE_PRESETS, JOINT_NAMES, SO101MotorMuJoCoAdapter, action_motor_range_preset, run_self_test
from .so101_mujoco_env import AVAILABLE_CAMERAS, CUBE_NAMES, DEFAULT_SCENE, SO101MuJoCoEnv
from .so101_pi05_candidate_model_smoke import DEFAULT_G95_JSON, DEFAULT_LOCAL_DIR, DEFAULT_REPO, LARGE_WEIGHT_FILE, cuda_memory_summary, runtime_probe
from .so101_pi05_candidate_processor_smoke import jsonable, make_candidate_observation, tensor_summary
from .so101_pi05_exact_siglip_reference_export import compare_arrays, export_image_reference, load_policy_bundle, sample_actions_with_optional_projected_overrides, set_torch_seed


DEFAULT_JSON_OUT = pathlib.Path("reports/pi05_g113_so101_live_hybrid_rollout_smoke_20260705.json")
DEFAULT_MD_OUT = pathlib.Path("reports/pi05_g113_so101_live_hybrid_rollout_smoke_20260705.md")
DEFAULT_HYBRID_WORKDIR = pathlib.Path("reports/pi05_g113_so101_live_hybrid_rollout_smoke_20260705")
DEFAULT_RUNNER_PYTHON = pathlib.Path(os.environ.get("PI05_AMD_RUNTIME_RUNNER_PYTHON", "python3"))
DEFAULT_RUNNER_CHECKPOINT = pathlib.Path(
    "external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors"
)
DEFAULT_POST_LN = pathlib.Path("reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz")


@dataclass
class QueueAction:
    motor_action: list[float]
    mujoco_action: dict[str, float]
    chunk_id: int
    action_index: int
    request_step: int
    adapter_input_outside_count: int
    adapter_output_saturation_count: int
    adapter_input_outside_by_joint: dict[str, bool]
    adapter_output_saturation_by_joint: dict[str, bool]
    adapter_input_clip_abs_by_joint: dict[str, float]


def stat(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def zero_joint_counts() -> dict[str, int]:
    return {joint: 0 for joint in JOINT_NAMES}


def zero_joint_values() -> dict[str, float]:
    return {joint: 0.0 for joint in JOINT_NAMES}


def add_joint_bool_counts(total: dict[str, int], values: dict[str, bool]) -> None:
    for joint in JOINT_NAMES:
        total[joint] += int(values[joint])


def add_joint_float_values(total: dict[str, float], values: dict[str, float]) -> None:
    for joint in JOINT_NAMES:
        total[joint] += float(values[joint])


def vector_dict(values: dict[str, float]) -> np.ndarray:
    return np.asarray([values[joint] for joint in JOINT_NAMES], dtype=np.float64)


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
    parser.add_argument("--noise-seed", type=int, default=113000)
    parser.add_argument("--settle-steps", type=int, default=500)
    parser.add_argument("--control-steps", type=int, default=5)
    parser.add_argument("--sim-steps-per-control", type=int, default=17)
    parser.add_argument("--refresh-threshold", type=int, default=0)
    parser.add_argument("--n-action-steps", type=int, default=5)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--top-camera", choices=AVAILABLE_CAMERAS, default="top")
    parser.add_argument("--wrist-camera", choices=AVAILABLE_CAMERAS, default="wrist")
    parser.add_argument("--task", default="pick up the cube")
    parser.add_argument("--adapter-preset", choices=sorted(ACTION_RANGE_PRESETS), default="observed_center_scale_p10_g80")
    parser.add_argument("--history-tail", type=int, default=8)
    parser.add_argument("--runner-python", type=pathlib.Path, default=DEFAULT_RUNNER_PYTHON)
    parser.add_argument("--runner-checkpoint", type=pathlib.Path, default=DEFAULT_RUNNER_CHECKPOINT)
    parser.add_argument("--post-layernorm-weights", type=pathlib.Path, default=DEFAULT_POST_LN)
    parser.add_argument("--dd-prefix", default="reports/so101_amd_npu_dd_siglip")
    parser.add_argument("--hybrid-workdir", type=pathlib.Path, default=DEFAULT_HYBRID_WORKDIR)
    parser.add_argument("--suffix-warmup-runs", type=int, default=0)
    parser.add_argument("--json-out", type=pathlib.Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=pathlib.Path, default=DEFAULT_MD_OUT)
    return parser.parse_args()


def runner_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env["AMD_SIGLIP_DD_PREFIX"] = args.dd_prefix
    env["XILINX_XRT"] = env.get("XILINX_XRT", "/opt/xilinx/xrt")
    package_root = pathlib.Path(__file__).resolve().parents[1]
    current_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(package_root)
        if not current_pythonpath
        else f"{package_root}{os.pathsep}{current_pythonpath}"
    )
    parts = [
        "/opt/xilinx/xrt/lib",
        "/opt/rocm-7.2.1/lib",
        "/opt/rocm-7.2.1/lib64",
    ]
    deployment_lib = env.get("PI05_AMD_RUNTIME_RYZENAI_DEPLOYMENT_LIB")
    if deployment_lib:
        parts.insert(1, deployment_lib)
    if env.get("LD_LIBRARY_PATH"):
        parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(parts)
    return env


def run_hybrid_siglip(
    *,
    args: argparse.Namespace,
    chunk_id: int,
    image_idx: int,
    feature_key: str,
    layer1: np.ndarray,
    exact_siglip: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    feature_name = feature_key.rsplit(".", 1)[-1]
    out_dir = args.hybrid_workdir / f"chunk{chunk_id:03d}_{image_idx}_{feature_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    input_npz = out_dir / "live_layer1_input.npz"
    ref_npz = out_dir / "live_exact_ref.npz"
    summary_json = out_dir / "hybrid_summary.json"
    np.savez_compressed(input_npz, layer1_output_hybrid=layer1.astype(np.float32))
    np.savez_compressed(ref_npz, layer1_output_hybrid=layer1.astype(np.float32), siglip_output=exact_siglip.astype(np.float32))

    cmd = [
        str(args.runner_python),
        "-m",
        "pi05_amd_runtime.siglip_compact_range",
        "--input-npz",
        str(input_npz),
        "--input-key",
        "layer1_output_hybrid",
        "--index",
        "0",
        "--ref-probe",
        str(ref_npz),
        "--ref-index",
        "0",
        "--start-layer",
        "2",
        "--end-layer",
        "15",
        "--qkv-mode",
        "fp32",
        "--out-mode",
        "fp32",
        "--fc1-mode",
        "fp32",
        "--fc2-mode",
        "fp32",
        "--attention-impl",
        "fused",
        "--linear-impl",
        "cached",
        "--range-impl",
        "device_cached_fp32",
        "--run-suffix",
        "--suffix-impl",
        "inprocess",
        "--suffix-warmup-runs",
        str(args.suffix_warmup_runs),
        "--checkpoint",
        str(args.runner_checkpoint),
        "--post-layernorm-weights",
        str(args.post_layernorm_weights),
        "--output-dir",
        str(out_dir),
        "--summary-json",
        str(summary_json),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False, env=runner_env(args))
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            json.dumps(
                {
                    "feature_key": feature_key,
                    "returncode": proc.returncode,
                    "cmd": cmd,
                    "stdout_tail": proc.stdout.splitlines()[-80:],
                    "stderr_tail": proc.stderr.splitlines()[-120:],
                },
                indent=2,
            )
        )
    final_npz = out_dir / "siglip_output_inprocess_range_suffix.npz"
    route_siglip = np.load(final_npz)["siglip_output_mixed"].astype(np.float32)
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    return route_siglip, {
        "feature_key": feature_key,
        "input_npz": str(input_npz),
        "ref_npz": str(ref_npz),
        "output_dir": str(out_dir),
        "final_npz": str(final_npz),
        "summary_json": str(summary_json),
        "subprocess_wall_s": wall_s,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout.splitlines()[-20:],
        "stderr_tail": proc.stderr.splitlines()[-20:],
        "comparison": summary.get("comparisons", {}).get("siglip_output", {}),
        "timing_summary": summary.get("timing_summary", {}),
        "boundary_status": summary.get("boundary_status", {}),
    }


def action_chunk_from_projected(
    *,
    args: argparse.Namespace,
    torch: Any,
    policy: Any,
    images: list[Any],
    img_masks: list[Any],
    tokens: Any,
    masks: Any,
    noise: Any,
    projected_overrides: dict[int, Any] | None,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    action, captured, elapsed_s = sample_actions_with_optional_projected_overrides(
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        projected_overrides=projected_overrides,
        num_inference_steps=args.num_inference_steps,
    )
    return action.detach().float().cpu().numpy().astype(np.float32), captured, elapsed_s


def request_hybrid_action_chunk(
    *,
    step: int,
    chunk_id: int,
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    policy_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[QueueAction], dict[str, Any]]:
    torch = policy_bundle["torch"]
    preprocessor = policy_bundle["preprocessor"]
    postprocessor = policy_bundle["postprocessor"]
    policy = policy_bundle["policy"]
    module = policy.model.paligemma_with_expert
    projector = module.paligemma.model.multi_modal_projector
    projector_dtype = next(projector.parameters()).dtype
    image_feature_order = [key for key in policy_bundle["cfg"].image_features if key in policy_bundle["cfg"].input_features]

    observation, obs_meta = make_candidate_observation(
        env,
        adapter,
        width=args.render_width,
        height=args.render_height,
        task=args.task,
        top_camera=args.top_camera,
        wrist_camera=args.wrist_camera,
    )

    preprocess_start = time.perf_counter()
    processed = preprocessor(observation)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    preprocess_elapsed_s = time.perf_counter() - preprocess_start
    images, img_masks = policy._preprocess_images(processed)  # noqa: SLF001
    tokens = processed["observation.language.tokens"]
    masks = processed["observation.language.attention_mask"]

    if args.noise == "zeros":
        noise = torch.zeros((1, policy_bundle["cfg"].chunk_size, policy_bundle["cfg"].max_action_dim), dtype=torch.float32, device=args.device)
    else:
        set_torch_seed(torch, args.noise_seed + chunk_id)
        noise = policy.model.sample_noise((1, policy_bundle["cfg"].chunk_size, policy_bundle["cfg"].max_action_dim), args.device)

    feature_records: dict[str, Any] = {}
    exact_overrides: dict[int, Any] = {}
    route_overrides: dict[int, Any] = {}
    vision_start = time.perf_counter()
    for image_idx, feature_key in enumerate(image_feature_order):
        exact = export_image_reference(torch=torch, policy=policy, image=images[image_idx])
        exact_siglip = exact["siglip_output"].detach().float().cpu().numpy().astype(np.float32)
        layer1 = exact["layer1_output_hybrid"].detach().float().cpu().numpy().astype(np.float32)
        route_siglip, hybrid_record = run_hybrid_siglip(
            args=args,
            chunk_id=chunk_id,
            image_idx=image_idx,
            feature_key=feature_key,
            layer1=layer1,
            exact_siglip=exact_siglip,
        )
        with torch.inference_mode():
            route_projected = projector(torch.as_tensor(route_siglip, device=args.device, dtype=projector_dtype)).detach()
        exact_overrides[image_idx] = exact["projected_output"].detach()
        route_overrides[image_idx] = route_projected
        route_projected_np = route_projected.detach().float().cpu().numpy().astype(np.float32)
        exact_projected_np = exact["projected_output"].detach().float().cpu().numpy().astype(np.float32)
        feature_records[feature_key] = {
            "exact_siglip_summary": np_stats(exact_siglip),
            "route_siglip_summary": np_stats(route_siglip),
            "route_siglip_vs_exact": compare_arrays(route_siglip, exact_siglip),
            "route_projected_vs_exact": compare_arrays(route_projected_np, exact_projected_np),
            "hybrid_runner": hybrid_record,
        }
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    live_hybrid_elapsed_s = time.perf_counter() - vision_start

    raw_action, raw_projected, raw_elapsed_s = action_chunk_from_projected(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        projected_overrides=None,
    )
    exact_action, exact_projected_capture, exact_elapsed_s = action_chunk_from_projected(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        projected_overrides=exact_overrides,
    )
    route_action, route_projected_capture, route_elapsed_s = action_chunk_from_projected(
        args=args,
        torch=torch,
        policy=policy,
        images=images,
        img_masks=img_masks,
        tokens=tokens,
        masks=masks,
        noise=noise,
        projected_overrides=route_overrides,
    )

    route_action_tensor = torch.as_tensor(route_action, device=args.device)
    post_start = time.perf_counter()
    motor_actions_tensor = postprocessor(route_action_tensor)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    post_elapsed_s = time.perf_counter() - post_start
    motor_actions = motor_actions_tensor.detach().cpu().float().numpy()[0]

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
    for image_idx, feature_key in enumerate(image_feature_order):
        feature_records[feature_key]["exact_projected_injected_vs_raw"] = compare_arrays(exact_projected_capture[image_idx], raw_projected[image_idx])
        feature_records[feature_key]["route_projected_injected_vs_precomputed"] = compare_arrays(
            route_projected_capture[image_idx],
            route_overrides[image_idx].detach().float().cpu().numpy().astype(np.float32),
        )
        feature_records[feature_key]["route_projected_injected_vs_raw"] = compare_arrays(route_projected_capture[image_idx], raw_projected[image_idx])

    record = {
        "chunk_id": chunk_id,
        "request_step": step,
        "queued_actions": len(queued),
        "observation": obs_meta,
        "timing": {
            "render_s": obs_meta["render_elapsed_s"],
            "preprocess_s": preprocess_elapsed_s,
            "live_hybrid_token_s": live_hybrid_elapsed_s,
            "raw_action_s": raw_elapsed_s,
            "exact_action_s": exact_elapsed_s,
            "route_action_s": route_elapsed_s,
            "route_postprocess_s": post_elapsed_s,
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
        "feature_checks": feature_records,
        "action_exact_vs_raw": compare_arrays(exact_action, raw_action),
        "action_route_vs_raw": compare_arrays(route_action, raw_action),
        "action_route_vs_exact": compare_arrays(route_action, exact_action),
        "normalized_action": {
            "raw": tensor_summary(torch.as_tensor(raw_action)),
            "route": tensor_summary(torch.as_tensor(route_action)),
        },
        "motor_action": {
            "shape": list(chunk_arr.shape),
            "finite": bool(np.isfinite(chunk_arr).all()),
            "min": float(np.min(chunk_arr)) if chunk_arr.size else 0.0,
            "max": float(np.max(chunk_arr)) if chunk_arr.size else 0.0,
            "mean": float(np.mean(chunk_arr)) if chunk_arr.size else 0.0,
            "first": chunk_arr[0].tolist() if len(chunk_arr) else [],
            "last": chunk_arr[-1].tolist() if len(chunk_arr) else [],
            "per_dim_min": np.min(chunk_arr, axis=0).tolist() if len(chunk_arr) else [],
            "per_dim_max": np.max(chunk_arr, axis=0).tolist() if len(chunk_arr) else [],
        },
        "mujoco_action": {
            "shape": list(mujoco_arr.shape),
            "finite": bool(np.isfinite(mujoco_arr).all()),
            "min": float(np.min(mujoco_arr)) if mujoco_arr.size else 0.0,
            "max": float(np.max(mujoco_arr)) if mujoco_arr.size else 0.0,
            "mean": float(np.mean(mujoco_arr)) if mujoco_arr.size else 0.0,
            "first": mujoco_arr[0].tolist() if len(mujoco_arr) else [],
            "last": mujoco_arr[-1].tolist() if len(mujoco_arr) else [],
            "per_dim_min": np.min(mujoco_arr, axis=0).tolist() if len(mujoco_arr) else [],
            "per_dim_max": np.max(mujoco_arr, axis=0).tolist() if len(mujoco_arr) else [],
        },
        "adapter_input_outside_count": stat(input_outside_counts),
        "adapter_output_saturation_count": stat(output_saturation_counts),
        "adapter_input_outside_by_joint": input_outside_by_joint,
        "adapter_output_saturation_by_joint": output_saturation_by_joint,
        "adapter_input_clip_abs_sum_by_joint": input_clip_abs_sum_by_joint,
        "adapter_input_clip_abs_max_by_joint": input_clip_abs_max_by_joint,
    }
    return queued, record


def run_rollout(args: argparse.Namespace) -> dict[str, Any]:
    adapter_selftest = run_self_test()
    policy_bundle = load_policy_bundle(args)
    cfg = policy_bundle["cfg"]
    torch = policy_bundle["torch"]
    adapter = SO101MotorMuJoCoAdapter(action_motor_range=action_motor_range_preset(args.adapter_preset))
    env = SO101MuJoCoEnv(
        scene_path=args.scene,
        control_dt=args.sim_steps_per_control * 0.002,
        apply_wrist_roll_offset=False,
    )

    reset_start = time.perf_counter()
    initial_obs = env.reset(seed=args.seed, settle_steps=args.settle_steps)
    reset_elapsed_s = time.perf_counter() - reset_start
    initial_cubes = {name: initial_obs["cubes"][name]["xyz"] for name in CUBE_NAMES}

    queue: list[QueueAction] = []
    chunk_records: list[dict[str, Any]] = []
    history_tail: list[dict[str, Any]] = []
    queue_lengths: list[float] = []
    action_ages: list[float] = []
    action_jump_l2: list[float] = []
    action_jump_max_abs: list[float] = []
    joint_delta_max: list[float] = []
    contact_counts: list[float] = []
    cube_displacements_step: list[float] = []
    sim_step_times: list[float] = []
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

    rollout_start = time.perf_counter()
    for step in range(args.control_steps):
        request_started = False
        if len(queue) <= args.refresh_threshold:
            requested, record = request_hybrid_action_chunk(
                step=step,
                chunk_id=next_chunk_id,
                env=env,
                adapter=adapter,
                policy_bundle=policy_bundle,
                args=args,
            )
            queue.extend(requested)
            chunk_records.append(record)
            next_chunk_id += 1
            request_started = True

        if not queue:
            starvation_count += 1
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

        sim_step_start = time.perf_counter()
        _, metrics = env.step(item.mujoco_action, nsteps=args.sim_steps_per_control)
        sim_step_times.append(time.perf_counter() - sim_step_start)
        queue_lengths.append(float(len(queue)))
        joint_delta_max.append(float(metrics["joint_delta_abs"]["max"]))
        contact_counts.append(float(metrics["contacts"]["count"]))
        cube_displacements_step.append(float(max(metrics["cube_displacement"].values())))
        env_saturation_total += int(metrics["action"]["saturation_count"])

        if step >= args.control_steps - args.history_tail:
            history_tail.append(
                {
                    "step": step,
                    "request_started": request_started,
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
            )
        previous_action = item

    rollout_elapsed_s = time.perf_counter() - rollout_start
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
    route_action_drifts = [chunk["action_route_vs_raw"] for chunk in chunk_records]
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
            "image_feature_order": [key for key in cfg.image_features if key in cfg.input_features],
        },
        "policy_load": policy_bundle["policy_load"],
        "cuda_memory": cuda_memory_summary(torch),
        "adapter_selftest": adapter_selftest["checks"],
        "adapter_contract": adapter.contract(),
        "env": {
            "model_summary": model_summary,
            "initial_observation": initial_obs,
            "reset_elapsed_s": reset_elapsed_s,
            "apply_wrist_roll_offset": False,
        },
        "live_hybrid": {
            "runner_python": str(args.runner_python),
            "runner_checkpoint": str(args.runner_checkpoint),
            "post_layernorm_weights": str(args.post_layernorm_weights),
            "dd_prefix": args.dd_prefix,
            "hybrid_workdir": str(args.hybrid_workdir),
            "suffix_warmup_runs": args.suffix_warmup_runs,
            "uses_preexported_g110_layer1_npz": False,
            "uses_live_mujoco_rendered_images": True,
            "uses_hybrid_tokens_for_executed_queue": True,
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
            "adapter_preset": args.adapter_preset,
            "model_request_count": len(chunk_records),
            "chunks": chunk_records,
            "rollout_elapsed_s": rollout_elapsed_s,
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
            "action_route_vs_raw_max_abs": stat([float(item["max_abs"]) for item in route_action_drifts]),
            "action_route_vs_raw_relative_l2": stat([float(item["relative_l2"]) for item in route_action_drifts]),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    checks = report["checks"]
    lines = [
        "# G113 SO101 Live Hybrid/NPU Rollout Smoke",
        "",
        f"Generated: `{report['generated_at_utc']}` on `{report['host']}`",
        "",
        "## Result",
        "",
    ]
    for key, value in checks.items():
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

    smoke = report["rollout_smoke"]
    rollout = smoke["rollout"]
    hybrid = smoke["live_hybrid"]
    timings = [chunk["timing"] for chunk in rollout["chunks"]]
    lines += [
        "",
        "## Live Hybrid Route",
        "",
        f"- uses pre-exported G110 layer1 NPZ: `{hybrid['uses_preexported_g110_layer1_npz']}`",
        f"- uses live MuJoCo rendered images: `{hybrid['uses_live_mujoco_rendered_images']}`",
        f"- executed queue uses hybrid tokens: `{hybrid['uses_hybrid_tokens_for_executed_queue']}`",
        f"- DD prefix: `{hybrid['dd_prefix']}`",
        f"- hybrid workdir: `{hybrid['hybrid_workdir']}`",
        "",
        "## Rollout",
        "",
        f"- model request count: `{rollout['model_request_count']}`",
        f"- control steps: `{rollout['control_steps']}`",
        f"- queue starvation: `{rollout['starvation_count']}`",
        f"- action route-vs-raw max_abs: `{rollout['action_route_vs_raw_max_abs']}`",
        f"- action route-vs-raw relative_l2: `{rollout['action_route_vs_raw_relative_l2']}`",
        f"- adapter input outside total: `{rollout['adapter_input_outside_total']}`",
        f"- env saturation total: `{rollout['env_saturation_total']}`",
        f"- final cube displacement: `{rollout['cube_displacement_from_reset']}`",
        f"- live hybrid token timings: `{[round(item['live_hybrid_token_s'], 3) for item in timings]}`",
        f"- route action timings: `{[round(item['route_action_s'], 3) for item in timings]}`",
        "",
        "## Interpretation",
        "",
        "This is a live integration smoke: MuJoCo-rendered top/wrist images produce live layer1 tensors, the SO101 G47 hybrid/NPU runner produces SigLIP tokens, projected hybrid tokens enter the Pi0.5 action path, and the resulting action queue drives MuJoCo.",
        "It is still not a task-success, whole-system power, or optimized production-latency result.",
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
        final_image_stats = rollout["rollout"]["final_image_stats"]
        final_images_nonblank = all(stats["sum"] > 0 for stats in final_image_stats.values())
        chunks = rollout["rollout"]["chunks"]
        action_finite = rollout["rollout"]["action_values_finite"]
        checks = {
            "g95_baseline_pass": bool(g95["checks"]["overall_pass"]),
            "selected_candidate_matches_g95": args.repo_id == g95["repo_id"],
            "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": bool(rollout["adapter_selftest"]["overall_pass"]),
            "all_keys_loaded": bool(rollout["policy_load"]["all_keys_loaded"]),
            "no_preexported_g110_layer1_npz_dependency": not rollout["live_hybrid"]["uses_preexported_g110_layer1_npz"],
            "live_rendered_images_used": bool(rollout["live_hybrid"]["uses_live_mujoco_rendered_images"]),
            "hybrid_tokens_used_for_executed_queue": bool(rollout["live_hybrid"]["uses_hybrid_tokens_for_executed_queue"]),
            "closed_loop_completed": rollout["rollout"]["control_steps"] == args.control_steps,
            "model_request_count_ok": rollout["rollout"]["model_request_count"] >= 1,
            "no_queue_starvation": rollout["rollout"]["starvation_count"] == 0,
            "action_values_finite": bool(action_finite),
            "final_images_nonblank": bool(final_images_nonblank),
            "timing_recorded": bool(chunks) and all(chunk["timing"]["live_hybrid_token_s"] >= 0.0 for chunk in chunks),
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
                "rollout_smoke": rollout,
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
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": False,
            "all_keys_loaded": False,
            "no_preexported_g110_layer1_npz_dependency": False,
            "live_rendered_images_used": False,
            "hybrid_tokens_used_for_executed_queue": False,
            "closed_loop_completed": False,
            "model_request_count_ok": False,
            "no_queue_starvation": False,
            "action_values_finite": False,
            "final_images_nonblank": False,
            "timing_recorded": False,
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
