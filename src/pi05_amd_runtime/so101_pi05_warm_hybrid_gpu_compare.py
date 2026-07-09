#!/usr/bin/env python3
"""G68.42 warm SO101 hybrid/NPU vs pure-GPU live comparison smoke."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import time
import traceback
import types
from dataclasses import asdict
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .so101_motor_mujoco_adapter import ACTION_RANGE_PRESETS, JOINT_NAMES, SO101MotorMuJoCoAdapter, action_motor_range_preset, run_self_test
from .so101_mujoco_env import AVAILABLE_CAMERAS, CUBE_NAMES, DEFAULT_SCENE, SO101MuJoCoEnv
from .so101_pi05_candidate_model_smoke import DEFAULT_G95_JSON, DEFAULT_LOCAL_DIR, DEFAULT_REPO, LARGE_WEIGHT_FILE, cuda_memory_summary, runtime_probe
from .so101_pi05_candidate_processor_smoke import jsonable, make_candidate_observation, tensor_summary
from .so101_pi05_exact_siglip_reference_export import compare_arrays, export_image_reference, load_policy_bundle, sample_actions_with_optional_projected_overrides, set_torch_seed
from .so101_pi05_live_hybrid_rollout_smoke import QueueAction, add_joint_bool_counts, add_joint_float_values, stat, vector_dict, zero_joint_counts, zero_joint_values
from .so101_pi05_prefix_cache_runtime import to_numpy_f32
from .vision_runtime import WarmSO101SiglipRuntime


DEFAULT_JSON_OUT = pathlib.Path("reports/pi05_g114_so101_warm_hybrid_gpu_compare_20260705.json")
DEFAULT_MD_OUT = pathlib.Path("reports/pi05_g114_so101_warm_hybrid_gpu_compare_20260705.md")
DEFAULT_RUNNER_CHECKPOINT = pathlib.Path(
    "external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors"
)
DEFAULT_POST_LN = pathlib.Path("reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz")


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
    parser.add_argument("--noise-seed", type=int, default=114000)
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
    parser.add_argument("--runner-checkpoint", type=pathlib.Path, default=DEFAULT_RUNNER_CHECKPOINT)
    parser.add_argument("--post-layernorm-weights", type=pathlib.Path, default=DEFAULT_POST_LN)
    parser.add_argument("--dd-prefix", default="reports/so101_amd_npu_dd_siglip")
    parser.add_argument("--lib", default="build/libamd_siglip_kernels.so")
    parser.add_argument("--report-label", default="G114")
    parser.add_argument(
        "--action-cache-keyword-mode",
        choices=["source", "legacy"],
        default="source",
        help="source uses current PiGemma source; legacy temporarily restores the old attention cache keyword behavior for action baseline checks.",
    )
    parser.add_argument("--json-out", type=pathlib.Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=pathlib.Path, default=DEFAULT_MD_OUT)
    return parser.parse_args()


def apply_action_cache_keyword_mode(policy: Any, mode: str) -> dict[str, Any]:
    if mode == "source":
        return {
            "cache_keyword_mode": mode,
            "temporary_patch_applied": False,
            "patched_layer_count": 0,
            "restore": [],
        }
    if mode != "legacy":
        raise ValueError(f"unsupported action cache keyword mode: {mode}")

    from lerobot.policies.pi_gemma import _gated_residual

    patched_layers = []
    originals = []
    models = [
        policy.model.paligemma_with_expert.paligemma.model.language_model,
        policy.model.paligemma_with_expert.gemma_expert.model,
    ]

    def make_forward(layer: Any):
        def legacy_forward(
            self: Any,
            hidden_states: Any,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_values: Any = None,
            use_cache: bool = False,
            cache_position: Any = None,
            position_embeddings: Any = None,
            adarms_cond: Any = None,
            **kwargs: Any,
        ) -> Any:
            residual = hidden_states
            hidden_states, gate = self.input_layernorm(hidden_states, cond=adarms_cond)
            hidden_states, _ = self.self_attn(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = _gated_residual(residual, hidden_states, gate)

            residual = hidden_states
            hidden_states, gate = self.post_attention_layernorm(hidden_states, cond=adarms_cond)
            hidden_states = self.mlp(hidden_states)
            hidden_states = _gated_residual(residual, hidden_states, gate)
            return hidden_states

        return types.MethodType(legacy_forward, layer)

    for model_name, model in zip(["paligemma_language_model", "gemma_expert_model"], models, strict=True):
        for idx, layer in enumerate(model.layers):
            originals.append((layer, layer.forward))
            layer.forward = make_forward(layer)
            patched_layers.append({"model": model_name, "layer": idx})

    return {
        "cache_keyword_mode": mode,
        "temporary_patch_applied": True,
        "patched_layer_count": len(patched_layers),
        "patched_layers": patched_layers,
        "restore": originals,
    }


def restore_action_cache_keyword_mode(patch_record: dict[str, Any]) -> None:
    for layer, original in patch_record.get("restore", []):
        layer.forward = original


def action_cache_keyword_mode_summary(patch_record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in patch_record.items()
        if key != "restore"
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
    return to_numpy_f32(actions), captured, elapsed_s


def request_compare_chunk(
    *,
    step: int,
    chunk_id: int,
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    policy_bundle: dict[str, Any],
    runtime: WarmSO101SiglipRuntime,
    args: argparse.Namespace,
) -> tuple[list[QueueAction], dict[str, Any]]:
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
    feature_checks: dict[str, Any] = {}
    warm_runtime_t0 = time.perf_counter()
    for image_idx, feature_key in enumerate(image_feature_order):
        exact = export_image_reference(torch=torch, policy=policy, image=images[image_idx])
        exact_siglip = to_numpy_f32(exact["siglip_output"])
        layer1 = to_numpy_f32(exact["layer1_output_hybrid"])
        hybrid_siglip, hybrid_record = runtime.run_hybrid(layer1, exact_siglip=exact_siglip)
        pure_siglip, pure_record = runtime.run_pure_gpu(layer1, exact_siglip=exact_siglip)
        with torch.inference_mode():
            hybrid_projected = projector(torch.as_tensor(hybrid_siglip, device=args.device, dtype=projector_dtype)).detach()
            pure_projected = projector(torch.as_tensor(pure_siglip, device=args.device, dtype=projector_dtype)).detach()
        exact_overrides[image_idx] = exact["projected_output"].detach()
        hybrid_overrides[image_idx] = hybrid_projected
        pure_gpu_overrides[image_idx] = pure_projected
        exact_projected_np = to_numpy_f32(exact["projected_output"])
        hybrid_projected_np = to_numpy_f32(hybrid_projected)
        pure_projected_np = to_numpy_f32(pure_projected)
        feature_checks[feature_key] = {
            "exact_siglip_summary": np_stats(exact_siglip),
            "hybrid_siglip_summary": np_stats(hybrid_siglip),
            "pure_gpu_siglip_summary": np_stats(pure_siglip),
            "hybrid_siglip_vs_exact": compare_arrays(hybrid_siglip, exact_siglip),
            "pure_gpu_siglip_vs_exact": compare_arrays(pure_siglip, exact_siglip),
            "hybrid_siglip_vs_pure_gpu": compare_arrays(hybrid_siglip, pure_siglip),
            "hybrid_projected_vs_exact": compare_arrays(hybrid_projected_np, exact_projected_np),
            "pure_gpu_projected_vs_exact": compare_arrays(pure_projected_np, exact_projected_np),
            "hybrid_projected_vs_pure_gpu": compare_arrays(hybrid_projected_np, pure_projected_np),
            "hybrid_runtime": hybrid_record,
            "pure_gpu_runtime": pure_record,
        }
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    warm_runtime_s = time.perf_counter() - warm_runtime_t0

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

    motor_t0 = time.perf_counter()
    hybrid_motor_tensor = postprocessor(torch.as_tensor(hybrid_action, device=args.device))
    pure_motor_tensor = postprocessor(torch.as_tensor(pure_gpu_action, device=args.device))
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    postprocess_s = time.perf_counter() - motor_t0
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

    hybrid_motor = motor_actions[None, ...].astype(np.float32)
    pure_motor = pure_motor_actions[None, ...].astype(np.float32)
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
    record = {
        "chunk_id": chunk_id,
        "request_step": step,
        "queued_actions": len(queued),
        "observation": obs_meta,
        "timing": {
            "render_s": obs_meta["render_elapsed_s"],
            "preprocess_s": preprocess_s,
            "warm_runtime_s": warm_runtime_s,
            "raw_action_s": raw_action_s,
            "exact_action_s": exact_action_s,
            "hybrid_action_s": hybrid_action_s,
            "pure_gpu_action_s": pure_gpu_action_s,
            "postprocess_s": postprocess_s,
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
    return queued, record


def run_rollout(args: argparse.Namespace) -> dict[str, Any]:
    adapter_selftest = run_self_test()
    policy_bundle = load_policy_bundle(args)
    action_runtime_patch = apply_action_cache_keyword_mode(policy_bundle["policy"], args.action_cache_keyword_mode)
    action_runtime_summary = action_cache_keyword_mode_summary(action_runtime_patch)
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

    with WarmSO101SiglipRuntime(
        checkpoint=args.runner_checkpoint,
        post_layernorm_weights=args.post_layernorm_weights,
        dd_prefix=args.dd_prefix,
        lib_path=args.lib,
    ) as runtime:
        runtime_setup = runtime.setup_summary()
        rollout_start = time.perf_counter()
        for step in range(args.control_steps):
            request_started = False
            if len(queue) <= args.refresh_threshold:
                requested, record = request_compare_chunk(
                    step=step,
                    chunk_id=next_chunk_id,
                    env=env,
                    adapter=adapter,
                    policy_bundle=policy_bundle,
                    runtime=runtime,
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
    restore_action_cache_keyword_mode(action_runtime_patch)

    final_cube_displacement_from_reset = {}
    for name in CUBE_NAMES:
        before_xyz = np.asarray(initial_cubes[name], dtype=np.float64)
        after_xyz = np.asarray(final_obs["cubes"][name]["xyz"], dtype=np.float64)
        final_cube_displacement_from_reset[name] = float(np.linalg.norm(after_xyz - before_xyz))

    action_finite = all(chunk["motor_action"]["finite"] and chunk["mujoco_action"]["finite"] for chunk in chunk_records)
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
            "action_cache_keyword_mode": args.action_cache_keyword_mode,
        },
        "policy_load": policy_bundle["policy_load"],
        "cuda_memory": cuda_memory_summary(torch),
        "action_runtime": action_runtime_summary,
        "adapter_selftest": adapter_selftest["checks"],
        "adapter_contract": adapter.contract(),
        "runtime_setup": runtime_setup,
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
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    label = report.get("report_label", "G114")
    lines = [
        f"# {label} SO101 Warm Hybrid/NPU vs Pure-GPU Compare",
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
    smoke = report["rollout_smoke"]
    setup = smoke["runtime_setup"]
    action_runtime = smoke["action_runtime"]
    rollout = smoke["rollout"]
    chunk = rollout["chunks"][0]
    lines += [
        "",
        "## Action Runtime",
        "",
        f"- cache keyword mode: `{action_runtime['cache_keyword_mode']}`",
        f"- temporary patch applied: `{action_runtime['temporary_patch_applied']}`",
        f"- patched layer count: `{action_runtime['patched_layer_count']}`",
        "",
        "## Warm Runtime",
        "",
        f"- init wall ms: `{setup['init_wall_ms']}`",
        f"- weights load ms: `{setup['weights_load_ms']}`",
        f"- linear cache setup ms: `{setup['linear_cache_setup_ms']}`",
        f"- DD session wall ms: `{setup['dd_session_wall_ms']}`",
        f"- cached linear entries: `{setup['linear_cache_entries']}`",
        "",
        "## Live Chunk",
        "",
        f"- warm runtime seconds: `{chunk['timing']['warm_runtime_s']}`",
        f"- hybrid action seconds: `{chunk['timing']['hybrid_action_s']}`",
        f"- pure GPU action seconds: `{chunk['timing']['pure_gpu_action_s']}`",
        f"- action hybrid-vs-raw: `{chunk['action_hybrid_vs_raw']}`",
        f"- action pure-GPU-vs-raw: `{chunk['action_pure_gpu_vs_raw']}`",
        f"- action hybrid-vs-pure-GPU: `{chunk['action_hybrid_vs_pure_gpu']}`",
        f"- motor hybrid-vs-pure-GPU: `{chunk['motor_hybrid_vs_pure_gpu']}`",
        "",
        "## Rollout",
        "",
        f"- control steps: `{rollout['control_steps']}`",
        f"- queue starvation: `{rollout['starvation_count']}`",
        f"- adapter input outside total: `{rollout['adapter_input_outside_total']}`",
        f"- env saturation total: `{rollout['env_saturation_total']}`",
        "",
        "## Interpretation",
        "",
        "This compares warm in-process SO101 G47 hybrid/NPU and pure-GPU SigLIP routes under the same live observation/action/rollout harness.",
        "It removes the one-subprocess-per-image overhead from G113, but it is still a one-chunk smoke, not a final production latency or power result.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "host": os.uname().nodename,
        "runtime": runtime_probe(),
        "report_label": args.report_label,
        "repo_id": args.repo_id,
        "run_args": vars(args),
    }
    try:
        g95 = json.loads(args.g95_json.read_text(encoding="utf-8"))
        rollout = run_rollout(args)
        final_image_stats = rollout["rollout"]["final_image_stats"]
        final_images_nonblank = all(stats["sum"] > 0 for stats in final_image_stats.values())
        chunks = rollout["rollout"]["chunks"]
        checks = {
            "g95_baseline_pass": bool(g95["checks"]["overall_pass"]),
            "selected_candidate_matches_g95": args.repo_id == g95["repo_id"],
            "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": bool(rollout["adapter_selftest"]["overall_pass"]),
            "all_keys_loaded": bool(rollout["policy_load"]["all_keys_loaded"]),
            "warm_runtime_initialized": bool(rollout["runtime_setup"]["init_wall_ms"] > 0.0),
            "dd_sessions_preloaded": bool(rollout["runtime_setup"]["dd_session_wall_ms"] > 0.0),
            "linear_weights_cached": int(rollout["runtime_setup"]["linear_cache_entries"]) >= 150,
            "closed_loop_completed": rollout["rollout"]["control_steps"] == args.control_steps,
            "model_request_count_ok": rollout["rollout"]["model_request_count"] >= 1,
            "no_queue_starvation": rollout["rollout"]["starvation_count"] == 0,
            "action_values_finite": bool(rollout["rollout"]["action_values_finite"]),
            "final_images_nonblank": bool(final_images_nonblank),
            "hybrid_and_pure_gpu_compared": bool(chunks) and "action_hybrid_vs_pure_gpu" in chunks[0],
            "action_runtime_mode_recorded": rollout["action_runtime"]["cache_keyword_mode"] == args.action_cache_keyword_mode,
            "legacy_action_patch_applied_if_requested": (
                args.action_cache_keyword_mode != "legacy"
                or (
                    bool(rollout["action_runtime"]["temporary_patch_applied"])
                    and int(rollout["action_runtime"]["patched_layer_count"]) == 36
                )
            ),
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
            "warm_runtime_initialized": False,
            "dd_sessions_preloaded": False,
            "linear_weights_cached": False,
            "closed_loop_completed": False,
            "model_request_count_ok": False,
            "no_queue_starvation": False,
            "action_values_finite": False,
            "final_images_nonblank": False,
            "hybrid_and_pure_gpu_compared": False,
            "action_runtime_mode_recorded": False,
            "legacy_action_patch_applied_if_requested": False,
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
