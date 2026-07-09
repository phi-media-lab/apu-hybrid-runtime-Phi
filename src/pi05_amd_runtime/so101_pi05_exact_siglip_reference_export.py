#!/usr/bin/env python3
"""G68.38 SO101 Pi0.5 exact SigLIP/action reference export.

This is the first gate for rebuilding the G47 hybrid/NPU route under the SO101
checkpoint contract. It does not execute the NPU path. It exports the pure
ROCm/PyTorch SO101 SigLIP boundary tensors that the hybrid runner must match.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .so101_motor_mujoco_adapter import (  # noqa: E402
    ACTION_RANGE_PRESETS,
    SO101MotorMuJoCoAdapter,
    action_motor_range_preset,
    run_self_test,
)
from .so101_mujoco_env import AVAILABLE_CAMERAS, DEFAULT_SCENE, SO101MuJoCoEnv  # noqa: E402
from .so101_pi05_candidate_model_smoke import (  # noqa: E402
    DEFAULT_G95_JSON,
    DEFAULT_LOCAL_DIR,
    DEFAULT_REPO,
    LARGE_WEIGHT_FILE,
    cuda_memory_summary,
    runtime_probe,
)
from .so101_pi05_candidate_processor_smoke import (  # noqa: E402
    add_lerobot_source,
    jsonable,
    make_candidate_observation,
    tensor_summary,
)
from .so101_pi05_prefix_cache_runtime import to_numpy_f32  # noqa: E402


DEFAULT_JSON_OUT = Path("reports/pi05_g110_so101_exact_siglip_reference_export_20260705.json")
DEFAULT_MD_OUT = Path("reports/pi05_g110_so101_exact_siglip_reference_export_20260705.md")
DEFAULT_OUTPUT_PREFIX = Path("reports/pi05_g110_so101_exact_siglip_reference_20260705")


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds contains duplicates: {seeds}")
    return seeds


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


def compare_arrays(lhs: np.ndarray, rhs: np.ndarray) -> dict[str, Any]:
    lhs64 = np.asarray(lhs, dtype=np.float64)
    rhs64 = np.asarray(rhs, dtype=np.float64)
    if lhs64.shape != rhs64.shape:
        return {"shape_match": False, "lhs_shape": list(lhs64.shape), "rhs_shape": list(rhs64.shape)}
    diff = lhs64 - rhs64
    lhs_norm = max(float(np.linalg.norm(lhs64.reshape(-1))), 1e-12)
    rhs_norm = max(float(np.linalg.norm(rhs64.reshape(-1))), 1e-12)
    return {
        "shape_match": True,
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean_abs": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "relative_l2": float(np.linalg.norm(diff.reshape(-1)) / rhs_norm),
        "cosine": float(np.dot(lhs64.reshape(-1), rhs64.reshape(-1)) / (lhs_norm * rhs_norm)),
    }


def aggregate(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [float(record[key]) for record in records if key in record]
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def append_tensor(store: dict[str, list[np.ndarray]], key: str, tensor: Any) -> None:
    store.setdefault(key, []).append(to_numpy_f32(tensor))


def set_torch_seed(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_policy_bundle(args: argparse.Namespace) -> dict[str, Any]:
    add_lerobot_source()

    import torch

    import lerobot.policies.pi05.configuration_pi05  # noqa: F401
    import lerobot.policies.pi05.processor_pi05  # noqa: F401
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    config_overrides = ["--device", args.device, "--compile_model", "false"]
    if args.num_inference_steps is not None:
        config_overrides += ["--num_inference_steps", str(args.num_inference_steps)]
    cfg = PreTrainedConfig.from_pretrained(
        args.local_dir,
        local_files_only=True,
        cli_overrides=config_overrides,
    )
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        str(args.local_dir),
        preprocessor_overrides={"device_processor": {"device": args.device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    load_stdout = io.StringIO()
    load_start = time.perf_counter()
    with contextlib.redirect_stdout(load_stdout):
        policy = PI05Policy.from_pretrained(
            args.local_dir,
            config=cfg,
            local_files_only=True,
            strict=True,
        )
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    load_elapsed_s = time.perf_counter() - load_start
    load_log = load_stdout.getvalue()
    return {
        "torch": torch,
        "cfg": cfg,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "policy": policy,
        "policy_load": {
            "elapsed_s": load_elapsed_s,
            "all_keys_loaded": "All keys loaded successfully!" in load_log,
            "loaded_state_dict": "Loaded state dict from model.safetensors" in load_log,
            "returned_without_weights": "Returning model without loading pretrained weights" in load_log,
            "log_tail": load_log.splitlines()[-20:],
        },
    }


def export_image_reference(
    *,
    torch: Any,
    policy: Any,
    image: Any,
) -> dict[str, Any]:
    pg_model = policy.model.paligemma_with_expert.paligemma.model
    vision_tower = pg_model.vision_tower
    projector = pg_model.multi_modal_projector
    with torch.inference_mode():
        image_f32 = image.to(torch.float32)
        outputs = vision_tower(image_f32, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None or len(hidden_states) < 3:
            raise RuntimeError("vision_tower did not return hidden_states[0..2]")
        siglip_output = outputs.last_hidden_state
        projected_output = projector(siglip_output)
    return {
        "embedding_output": hidden_states[0],
        "layer0_input": hidden_states[0],
        "layer0_output": hidden_states[1],
        "layer1_input": hidden_states[1],
        "layer1_output": hidden_states[2],
        "layer1_output_hybrid": hidden_states[2],
        "siglip_output": siglip_output,
        "projected_output": projected_output,
        "pixel_values": image_f32,
    }


def sample_actions_with_optional_projected_overrides(
    *,
    torch: Any,
    policy: Any,
    images: list[Any],
    img_masks: list[Any],
    tokens: Any,
    masks: Any,
    noise: Any,
    projected_overrides: dict[int, Any] | None,
    num_inference_steps: int | None,
) -> tuple[Any, list[np.ndarray], float]:
    module = policy.model.paligemma_with_expert
    original = module.embed_image
    captured: list[np.ndarray] = []
    call_idx = 0

    def patched_embed_image(img):
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        if projected_overrides is not None and idx in projected_overrides:
            out = projected_overrides[idx].to(device=img.device, dtype=img.dtype)
        else:
            out = original(img)
        captured.append(to_numpy_f32(out))
        return out

    module.embed_image = patched_embed_image
    try:
        if policy.config.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            actions = policy.model.sample_actions(
                images,
                img_masks,
                tokens,
                masks,
                noise=noise,
                num_steps=num_inference_steps,
            )
            original_action_dim = policy.config.output_features["action"].shape[0]
            actions = actions[:, :, :original_action_dim]
        if policy.config.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - start
    finally:
        module.embed_image = original
    return actions, captured, elapsed_s


def run_export(args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_policy_bundle(args)
    torch = bundle["torch"]
    cfg = bundle["cfg"]
    preprocessor = bundle["preprocessor"]
    postprocessor = bundle["postprocessor"]
    policy = bundle["policy"]
    seeds = parse_seeds(args.seeds)

    adapter = SO101MotorMuJoCoAdapter(action_motor_range=action_motor_range_preset(args.adapter_preset))
    adapter_selftest = run_self_test()
    image_feature_order = [key for key in cfg.image_features if key in cfg.input_features]
    feature_stores: dict[str, dict[str, list[np.ndarray]]] = {key: {} for key in image_feature_order}
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    raw_actions: list[np.ndarray] = []
    exact_actions: list[np.ndarray] = []
    raw_motor_actions: list[np.ndarray] = []
    exact_motor_actions: list[np.ndarray] = []

    for sample_index, seed in enumerate(seeds):
        env = SO101MuJoCoEnv(
            scene_path=args.scene,
            control_dt=args.sim_steps_per_control * 0.002,
            apply_wrist_roll_offset=False,
        )
        reset_start = time.perf_counter()
        initial_obs = env.reset(seed=seed, settle_steps=args.settle_steps)
        reset_elapsed_s = time.perf_counter() - reset_start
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

        preprocess_start = time.perf_counter()
        processed = preprocessor(observation)
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        preprocess_elapsed_s = time.perf_counter() - preprocess_start
        images, img_masks = policy._preprocess_images(processed)  # noqa: SLF001
        tokens = processed["observation.language.tokens"]
        masks = processed["observation.language.attention_mask"]

        feature_refs: dict[str, dict[str, Any]] = {}
        projected_overrides: dict[int, Any] = {}
        for image_idx, feature_key in enumerate(image_feature_order):
            refs = export_image_reference(torch=torch, policy=policy, image=images[image_idx])
            feature_refs[feature_key] = refs
            projected_overrides[image_idx] = refs["projected_output"]
            for ref_key, tensor in refs.items():
                append_tensor(feature_stores[feature_key], ref_key, tensor)

        if args.noise == "zeros":
            noise = torch.zeros(
                (1, cfg.chunk_size, cfg.max_action_dim),
                dtype=torch.float32,
                device=args.device,
            )
        else:
            set_torch_seed(torch, args.noise_seed + sample_index)
            noise = policy.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), args.device)

        raw_action, raw_projected, raw_elapsed_s = sample_actions_with_optional_projected_overrides(
            torch=torch,
            policy=policy,
            images=images,
            img_masks=img_masks,
            tokens=tokens,
            masks=masks,
            noise=noise,
            projected_overrides=None,
            num_inference_steps=args.num_inference_steps,
        )
        exact_action, exact_projected, exact_elapsed_s = sample_actions_with_optional_projected_overrides(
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
        raw_motor = postprocessor(raw_action)
        exact_motor = postprocessor(exact_action)

        raw_action_np = to_numpy_f32(raw_action)
        exact_action_np = to_numpy_f32(exact_action)
        raw_motor_np = to_numpy_f32(raw_motor)
        exact_motor_np = to_numpy_f32(exact_motor)
        raw_actions.append(raw_action_np)
        exact_actions.append(exact_action_np)
        raw_motor_actions.append(raw_motor_np)
        exact_motor_actions.append(exact_motor_np)

        feature_checks: dict[str, Any] = {}
        for image_idx, feature_key in enumerate(image_feature_order):
            feature_checks[feature_key] = {
                "projected_direct_vs_raw_embed": compare_arrays(
                    feature_refs[feature_key]["projected_output"].detach().float().cpu().numpy(),
                    raw_projected[image_idx],
                ),
                "projected_injected_vs_direct": compare_arrays(
                    exact_projected[image_idx],
                    feature_refs[feature_key]["projected_output"].detach().float().cpu().numpy(),
                ),
                "siglip_output_summary": np_stats(
                    feature_refs[feature_key]["siglip_output"].detach().float().cpu().numpy()
                ),
                "layer1_output_hybrid_summary": np_stats(
                    feature_refs[feature_key]["layer1_output_hybrid"].detach().float().cpu().numpy()
                ),
            }

        sample_id = f"seed{seed}"
        rows.append(
            {
                "sample_index": sample_index,
                "id": sample_id,
                "seed": seed,
                "task": args.task,
                "top_camera": args.top_camera,
                "wrist_camera": args.wrist_camera,
            }
        )
        records.append(
            {
                "sample_index": sample_index,
                "id": sample_id,
                "seed": seed,
                "reset_elapsed_s": reset_elapsed_s,
                "preprocess_elapsed_s": preprocess_elapsed_s,
                "raw_action_elapsed_s": raw_elapsed_s,
                "exact_injected_action_elapsed_s": exact_elapsed_s,
                "initial_observation": initial_obs,
                "env_model_summary": model_summary,
                "observation_meta": obs_meta,
                "processed_tensor_summary": {
                    key: tensor_summary(value)
                    for key, value in processed.items()
                    if key in {
                        "observation.images.top",
                        "observation.images.wrist",
                        "observation.state",
                        "observation.language.tokens",
                        "observation.language.attention_mask",
                    }
                },
                "feature_checks": feature_checks,
                "action_exact_projected_injection_vs_raw": compare_arrays(exact_action_np, raw_action_np),
                "motor_action_exact_projected_injection_vs_raw": compare_arrays(exact_motor_np, raw_motor_np),
                "raw_action_summary": np_stats(raw_action_np),
                "exact_action_summary": np_stats(exact_action_np),
                "raw_motor_action_summary": np_stats(raw_motor_np),
                "exact_motor_action_summary": np_stats(exact_motor_np),
            }
        )

    output_prefix = args.output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    feature_outputs: dict[str, str] = {}
    feature_summaries: dict[str, Any] = {}
    for feature_key, store in feature_stores.items():
        feature_name = feature_key.rsplit(".", 1)[-1]
        stacked = {key: np.concatenate(values, axis=0) for key, values in store.items()}
        stacked["ids"] = np.asarray([row["id"] for row in rows])
        stacked["seeds"] = np.asarray([row["seed"] for row in rows], dtype=np.int64)
        stacked["feature_key"] = np.asarray([feature_key for _row in rows])
        out_path = output_prefix.with_name(f"{output_prefix.name}_{feature_name}.npz")
        np.savez_compressed(out_path, **stacked)
        feature_outputs[feature_key] = str(out_path)
        feature_summaries[feature_key] = {
            key: np_stats(value)
            for key, value in stacked.items()
            if key not in {"ids", "seeds", "feature_key"}
        }

    action_npz_path = output_prefix.with_name(f"{output_prefix.name}_actions.npz")
    np.savez_compressed(
        action_npz_path,
        raw_actions=np.concatenate(raw_actions, axis=0),
        exact_projected_injected_actions=np.concatenate(exact_actions, axis=0),
        raw_motor_actions=np.concatenate(raw_motor_actions, axis=0),
        exact_projected_injected_motor_actions=np.concatenate(exact_motor_actions, axis=0),
        ids=np.asarray([row["id"] for row in rows]),
        seeds=np.asarray([row["seed"] for row in rows], dtype=np.int64),
        image_feature_order=np.asarray(image_feature_order),
    )

    action_records = [record["action_exact_projected_injection_vs_raw"] for record in records]
    motor_records = [record["motor_action_exact_projected_injection_vs_raw"] for record in records]
    projected_direct_records = [
        feature_check["projected_direct_vs_raw_embed"]
        for record in records
        for feature_check in record["feature_checks"].values()
    ]
    projected_injected_records = [
        feature_check["projected_injected_vs_direct"]
        for record in records
        for feature_check in record["feature_checks"].values()
    ]
    max_projected_direct_diff = max(float(item.get("max_abs", float("inf"))) for item in projected_direct_records)
    max_projected_injected_diff = max(float(item.get("max_abs", float("inf"))) for item in projected_injected_records)
    max_action_diff = max(float(item.get("max_abs", float("inf"))) for item in action_records)
    max_motor_diff = max(float(item.get("max_abs", float("inf"))) for item in motor_records)

    return {
        "repo_id": args.repo_id,
        "local_dir": str(args.local_dir),
        "model_weight_path": str(args.local_dir / LARGE_WEIGHT_FILE),
        "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
        "policy_load": bundle["policy_load"],
        "adapter_selftest": adapter_selftest["checks"],
        "config": {
            "type": cfg.type,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "chunk_size": int(cfg.chunk_size),
            "n_action_steps": int(cfg.n_action_steps),
            "num_inference_steps": int(cfg.num_inference_steps),
            "max_action_dim": int(cfg.max_action_dim),
            "state_shape": list(cfg.input_features["observation.state"].shape),
            "action_shape": list(cfg.output_features["action"].shape),
            "image_feature_order": image_feature_order,
            "image_resolution": list(cfg.image_resolution),
        },
        "run": {
            "seeds": seeds,
            "noise": args.noise,
            "noise_seed": args.noise_seed,
            "task": args.task,
            "top_camera": args.top_camera,
            "wrist_camera": args.wrist_camera,
            "render_size_hw": [args.render_height, args.render_width],
            "settle_steps": args.settle_steps,
            "sim_steps_per_control": args.sim_steps_per_control,
            "adapter_preset": args.adapter_preset,
        },
        "rows": rows,
        "records": records,
        "outputs": {
            "features": feature_outputs,
            "actions": str(action_npz_path),
        },
        "feature_summaries": feature_summaries,
        "aggregate": {
            "action_exact_projected_injection_vs_raw": {
                metric: aggregate(action_records, metric)
                for metric in ("max_abs", "mean_abs", "relative_l2", "cosine")
            },
            "motor_action_exact_projected_injection_vs_raw": {
                metric: aggregate(motor_records, metric)
                for metric in ("max_abs", "mean_abs", "relative_l2", "cosine")
            },
            "projected_direct_vs_raw_embed": {
                metric: aggregate(projected_direct_records, metric)
                for metric in ("max_abs", "mean_abs", "relative_l2", "cosine")
            },
            "projected_injected_vs_direct": {
                metric: aggregate(projected_injected_records, metric)
                for metric in ("max_abs", "mean_abs", "relative_l2", "cosine")
            },
        },
        "max_diffs": {
            "projected_direct_vs_raw_embed": max_projected_direct_diff,
            "projected_injected_vs_direct": max_projected_injected_diff,
            "action_exact_projected_injection_vs_raw": max_action_diff,
            "motor_action_exact_projected_injection_vs_raw": max_motor_diff,
        },
        "cuda_memory": cuda_memory_summary(torch),
    }


def render_markdown(report: dict[str, Any]) -> str:
    checks = report["checks"]
    lines = [
        "# G110 SO101 Exact SigLIP Reference Export",
        "",
        f"Generated: `{report['generated_at_utc']}` on `{report['host']}`",
        "",
        "## Result",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: `{value}`")
    lines += [
        "",
        "## Purpose",
        "",
        "Export the pure ROCm/PyTorch Pi0.5/SO101 SigLIP boundary tensors needed to rebuild the G47 hybrid/NPU route under the SO101 checkpoint contract.",
        "",
    ]
    if "error" in report:
        lines += [
            "## Error",
            "",
            f"- type: `{report['error'].get('type')}`",
            f"- message: `{report['error'].get('message')}`",
            "",
            "```text",
            "\n".join(report["error"].get("traceback", [])[-80:]),
            "```",
            "",
        ]
        return "\n".join(lines)

    export = report["export"]
    lines += [
        "## Runtime",
        "",
        f"- torch: `{report['runtime'].get('torch_version')}`",
        f"- HIP: `{report['runtime'].get('torch_version_hip')}`",
        f"- device: `{report['runtime'].get('torch_device_0')}`",
        f"- policy load: `{export['policy_load']['elapsed_s']:.3f}s`",
        f"- all keys loaded: `{export['policy_load']['all_keys_loaded']}`",
        "",
        "## Exported Inputs",
        "",
        f"- repo: `{export['repo_id']}`",
        f"- local dir: `{export['local_dir']}`",
        f"- image feature order: `{export['config']['image_feature_order']}`",
        f"- seeds: `{export['run']['seeds']}`",
        f"- cameras top/wrist: `{export['run']['top_camera']}` / `{export['run']['wrist_camera']}`",
        f"- noise: `{export['run']['noise']}`",
        "",
        "## Artifacts",
        "",
    ]
    for feature_key, path in export["outputs"]["features"].items():
        lines.append(f"- {feature_key}: `{path}`")
    lines.append(f"- actions: `{export['outputs']['actions']}`")
    lines += [
        "",
        "## Key Metrics",
        "",
        f"- max projected direct-vs-raw-embed diff: `{export['max_diffs']['projected_direct_vs_raw_embed']}`",
        f"- max projected injected-vs-direct diff: `{export['max_diffs']['projected_injected_vs_direct']}`",
        f"- max normalized action exact-injection diff: `{export['max_diffs']['action_exact_projected_injection_vs_raw']}`",
        f"- max motor action exact-injection diff: `{export['max_diffs']['motor_action_exact_projected_injection_vs_raw']}`",
        "",
        "## Interpretation",
        "",
        "G110 exports the SO101 exact reference tensors for the next G47 hybrid/NPU gate. Passing means the pure ROCm baseline can provide layer1_output_hybrid, siglip_output, projected_output, and raw action chunks, and that projected-token injection reproduces the raw action path for the fixed noise used here.",
        "",
        "This does not execute the NPU runner yet and does not claim rollout success or policy quality improvement.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--g95-json", type=Path, default=DEFAULT_G95_JSON)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--seeds", default="125,126,127")
    parser.add_argument("--settle-steps", type=int, default=500)
    parser.add_argument("--sim-steps-per-control", type=int, default=17)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--top-camera", choices=AVAILABLE_CAMERAS, default="top")
    parser.add_argument("--wrist-camera", choices=AVAILABLE_CAMERAS, default="wrist")
    parser.add_argument("--task", default="pick up the cube")
    parser.add_argument("--adapter-preset", choices=sorted(ACTION_RANGE_PRESETS), default="observed_center_scale_p10_g80")
    parser.add_argument("--noise", choices=["zeros", "random"], default="zeros")
    parser.add_argument("--noise-seed", type=int, default=110000)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    parser.add_argument("--zero-drift-atol", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "runtime": runtime_probe(),
        "run_args": {
            "repo_id": args.repo_id,
            "local_dir": str(args.local_dir),
            "g95_json": str(args.g95_json),
            "scene": str(args.scene),
            "device": args.device,
            "num_inference_steps": args.num_inference_steps,
            "seeds": args.seeds,
            "settle_steps": args.settle_steps,
            "sim_steps_per_control": args.sim_steps_per_control,
            "render_width": args.render_width,
            "render_height": args.render_height,
            "top_camera": args.top_camera,
            "wrist_camera": args.wrist_camera,
            "task": args.task,
            "adapter_preset": args.adapter_preset,
            "noise": args.noise,
            "noise_seed": args.noise_seed,
            "output_prefix": str(args.output_prefix),
            "zero_drift_atol": args.zero_drift_atol,
        },
    }
    try:
        g95 = json.loads(args.g95_json.read_text(encoding="utf-8"))
        export = run_export(args)
        expected_feature_keys = {"observation.images.wrist", "observation.images.top"}
        feature_keys = set(export["outputs"]["features"])
        feature_shapes_ok = all(
            summary["layer1_output_hybrid"]["shape"][1:] == [256, 1152]
            and summary["siglip_output"]["shape"][1:] == [256, 1152]
            and summary["projected_output"]["shape"][1:] == [256, 2048]
            for summary in export["feature_summaries"].values()
        )
        checks = {
            "g95_baseline_pass": bool(g95["checks"]["overall_pass"]),
            "selected_candidate_matches_g95": args.repo_id == g95["repo_id"],
            "model_weights_present": bool(export["model_weights_present"]),
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "adapter_selftest_ok": bool(export["adapter_selftest"]["overall_pass"]),
            "policy_state_dict_loaded": bool(export["policy_load"]["loaded_state_dict"]),
            "all_keys_loaded": bool(export["policy_load"]["all_keys_loaded"]),
            "did_not_return_without_weights": not bool(export["policy_load"]["returned_without_weights"]),
            "image_feature_order_is_so101": export["config"]["image_feature_order"]
            == ["observation.images.wrist", "observation.images.top"],
            "feature_outputs_written": feature_keys == expected_feature_keys
            and all(Path(path).exists() for path in export["outputs"]["features"].values()),
            "action_output_written": Path(export["outputs"]["actions"]).exists(),
            "reference_shapes_ok": bool(feature_shapes_ok),
            "projected_direct_matches_raw_embed": export["max_diffs"]["projected_direct_vs_raw_embed"]
            <= args.zero_drift_atol,
            "projected_injection_matches_direct": export["max_diffs"]["projected_injected_vs_direct"]
            <= args.zero_drift_atol,
            "exact_projected_injection_action_zero_drift": export["max_diffs"][
                "action_exact_projected_injection_vs_raw"
            ]
            <= args.zero_drift_atol,
            "exact_projected_injection_motor_zero_drift": export["max_diffs"][
                "motor_action_exact_projected_injection_vs_raw"
            ]
            <= args.zero_drift_atol,
            "next_target_written": True,
            "no_npu_claim_yet": True,
            "no_success_overclaim": True,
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
                "export": export,
                "checks": checks,
                "decision": {
                    "exact_so101_reference_exported": bool(checks["overall_pass"]),
                    "npu_runner_executed": False,
                    "task_success_claim_allowed": False,
                    "deployment_claim_allowed": False,
                    "next_target": "G68.39 adapt G47 hybrid runner to SO101 exact reference tensors",
                },
            }
        )
    except Exception as exc:  # noqa: BLE001 - preserve diagnostic report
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
            "policy_state_dict_loaded": False,
            "all_keys_loaded": False,
            "did_not_return_without_weights": False,
            "image_feature_order_is_so101": False,
            "feature_outputs_written": False,
            "action_output_written": False,
            "reference_shapes_ok": False,
            "projected_direct_matches_raw_embed": False,
            "projected_injection_matches_direct": False,
            "exact_projected_injection_action_zero_drift": False,
            "exact_projected_injection_motor_zero_drift": False,
            "next_target_written": False,
            "no_npu_claim_yet": True,
            "no_success_overclaim": True,
            "overall_pass": False,
        }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    serializable = jsonable(report)
    args.json_out.write_text(json.dumps(serializable, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown(serializable) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(args.json_out), "markdown": str(args.md_out), "checks": serializable["checks"]}, indent=2))
    if not report["checks"]["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
