#!/usr/bin/env python3
"""G68.25/G95 candidate SO101 Pi0.5 observation adapter and processor smoke."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .so101_motor_mujoco_adapter import (  # noqa: E402
    ACTION_RANGE_PRESETS,
    JOINT_NAMES,
    SO101MotorMuJoCoAdapter,
    action_motor_range_preset,
    run_self_test,
)
from .so101_mujoco_env import AVAILABLE_CAMERAS, DEFAULT_SCENE, SO101MuJoCoEnv  # noqa: E402


LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC", "external/lerobot/src"))
DEFAULT_REPO = "zkxuerb/pi05_so101_pick_cube_v1_expert_only"
DEFAULT_LOCAL_DIR = Path("external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only")
DEFAULT_G94_JSON = Path("reports/pi05_g94_zkxuerb_pi05_so101_pick_cube_contract_probe_20260705.json")
DEFAULT_JSON_OUT = Path("reports/pi05_g95_zkxuerb_pi05_so101_pick_cube_processor_smoke_20260705.json")
DEFAULT_MD_OUT = Path("reports/pi05_g95_zkxuerb_pi05_so101_pick_cube_processor_smoke_20260705.md")
LARGE_WEIGHT_FILE = "model.safetensors"
SMALL_FILES = (
    "README.md",
    "config.json",
    "policy_preprocessor.json",
    "policy_preprocessor_step_2_normalizer_processor.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    "train_config.json",
)


def add_lerobot_source() -> None:
    if LEROBOT_SRC.exists() and str(LEROBOT_SRC) not in sys.path:
        sys.path.insert(0, str(LEROBOT_SRC))


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_stats(images: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, image in images.items():
        out[name] = {
            "shape": list(image.shape),
            "dtype": str(image.dtype),
            "sum": int(image.sum()),
            "nonzero_ratio": float(np.count_nonzero(image) / image.size),
            "mean": float(np.mean(image)),
            "std": float(np.std(image)),
        }
    return out


def to_model_image(image_hwc_uint8: np.ndarray) -> np.ndarray:
    return np.asarray(image_hwc_uint8, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0


def tensor_summary(value: Any) -> dict[str, Any] | None:
    if not (hasattr(value, "detach") and hasattr(value, "cpu")):
        return None
    tensor = value.detach()
    float_tensor = tensor.float()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite": bool(float_tensor.isfinite().all().detach().cpu()),
        "min": float(float_tensor.min().detach().cpu()) if tensor.numel() else 0.0,
        "max": float(float_tensor.max().detach().cpu()) if tensor.numel() else 0.0,
        "mean": float(float_tensor.mean().detach().cpu()) if tensor.numel() else 0.0,
    }


def runtime_probe() -> dict[str, Any]:
    probe: dict[str, Any] = {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
    }
    try:
        import mujoco
        import torch

        probe.update(
            {
                "mujoco_version": mujoco.__version__,
                "torch_import": True,
                "torch_version": torch.__version__,
                "torch_cuda_is_available": bool(torch.cuda.is_available()),
                "torch_version_cuda": getattr(torch.version, "cuda", None),
                "torch_version_hip": getattr(torch.version, "hip", None),
            }
        )
        if torch.cuda.is_available():
            probe["torch_device_0"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001 - diagnostic script
        probe["runtime_error"] = f"{type(exc).__name__}: {exc}"
    return probe


def expected_size_by_file(g94: dict[str, Any]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for item in g94.get("tree", {}).get("items", []):
        path = item.get("path")
        size = item.get("size")
        if isinstance(path, str) and isinstance(size, int):
            sizes[path] = size
    return sizes


def fetch_candidate_small_files(
    *,
    repo_id: str,
    local_dir: Path,
    max_small_file_bytes: int,
    g94: dict[str, Any],
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    expected_sizes = expected_size_by_file(g94)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    manifest: dict[str, Any] = {}
    for filename in SMALL_FILES:
        target = local_dir / filename
        source = "cached"
        if not target.exists() or target.stat().st_size == 0:
            source = "downloaded"
            downloaded = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="model",
                    local_dir=str(local_dir),
                    token=token,
                )
            )
            if downloaded != target and downloaded.exists():
                target = downloaded
        size = target.stat().st_size if target.exists() else -1
        expected_size = expected_sizes.get(filename)
        manifest[filename] = {
            "path": str(target),
            "present": target.exists(),
            "source": source,
            "size": int(size),
            "expected_size": expected_size,
            "size_within_limit": 0 <= size <= max_small_file_bytes,
            "matches_g94_tree_size": expected_size is None or size == expected_size,
            "sha256": sha256_file(target) if target.exists() else None,
        }
    return {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
        "files": manifest,
        "large_weight_local_path": str(local_dir / LARGE_WEIGHT_FILE),
        "large_weight_present": (local_dir / LARGE_WEIGHT_FILE).exists(),
    }


def load_candidate_processors(local_dir: Path, device: str) -> dict[str, Any]:
    add_lerobot_source()

    import torch

    import lerobot.policies.pi05.configuration_pi05  # noqa: F401
    import lerobot.policies.pi05.processor_pi05  # noqa: F401
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(
        local_dir,
        local_files_only=True,
        cli_overrides=["--device", device, "--compile_model", "false"],
    )
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        str(local_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return {
        "torch": torch,
        "cfg": cfg,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
    }


def make_candidate_observation(
    env: SO101MuJoCoEnv,
    adapter: SO101MotorMuJoCoAdapter,
    *,
    width: int,
    height: int,
    task: str,
    top_camera: str,
    wrist_camera: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    obs = env.observe()
    render_start = time.perf_counter()
    camera_names = tuple(dict.fromkeys((top_camera, wrist_camera)))
    images = env.render_observation(cameras=camera_names, width=width, height=height)
    render_elapsed_s = time.perf_counter() - render_start
    state_conversion = adapter.mujoco_state_to_motor_state(obs["state"])
    motor_state = np.asarray([state_conversion.output[joint] for joint in JOINT_NAMES], dtype=np.float32)
    observation = {
        "observation.state": motor_state[None, :],
        "observation.images.top": to_model_image(images[top_camera]),
        "observation.images.wrist": to_model_image(images[wrist_camera]),
        "task": [task],
    }
    meta = {
        "sim_time": obs["time"],
        "render_elapsed_s": render_elapsed_s,
        "render_size_hw": [height, width],
        "mujoco_state": obs["state"],
        "motor_state": motor_state.tolist(),
        "state_adapter": state_conversion.as_dict(),
        "raw_image_stats": image_stats(images),
        "observation_shapes": {
            key: list(value.shape) for key, value in observation.items() if isinstance(value, np.ndarray)
        },
        "camera_mapping": {
            "observation.images.top": top_camera,
            "observation.images.wrist": wrist_camera,
        },
        "top_camera_status": {
            "side": "side_free_camera_stand_in",
            "top": "true_top_free_camera",
            "wrist": "direct_wrist_debug_view",
        }[top_camera],
        "contacts": obs["contacts"],
    }
    return observation, meta


def processor_smoke(args: argparse.Namespace, local_dir: Path) -> dict[str, Any]:
    bundle = load_candidate_processors(local_dir, args.device)
    torch = bundle["torch"]
    cfg = bundle["cfg"]
    preprocessor = bundle["preprocessor"]
    postprocessor = bundle["postprocessor"]

    adapter_selftest = run_self_test()
    adapter = SO101MotorMuJoCoAdapter(action_motor_range=action_motor_range_preset(args.adapter_preset))
    env = SO101MuJoCoEnv(
        scene_path=args.scene,
        control_dt=args.sim_steps_per_control * 0.002,
        apply_wrist_roll_offset=False,
    )
    reset_start = time.perf_counter()
    initial_obs = env.reset(seed=args.seed, settle_steps=args.settle_steps)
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
    preprocess_elapsed_s = time.perf_counter() - preprocess_start

    action_dim = int(cfg.output_features["action"].shape[0])
    zero_action = torch.zeros((1, int(cfg.chunk_size), action_dim), dtype=torch.float32)
    postprocess_start = time.perf_counter()
    unnormalized = postprocessor(zero_action)
    postprocess_elapsed_s = time.perf_counter() - postprocess_start

    processed_tensor_summary = {}
    finite_tensors = []
    for key, value in processed.items():
        summary = tensor_summary(value)
        if summary is not None:
            processed_tensor_summary[key] = summary
            finite_tensors.append(bool(summary["finite"]))

    action_summary = tensor_summary(unnormalized)
    if action_summary is not None:
        finite_tensors.append(bool(action_summary["finite"]))

    visual_keys = [
        key for key, feature in cfg.input_features.items() if getattr(feature.type, "value", feature.type) == "VISUAL"
    ]
    return {
        "local_dir": str(local_dir),
        "lerobot_src": str(LEROBOT_SRC),
        "config": {
            "type": cfg.type,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "compile_model": bool(cfg.compile_model),
            "chunk_size": int(cfg.chunk_size),
            "n_action_steps": int(cfg.n_action_steps),
            "num_inference_steps": int(cfg.num_inference_steps),
            "max_state_dim": int(cfg.max_state_dim),
            "max_action_dim": int(cfg.max_action_dim),
            "state_shape": list(cfg.input_features["observation.state"].shape),
            "action_shape": list(cfg.output_features["action"].shape),
            "action_feature_names": list(cfg.action_feature_names or []),
            "visual_keys": visual_keys,
            "visual_shapes": {key: list(cfg.input_features[key].shape) for key in visual_keys},
            "image_resolution": list(cfg.image_resolution),
            "empty_cameras": int(cfg.empty_cameras),
            "normalization_mapping": {str(key): str(value) for key, value in cfg.normalization_mapping.items()},
        },
        "preprocessor_steps": [type(step).__name__ for step in preprocessor.steps],
        "postprocessor_steps": [type(step).__name__ for step in postprocessor.steps],
        "adapter_selftest": adapter_selftest["checks"],
        "adapter_contract": adapter.contract(),
        "env": {
            "model_summary": model_summary,
            "initial_observation": initial_obs,
            "reset_elapsed_s": reset_elapsed_s,
            "apply_wrist_roll_offset": False,
        },
        "candidate_observation": obs_meta,
        "processed_tensor_summary": processed_tensor_summary,
        "task_prompt_after_preprocessor": processed.get("task", [""])[0] if isinstance(processed.get("task"), list) else "",
        "timing": {
            "preprocess_s": preprocess_elapsed_s,
            "postprocess_s": postprocess_elapsed_s,
        },
        "postprocessed_zero_action": {
            **(action_summary or {}),
            "first_action": [float(value) for value in unnormalized[0, 0].detach().cpu().tolist()],
            "last_action": [float(value) for value in unnormalized[0, -1].detach().cpu().tolist()],
        },
        "finite_tensors": bool(all(finite_tensors)),
    }


def render_markdown(report: dict[str, Any]) -> str:
    checks = report["checks"]
    lines = [
        "# G95 Candidate SO101 Pi0.5 Processor Smoke",
        "",
        f"Generated: `{report['generated_at_utc']}` on `{report['host']}`",
        "",
        "## Result",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")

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

    smoke = report["processor_smoke"]
    obs = smoke["candidate_observation"]
    zero = smoke["postprocessed_zero_action"]
    first_action = ", ".join(f"{value:.6g}" for value in zero["first_action"])
    lines += [
        "## Candidate",
        "",
        f"- repo: `{report['repo_id']}`",
        f"- local small dir: `{report['small_files']['local_dir']}`",
        f"- large model present in small dir: `{report['small_files']['large_weight_present']}`",
        f"- config type: `{smoke['config']['type']}`",
        f"- state/action shape: `{smoke['config']['state_shape']}` / `{smoke['config']['action_shape']}`",
        f"- chunk/action steps: `{smoke['config']['chunk_size']}` / `{smoke['config']['n_action_steps']}`",
        f"- visual keys: `{smoke['config']['visual_keys']}`",
        f"- visual shapes: `{smoke['config']['visual_shapes']}`",
        f"- image_resolution: `{smoke['config']['image_resolution']}`",
        "",
        "## Observation Adapter",
        "",
        f"- task: `{report['run_args']['task']}`",
        f"- camera mapping: `{obs['camera_mapping']}`",
        f"- top camera status: `{obs['top_camera_status']}`",
        f"- render size HxW: `{obs['render_size_hw']}`",
        f"- observation shapes: `{obs['observation_shapes']}`",
        f"- image stats: `{obs['raw_image_stats']}`",
        "",
        "## Processor",
        "",
        f"- preprocessor steps: `{smoke['preprocessor_steps']}`",
        f"- postprocessor steps: `{smoke['postprocessor_steps']}`",
        f"- language token shape: `{smoke['processed_tensor_summary']['observation.language.tokens']['shape']}`",
        f"- top tensor shape: `{smoke['processed_tensor_summary']['observation.images.top']['shape']}`",
        f"- wrist tensor shape: `{smoke['processed_tensor_summary']['observation.images.wrist']['shape']}`",
        f"- zero normalized action -> first unnormalized action: `{first_action}`",
        f"- timing preprocess/postprocess: `{smoke['timing']['preprocess_s']:.6f}s / {smoke['timing']['postprocess_s']:.6f}s`",
        "",
        "## Interpretation",
        "",
        "G68.25 validates the candidate-specific observation adapter and saved processor stats without loading model weights.",
        "`observation.images.top` is currently mapped to the side free-camera as an explicit stand-in; this is an interface gate, not a final camera-fidelity claim.",
        "The next gate can fetch the large candidate weights and run a full model smoke only because the small-file processor contract now passes.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--g94-json", type=Path, default=DEFAULT_G94_JSON)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--settle-steps", type=int, default=500)
    parser.add_argument("--sim-steps-per-control", type=int, default=17)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--top-camera", choices=AVAILABLE_CAMERAS, default="side")
    parser.add_argument("--wrist-camera", choices=AVAILABLE_CAMERAS, default="wrist")
    parser.add_argument("--task", default="pick up the cube")
    parser.add_argument("--adapter-preset", choices=sorted(ACTION_RANGE_PRESETS), default="observed_center_scale_p10_g80")
    parser.add_argument("--max-small-file-bytes", type=int, default=20_000_000)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "runtime": runtime_probe(),
        "repo_id": args.repo_id,
        "run_args": {
            "local_dir": str(args.local_dir),
            "scene": str(args.scene),
            "device": args.device,
            "seed": args.seed,
            "settle_steps": args.settle_steps,
            "sim_steps_per_control": args.sim_steps_per_control,
            "render_width": args.render_width,
            "render_height": args.render_height,
            "top_camera": args.top_camera,
            "wrist_camera": args.wrist_camera,
            "task": args.task,
            "adapter_preset": args.adapter_preset,
            "max_small_file_bytes": args.max_small_file_bytes,
        },
    }
    try:
        g94 = json.loads(args.g94_json.read_text(encoding="utf-8"))
        small_files = fetch_candidate_small_files(
            repo_id=args.repo_id,
            local_dir=args.local_dir,
            max_small_file_bytes=args.max_small_file_bytes,
            g94=g94,
        )
        smoke = processor_smoke(args, args.local_dir)
        processed = smoke["processed_tensor_summary"]
        raw_image_stats = smoke["candidate_observation"]["raw_image_stats"]
        observation_shapes = smoke["candidate_observation"]["observation_shapes"]
        checks = {
            "g94_baseline_pass": bool(g94["checks"]["overall_pass"]),
            "selected_candidate_matches_g94": args.repo_id == g94["repo_id"],
            "candidate_small_files_present": all(
                item["present"] and item["size_within_limit"] and item["matches_g94_tree_size"]
                for item in small_files["files"].values()
            ),
            "no_model_weights_downloaded": not bool(small_files["large_weight_present"]),
            "config_loaded": smoke["config"]["type"] == "pi05",
            "adapter_selftest_ok": bool(smoke["adapter_selftest"]["overall_pass"]),
            "candidate_observation_keys": set(observation_shapes) == {
                "observation.state",
                "observation.images.top",
                "observation.images.wrist",
            },
            "candidate_render_shape": all(
                stats["shape"] == [args.render_height, args.render_width, 3]
                for stats in raw_image_stats.values()
            ),
            "rendered_images_nonblank": all(stats["sum"] > 0 for stats in raw_image_stats.values()),
            "preprocessor_loaded": smoke["preprocessor_steps"] == [
                "RenameObservationsProcessorStep",
                "AddBatchDimensionProcessorStep",
                "NormalizerProcessorStep",
                "Pi05PrepareStateTokenizerProcessorStep",
                "TokenizerProcessorStep",
                "DeviceProcessorStep",
            ],
            "postprocessor_loaded": smoke["postprocessor_steps"] == [
                "UnnormalizerProcessorStep",
                "DeviceProcessorStep",
            ],
            "preprocessor_smoke_ok": "observation.language.tokens" in processed
            and processed.get("observation.images.top", {}).get("shape") == [1, 3, args.render_height, args.render_width]
            and processed.get("observation.images.wrist", {}).get("shape")
            == [1, 3, args.render_height, args.render_width]
            and processed.get("observation.state", {}).get("shape") == [1, 6],
            "postprocessor_smoke_ok": smoke["postprocessed_zero_action"]["shape"] == [1, 50, 6],
            "finite_outputs": bool(smoke["finite_tensors"]),
            "overall_pass": False,
        }
        checks["overall_pass"] = all(bool(value) for key, value in checks.items() if key != "overall_pass")
        report.update(
            {
                "g94_baseline": {
                    "path": str(args.g94_json),
                    "overall_pass": bool(g94["checks"]["overall_pass"]),
                    "repo_id": g94["repo_id"],
                },
                "small_files": small_files,
                "processor_smoke": smoke,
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
            "g94_baseline_pass": False,
            "selected_candidate_matches_g94": False,
            "candidate_small_files_present": False,
            "no_model_weights_downloaded": False,
            "config_loaded": False,
            "adapter_selftest_ok": False,
            "candidate_observation_keys": False,
            "candidate_render_shape": False,
            "rendered_images_nonblank": False,
            "preprocessor_loaded": False,
            "postprocessor_loaded": False,
            "preprocessor_smoke_ok": False,
            "postprocessor_smoke_ok": False,
            "finite_outputs": False,
            "overall_pass": False,
        }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown(report) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(args.json_out), "markdown": str(args.md_out), "checks": report["checks"]}, indent=2))
    if not report["checks"]["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
