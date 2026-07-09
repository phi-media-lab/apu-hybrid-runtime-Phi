#!/usr/bin/env python3
"""G68.26/G96 candidate SO101 Pi0.5 full model smoke."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import platform
import resource
import sys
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
from .so101_mujoco_env import DEFAULT_SCENE, SO101MuJoCoEnv  # noqa: E402
from .so101_pi05_candidate_processor_smoke import (  # noqa: E402
    DEFAULT_G94_JSON,
    DEFAULT_LOCAL_DIR,
    DEFAULT_REPO,
    LARGE_WEIGHT_FILE,
    LEROBOT_SRC,
    add_lerobot_source,
    expected_size_by_file,
    fetch_candidate_small_files,
    jsonable,
    make_candidate_observation,
    tensor_summary,
)


DEFAULT_G95_JSON = Path("reports/pi05_g95_zkxuerb_pi05_so101_pick_cube_processor_smoke_20260705.json")
DEFAULT_JSON_OUT = Path("reports/pi05_g96_zkxuerb_pi05_so101_pick_cube_model_smoke_20260705.json")
DEFAULT_MD_OUT = Path("reports/pi05_g96_zkxuerb_pi05_so101_pick_cube_model_smoke_20260705.md")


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
            x = torch.randn(16, 16, device="cuda", dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize()
            probe["gpu_basic_matmul_ok"] = True
            probe["gpu_basic_matmul_mean"] = float(y.float().mean().detach().cpu())
        else:
            probe["gpu_basic_matmul_ok"] = False
            probe["gpu_basic_matmul_error"] = "torch.cuda.is_available() is false"
    except Exception as exc:  # noqa: BLE001 - diagnostic script
        probe["gpu_basic_matmul_ok"] = False
        probe["gpu_basic_matmul_error"] = f"{type(exc).__name__}: {exc}"
    return probe


def load_candidate_processors(
    local_dir: Path,
    *,
    device: str,
    num_inference_steps: int | None,
) -> dict[str, Any]:
    add_lerobot_source()

    import torch

    import lerobot.policies.pi05.configuration_pi05  # noqa: F401
    import lerobot.policies.pi05.processor_pi05  # noqa: F401
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    config_overrides = ["--device", device, "--compile_model", "false"]
    if num_inference_steps is not None:
        config_overrides += ["--num_inference_steps", str(num_inference_steps)]

    cfg = PreTrainedConfig.from_pretrained(
        local_dir,
        local_files_only=True,
        cli_overrides=config_overrides,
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


def fetch_model_weight(*, repo_id: str, local_dir: Path, g94: dict[str, Any]) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    expected_sizes = expected_size_by_file(g94)
    expected_size = expected_sizes.get(LARGE_WEIGHT_FILE)
    lfs_oid = None
    xet_hash = None
    for item in g94.get("tree", {}).get("items", []):
        if item.get("path") == LARGE_WEIGHT_FILE:
            lfs_oid = item.get("lfs", {}).get("oid")
            xet_hash = item.get("xetHash")
            break

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    target = local_dir / LARGE_WEIGHT_FILE
    source = "cached"
    if not target.exists() or target.stat().st_size == 0:
        source = "downloaded"
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=LARGE_WEIGHT_FILE,
                repo_type="model",
                local_dir=str(local_dir),
                token=token,
            )
        )
        if downloaded.exists():
            target = downloaded

    size = target.stat().st_size if target.exists() else -1
    return {
        "path": str(target),
        "present": target.exists(),
        "source": source,
        "size": int(size),
        "expected_size": expected_size,
        "matches_g94_tree_size": expected_size is None or size == expected_size,
        "g94_lfs_oid": lfs_oid,
        "g94_xet_hash": xet_hash,
    }


def cuda_memory_summary(torch: Any) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    out: dict[str, Any] = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        out["mem_get_info_free_bytes"] = int(free_bytes)
        out["mem_get_info_total_bytes"] = int(total_bytes)
    except Exception as exc:  # noqa: BLE001 - optional diagnostic
        out["mem_get_info_error"] = f"{type(exc).__name__}: {exc}"
    return out


def process_tensor_summaries(processed: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    summaries: dict[str, Any] = {}
    finite = []
    for key, value in processed.items():
        summary = tensor_summary(value)
        if summary is not None:
            summaries[key] = summary
            finite.append(bool(summary["finite"]))
    return summaries, bool(all(finite))


def run_model_smoke(args: argparse.Namespace) -> dict[str, Any]:
    add_lerobot_source()

    import torch

    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    bundle = load_candidate_processors(
        args.local_dir,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
    )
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
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    preprocess_elapsed_s = time.perf_counter() - preprocess_start
    processed_tensor_summary, processed_finite = process_tensor_summaries(processed)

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

    infer_start = time.perf_counter()
    with torch.inference_mode():
        normalized_actions = policy.predict_action_chunk(processed)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_elapsed_s = time.perf_counter() - infer_start

    post_start = time.perf_counter()
    unnormalized_actions = postprocessor(normalized_actions)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    post_elapsed_s = time.perf_counter() - post_start

    normalized_summary = tensor_summary(normalized_actions)
    unnormalized_summary = tensor_summary(unnormalized_actions)
    unnormalized_cpu = unnormalized_actions.detach().cpu().float()
    action_finite = bool(normalized_summary["finite"] and unnormalized_summary["finite"])

    visual_keys = [
        key for key, feature in cfg.input_features.items() if getattr(feature.type, "value", feature.type) == "VISUAL"
    ]
    return {
        "local_dir": str(args.local_dir),
        "model_weight_path": str(args.local_dir / LARGE_WEIGHT_FILE),
        "model_weights_present": (args.local_dir / LARGE_WEIGHT_FILE).exists(),
        "lerobot_src": str(LEROBOT_SRC),
        "config": {
            "type": cfg.type,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "compile_model": bool(cfg.compile_model),
            "compile_mode": cfg.compile_mode,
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
        "processed_tensors_finite": processed_finite,
        "task_prompt_after_preprocessor": processed.get("task", [""])[0] if isinstance(processed.get("task"), list) else "",
        "policy_load": {
            "elapsed_s": load_elapsed_s,
            "all_keys_loaded": "All keys loaded successfully!" in load_log,
            "loaded_state_dict": "Loaded state dict from model.safetensors" in load_log,
            "returned_without_weights": "Returning model without loading pretrained weights" in load_log,
            "log_tail": load_log.splitlines()[-20:],
        },
        "timing": {
            "preprocess_s": preprocess_elapsed_s,
            "policy_load_s": load_elapsed_s,
            "predict_action_chunk_s": infer_elapsed_s,
            "postprocess_s": post_elapsed_s,
        },
        "cuda_memory": cuda_memory_summary(torch),
        "process_memory": {
            "ru_maxrss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
        "normalized_action_summary": normalized_summary,
        "unnormalized_action_summary": unnormalized_summary,
        "action_values_finite": action_finite,
        "unnormalized_action_first": [float(value) for value in unnormalized_cpu[0, 0].tolist()],
        "unnormalized_action_last": [float(value) for value in unnormalized_cpu[0, -1].tolist()],
        "unnormalized_action_per_dim_min": [
            float(value) for value in unnormalized_cpu.amin(dim=(0, 1)).tolist()
        ],
        "unnormalized_action_per_dim_max": [
            float(value) for value in unnormalized_cpu.amax(dim=(0, 1)).tolist()
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    checks = report["checks"]
    runtime = report["runtime"]
    lines = [
        "# G96 Candidate SO101 Pi0.5 Full Model Smoke",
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
        "## Runtime",
        "",
        f"- Python: `{runtime.get('python')}`",
        f"- torch: `{runtime.get('torch_version')}`",
        f"- HIP: `{runtime.get('torch_version_hip')}`",
        f"- MuJoCo: `{runtime.get('mujoco_version')}`",
        f"- device 0: `{runtime.get('torch_device_0')}`",
        f"- GPU matmul: `{runtime.get('gpu_basic_matmul_ok')}`",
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

    smoke = report["model_smoke"]
    obs = smoke["candidate_observation"]
    first_action = ", ".join(f"{value:.6g}" for value in smoke["unnormalized_action_first"])
    last_action = ", ".join(f"{value:.6g}" for value in smoke["unnormalized_action_last"])
    lines += [
        "## Model",
        "",
        f"- repo: `{report['repo_id']}`",
        f"- local dir: `{smoke['local_dir']}`",
        f"- model weight: `{report['model_weight']}`",
        f"- dtype/device: `{smoke['config']['dtype']}` / `{smoke['config']['device']}`",
        f"- chunk/action steps: `{smoke['config']['chunk_size']}` / `{smoke['config']['n_action_steps']}`",
        f"- inference steps: `{smoke['config']['num_inference_steps']}`",
        f"- state/action shape: `{smoke['config']['state_shape']}` / `{smoke['config']['action_shape']}`",
        f"- visual keys: `{smoke['config']['visual_keys']}`",
        f"- visual shapes: `{smoke['config']['visual_shapes']}`",
        "",
        "## Observation Adapter",
        "",
        f"- task: `{report['run_args']['task']}`",
        f"- camera mapping: `{obs['camera_mapping']}`",
        f"- top camera status: `{obs['top_camera_status']}`",
        f"- render size HxW: `{obs['render_size_hw']}`",
        f"- observation shapes: `{obs['observation_shapes']}`",
        "",
        "## Load And Inference",
        "",
        f"- state dict loaded: `{smoke['policy_load']['loaded_state_dict']}`",
        f"- all keys loaded: `{smoke['policy_load']['all_keys_loaded']}`",
        f"- returned without weights: `{smoke['policy_load']['returned_without_weights']}`",
        f"- timing preprocess/load/infer/post: `{smoke['timing']['preprocess_s']:.6f}s / {smoke['timing']['policy_load_s']:.3f}s / {smoke['timing']['predict_action_chunk_s']:.3f}s / {smoke['timing']['postprocess_s']:.6f}s`",
        f"- cuda memory: `{smoke['cuda_memory']}`",
        f"- process ru_maxrss_kb: `{smoke['process_memory']['ru_maxrss_kb']}`",
        "",
        "## Action Output",
        "",
        f"- normalized action summary: `{smoke['normalized_action_summary']}`",
        f"- unnormalized action summary: `{smoke['unnormalized_action_summary']}`",
        f"- first unnormalized action: `{first_action}`",
        f"- last unnormalized action: `{last_action}`",
        "",
        "## Interpretation",
        "",
        "G68.26 validates a single candidate model inference path on the local ROCm/gfx1150 runtime.",
        "It still does not prove closed-loop policy quality: top remains a side-camera stand-in and no rollout/contact/lift gate is run here.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--g94-json", type=Path, default=DEFAULT_G94_JSON)
    parser.add_argument("--g95-json", type=Path, default=DEFAULT_G95_JSON)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--settle-steps", type=int, default=500)
    parser.add_argument("--sim-steps-per-control", type=int, default=17)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--top-camera", choices=["side", "wrist"], default="side")
    parser.add_argument("--wrist-camera", choices=["side", "wrist"], default="wrist")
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
            "num_inference_steps": args.num_inference_steps,
            "seed": args.seed,
            "settle_steps": args.settle_steps,
            "sim_steps_per_control": args.sim_steps_per_control,
            "render_width": args.render_width,
            "render_height": args.render_height,
            "top_camera": args.top_camera,
            "wrist_camera": args.wrist_camera,
            "task": args.task,
            "adapter_preset": args.adapter_preset,
        },
    }
    try:
        g94 = json.loads(args.g94_json.read_text(encoding="utf-8"))
        g95 = json.loads(args.g95_json.read_text(encoding="utf-8"))
        small_files = fetch_candidate_small_files(
            repo_id=args.repo_id,
            local_dir=args.local_dir,
            max_small_file_bytes=args.max_small_file_bytes,
            g94=g94,
        )
        model_weight = fetch_model_weight(repo_id=args.repo_id, local_dir=args.local_dir, g94=g94)
        smoke = run_model_smoke(args)
        processed = smoke["processed_tensor_summary"]
        raw_image_stats = smoke["candidate_observation"]["raw_image_stats"]
        observation_shapes = smoke["candidate_observation"]["observation_shapes"]
        action_shape = smoke["unnormalized_action_summary"]["shape"]
        checks = {
            "g95_baseline_pass": bool(g95["checks"]["overall_pass"]),
            "selected_candidate_matches_g95": args.repo_id == g95["repo_id"],
            "candidate_small_files_present": all(
                item["present"] and item["size_within_limit"] and item["matches_g94_tree_size"]
                for item in small_files["files"].values()
            ),
            "model_weights_present": bool(model_weight["present"]),
            "model_weight_size_matches_g94": bool(model_weight["matches_g94_tree_size"]),
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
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
            "preprocessor_smoke_ok": "observation.language.tokens" in processed
            and processed.get("observation.images.top", {}).get("shape") == [1, 3, args.render_height, args.render_width]
            and processed.get("observation.images.wrist", {}).get("shape")
            == [1, 3, args.render_height, args.render_width]
            and processed.get("observation.state", {}).get("shape") == [1, 6],
            "policy_state_dict_loaded": bool(smoke["policy_load"]["loaded_state_dict"]),
            "all_keys_loaded": bool(smoke["policy_load"]["all_keys_loaded"]),
            "did_not_return_without_weights": not bool(smoke["policy_load"]["returned_without_weights"]),
            "action_chunk_ok": action_shape == [1, 50, 6],
            "action_values_finite": bool(smoke["action_values_finite"]),
            "timing_recorded": all(value >= 0.0 for value in smoke["timing"].values()),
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
                "g95_baseline": {
                    "path": str(args.g95_json),
                    "overall_pass": bool(g95["checks"]["overall_pass"]),
                    "repo_id": g95["repo_id"],
                },
                "small_files": small_files,
                "model_weight": model_weight,
                "model_smoke": smoke,
                "checks": checks,
            }
        )
    except Exception as exc:  # noqa: BLE001 - preserve report for failure triage
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc().splitlines(),
        }
        model_path = args.local_dir / LARGE_WEIGHT_FILE
        report["checks"] = {
            "g95_baseline_pass": False,
            "selected_candidate_matches_g95": False,
            "candidate_small_files_present": False,
            "model_weights_present": model_path.exists(),
            "model_weight_size_matches_g94": False,
            "gpu_basic_matmul_ok": bool(report["runtime"].get("gpu_basic_matmul_ok")),
            "config_loaded": False,
            "adapter_selftest_ok": False,
            "candidate_observation_keys": False,
            "candidate_render_shape": False,
            "rendered_images_nonblank": False,
            "preprocessor_smoke_ok": False,
            "policy_state_dict_loaded": False,
            "all_keys_loaded": False,
            "did_not_return_without_weights": False,
            "action_chunk_ok": False,
            "action_values_finite": False,
            "timing_recorded": False,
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
