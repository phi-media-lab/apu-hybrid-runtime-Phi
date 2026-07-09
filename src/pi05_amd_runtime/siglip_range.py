"""Run a SigLIP layer range with mixed FP32/DD blocks, then optional AMD DD suffix."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np


S = 256
H = 1152

MODE_KEYS = ("qkv", "out", "fc1", "fc2")


def stat(x: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(x)),
        "mean": float(np.mean(x)),
        "p5": float(np.percentile(x, 5)),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }


def compare(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    gf = got.reshape(got.shape[0], -1).astype(np.float32)
    rf = ref.reshape(ref.shape[0], -1).astype(np.float32)
    diff = gf - rf
    cosine = np.sum(gf * rf, axis=1) / np.maximum(np.linalg.norm(gf, axis=1) * np.linalg.norm(rf, axis=1), 1e-12)
    rel_l2 = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(rf, axis=1), 1e-12)
    return {
        "cosine": stat(cosine),
        "relative_l2": stat(rel_l2),
        "abs_diff": stat(np.abs(diff).reshape(-1)),
        "per_item": [
            {
                "cosine": float(cosine[i]),
                "relative_l2": float(rel_l2[i]),
            }
            for i in range(got.shape[0])
        ],
    }


def apply_post_layernorm(x: np.ndarray, weights_npz: str) -> np.ndarray:
    weights = np.load(weights_npz)
    weight = weights["weight"].astype(np.float32)
    bias = weights["bias"].astype(np.float32)
    x = x.astype(np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (((x - mean) / np.sqrt(var + 1e-6)) * weight.reshape(1, 1, -1) + bias.reshape(1, 1, -1)).astype(np.float32)


def qkv_paths(layer: int) -> tuple[str, str]:
    base = f"reports/amd_npu_dd_siglip_l{layer}_qkv_p4352_proj_real/partitioned"
    return (
        f"{base}/siglip_l{layer}_qkv_p4352_proj_real_dd.onnx",
        f"{base}/cache",
    )


def subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    package_root = pathlib.Path(__file__).resolve().parents[1]
    if (package_root / "pi05_amd_runtime").exists():
        current = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(package_root) if not current else f"{package_root}{os.pathsep}{current}"
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--input-key", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--ref-probe", required=True)
    parser.add_argument("--ref-index", type=int, default=-1)
    parser.add_argument("--start-layer", type=int, default=2)
    parser.add_argument("--end-layer", type=int, default=15)
    parser.add_argument("--qkv-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument("--out-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument("--fc1-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument("--fc2-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument(
        "--policy-json",
        default="",
        help=(
            "Optional per-layer mode policy. Accepts either a direct mapping "
            "like {'2': {'qkv': 'fp32', ...}} or {'layers': {...}, "
            "'default_modes': {...}}."
        ),
    )
    parser.add_argument(
        "--attention-impl",
        choices=["fused", "fused_loop", "parallel", "reference", "score_ref_av"],
        default="fused",
    )
    parser.add_argument("--linear-iters", type=int, default=1)
    parser.add_argument("--linear-impl", choices=["binary", "inprocess", "cached"], default="binary")
    parser.add_argument("--run-suffix", action="store_true")
    parser.add_argument("--suffix-end-layer", type=int, default=26)
    parser.add_argument("--post-layernorm-weights", default="reports/pi05_siglip_post_layernorm_weights_20260703.npz")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args()


def global_modes(args: argparse.Namespace) -> dict[str, str]:
    return {
        "qkv": args.qkv_mode,
        "out": args.out_mode,
        "fc1": args.fc1_mode,
        "fc2": args.fc2_mode,
    }


def validate_modes(modes: dict[str, str], context: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in MODE_KEYS:
        value = modes.get(key)
        if value not in {"fp32", "dd"}:
            raise ValueError(f"{context}: {key} mode must be fp32 or dd, got {value!r}")
        out[key] = value
    return out


def load_policy(args: argparse.Namespace) -> tuple[str | None, dict[str, dict[str, str]]]:
    default = validate_modes(global_modes(args), "global modes")
    if not args.policy_json:
        return None, {}

    path = pathlib.Path(args.policy_json)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("--policy-json must contain a JSON object")

    default_raw = raw.get("default_modes", default)
    if not isinstance(default_raw, dict):
        raise ValueError("policy default_modes must be an object")
    default_modes = validate_modes({**default, **default_raw}, "policy default_modes")

    layers_raw = raw.get("layers", raw)
    if not isinstance(layers_raw, dict):
        raise ValueError("policy layers must be an object")

    per_layer: dict[str, dict[str, str]] = {}
    for layer in range(args.start_layer, args.end_layer + 1):
        layer_key = str(layer)
        layer_raw = layers_raw.get(layer_key, {})
        if not isinstance(layer_raw, dict):
            raise ValueError(f"policy layer {layer_key} must be an object")
        per_layer[layer_key] = validate_modes({**default_modes, **layer_raw}, f"policy layer {layer_key}")
    return str(path), per_layer


def run_cmd(cmd: list[str], log_path: pathlib.Path, reuse: bool, outputs: list[pathlib.Path]) -> None:
    if reuse and all(path.exists() for path in outputs):
        return
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=subprocess_env())


def run_mixed_layer(
    args: argparse.Namespace,
    layer: int,
    modes: dict[str, str],
    input_npz: pathlib.Path,
    input_key: str,
    input_index: int,
    output_json: pathlib.Path,
    output_npz: pathlib.Path,
    log_path: pathlib.Path,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "pi05_amd_runtime.siglip_block",
        "--layer",
        str(layer),
        "--probe",
        str(input_npz),
        "--input-key",
        input_key,
        "--index",
        str(input_index),
        "--no-compare",
        "--linear-iters",
        str(args.linear_iters),
        "--linear-impl",
        args.linear_impl,
        "--qkv-mode",
        modes["qkv"],
        "--out-mode",
        modes["out"],
        "--fc1-mode",
        modes["fc1"],
        "--fc2-mode",
        modes["fc2"],
        "--attention-impl",
        args.attention_impl,
        "--output-json",
        str(output_json),
        "--output-npz",
        str(output_npz),
    ]
    run_cmd(cmd, log_path, args.reuse_existing, [output_json, output_npz])


def run_dd_layer(
    args: argparse.Namespace,
    layer: int,
    input_npz: pathlib.Path,
    input_key: str,
    input_index: int,
    output_json: pathlib.Path,
    output_npz: pathlib.Path,
    log_path: pathlib.Path,
) -> None:
    qkv_model, qkv_cache = qkv_paths(layer)
    cmd = [
        sys.executable,
        "-m",
        "pi05_amd_runtime.npu_block_runner",
        "--layer",
        str(layer),
        "--probe",
        str(input_npz),
        "--input-key",
        input_key,
        "--index",
        str(input_index),
        "--no-compare",
        "--attention",
        "pack",
        "--persistent",
        "--runs",
        "1",
        "--qkv-model",
        qkv_model,
        "--qkv-cache",
        qkv_cache,
        "--output-json",
        str(output_json),
        "--output-npz",
        str(output_npz),
    ]
    run_cmd(cmd, log_path, args.reuse_existing, [output_json, output_npz])


def read_timing(path: pathlib.Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    timings = data.get("timings", {})
    return {
        "steps_total_ms": float(timings.get("steps_total_ms", timings.get("oneblock_steps_sum_ms", 0.0))),
        "linear_total_ms": float(timings.get("linear_total_ms", 0.0)),
        "dd_total_ms": float(timings.get("dd_total_ms", 0.0)),
        "gpu_glue_total_ms": float(timings.get("gpu_glue_total_ms", 0.0)),
        "cpu_total_ms": float(timings.get("cpu_total_ms", 0.0)),
    }


def main() -> None:
    args = parse_args()
    if args.start_layer < 0 or args.end_layer >= 27 or args.start_layer > args.end_layer:
        raise ValueError(f"invalid range {args.start_layer}-{args.end_layer}")
    if args.run_suffix and args.end_layer >= args.suffix_end_layer:
        raise ValueError("--run-suffix requires end-layer < suffix-end-layer")

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_index = args.index if args.ref_index < 0 else args.ref_index
    policy_json, per_layer_modes = load_policy(args)
    default_modes = validate_modes(global_modes(args), "global modes")
    if not per_layer_modes:
        per_layer_modes = {
            str(layer): default_modes.copy()
            for layer in range(args.start_layer, args.end_layer + 1)
        }

    range_entries: dict[str, dict[str, str]] = {}
    input_npz = pathlib.Path(args.input_npz)
    input_key = args.input_key
    input_index = args.index
    for layer in range(args.start_layer, args.end_layer + 1):
        layer_modes = per_layer_modes[str(layer)]
        output_json = out_dir / f"layer{layer}_mixed.json"
        output_npz = out_dir / f"layer{layer}_mixed.npz"
        log_path = out_dir / f"layer{layer}_mixed.log"
        run_mixed_layer(args, layer, layer_modes, input_npz, input_key, input_index, output_json, output_npz, log_path)
        range_entries[str(layer)] = {
            "json": str(output_json),
            "npz": str(output_npz),
            "log": str(log_path),
            "modes": dict(layer_modes),
        }
        input_npz = output_npz
        input_key = "full_hybrid_output"
        input_index = 0

    range_output_npz = input_npz
    range_output = np.load(range_output_npz)["full_hybrid_output"].astype(np.float32)
    ref_probe = np.load(args.ref_probe)
    comparisons: dict[str, Any] = {}
    ref_end_key = f"layer{args.end_layer}_output"
    if ref_end_key in ref_probe:
        comparisons[ref_end_key] = compare(range_output, ref_probe[ref_end_key][ref_index : ref_index + 1].astype(np.float32))

    suffix_entries: dict[str, dict[str, str]] = {}
    final_npz = None
    if args.run_suffix:
        for layer in range(args.end_layer + 1, args.suffix_end_layer + 1):
            output_json = out_dir / f"layer{layer}_suffix_dd.json"
            output_npz = out_dir / f"layer{layer}_suffix_dd.npz"
            log_path = out_dir / f"layer{layer}_suffix_dd.log"
            run_dd_layer(args, layer, input_npz, input_key, input_index, output_json, output_npz, log_path)
            suffix_entries[str(layer)] = {"json": str(output_json), "npz": str(output_npz), "log": str(log_path)}
            input_npz = output_npz
            input_key = "full_hybrid_output"
            input_index = 0

        layer26 = np.load(input_npz)["layer26_output_hybrid"].astype(np.float32)
        final = apply_post_layernorm(layer26, args.post_layernorm_weights)
        final_npz_path = out_dir / "siglip_output_mixed_range_suffix.npz"
        np.savez_compressed(
            final_npz_path,
            siglip_output_mixed=final,
            layer26_output_mixed=layer26,
            **{f"layer{args.end_layer}_output_mixed": range_output},
        )
        final_npz = str(final_npz_path)
        if "layer26_output" in ref_probe:
            comparisons["layer26_output"] = compare(layer26, ref_probe["layer26_output"][ref_index : ref_index + 1].astype(np.float32))
        if "siglip_output" in ref_probe:
            comparisons["siglip_output"] = compare(final, ref_probe["siglip_output"][ref_index : ref_index + 1].astype(np.float32))

    range_timings = {layer: read_timing(pathlib.Path(entry["json"])) for layer, entry in range_entries.items()}
    suffix_timings = {layer: read_timing(pathlib.Path(entry["json"])) for layer, entry in suffix_entries.items()}
    range_steps = sum(t["steps_total_ms"] for t in range_timings.values())
    suffix_steps = sum(t["steps_total_ms"] for t in suffix_timings.values())
    summary = {
        "purpose": "Mixed AMD-side SigLIP range smoke from an existing input activation, optionally followed by AMD DD suffix.",
        "input_npz": args.input_npz,
        "input_key": args.input_key,
        "index": args.index,
        "ref_probe": args.ref_probe,
        "ref_index": ref_index,
        "range": [args.start_layer, args.end_layer],
        "run_suffix": args.run_suffix,
        "suffix_end_layer": args.suffix_end_layer if args.run_suffix else None,
        "modes": default_modes,
        "policy_json": policy_json,
        "per_layer_modes": per_layer_modes,
        "attention_impl": args.attention_impl,
        "linear_iters": args.linear_iters,
        "linear_impl": args.linear_impl,
        "output_dir": str(out_dir),
        "range_entries": range_entries,
        "suffix_entries": suffix_entries,
        "final_npz": final_npz,
        "comparisons": comparisons,
        "timing_summary": {
            "range_steps_total_ms": float(range_steps),
            "suffix_steps_total_ms": float(suffix_steps),
            "range_plus_suffix_steps_total_ms": float(range_steps + suffix_steps),
            "range_timings": range_timings,
            "suffix_timings": suffix_timings,
        },
    }
    summary_path = pathlib.Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        "modes": summary["modes"],
        "range": summary["range"],
        "run_suffix": args.run_suffix,
        "range_plus_suffix_steps_total_ms": summary["timing_summary"]["range_plus_suffix_steps_total_ms"],
        "policy_json": policy_json,
        "comparisons": {
            name: {
                "cosine_mean": comp["cosine"]["mean"],
                "relative_l2_mean": comp["relative_l2"]["mean"],
            }
            for name, comp in comparisons.items()
        },
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
