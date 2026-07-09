#!/usr/bin/env python3
"""Run a mixed SigLIP layer range in one Python process.

This is the first boundary-collapsed runner after G34: it removes the
per-layer Python subprocess and NPZ handoff used by run_amd_gpu_mixed_siglip_range.py.
FP32 Linear can use either the legacy external hipBLAS binary or the in-process
HIP/hipBLAS C ABI.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from .siglip_block import (
    H,
    S,
    add_mib,
    as_f32,
    cache_linear_weight,
    load_block_weights,
    load_dd_handles,
    load_lib,
    ptr,
    run_block,
    summarize_linear_cache_copy_bytes,
)
from .siglip_range import (
    apply_post_layernorm,
    compare,
    global_modes,
    load_policy,
    qkv_paths,
    read_timing,
    validate_modes,
)


MODE_KEYS = ("qkv", "out", "fc1", "fc2")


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
        help="Optional per-layer mode policy in the same format as run_amd_gpu_mixed_siglip_range.py.",
    )
    parser.add_argument(
        "--attention-impl",
        choices=["fused", "fused_loop", "parallel", "reference", "score_ref_av"],
        default="fused",
    )
    parser.add_argument("--linear-iters", type=int, default=1)
    parser.add_argument("--linear-impl", choices=["binary", "inprocess", "cached"], default="binary")
    parser.add_argument("--range-impl", choices=["python", "device_cached_fp32"], default="python")
    parser.add_argument("--run-suffix", action="store_true")
    parser.add_argument("--suffix-impl", choices=["subprocess", "inprocess"], default="subprocess")
    parser.add_argument("--suffix-end-layer", type=int, default=26)
    parser.add_argument("--suffix-warmup-runs", type=int, default=0)
    parser.add_argument("--apply-final-post-layernorm", action="store_true")
    parser.add_argument("--post-layernorm-weights", default="reports/pi05_siglip_post_layernorm_weights_20260703.npz")
    parser.add_argument("--checkpoint", default="models/pi05_modules/vision_encoder_full.safetensors")
    parser.add_argument("--lib", default="build/libamd_siglip_kernels.so")
    parser.add_argument("--linear-binary", default="build/amd_gpu_linear_hipblas")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--save-layer-outputs", action="store_true")
    return parser.parse_args()


def sum_timing(layers: dict[str, dict[str, Any]], key: str) -> float:
    return float(sum(float(entry["timings"].get(key, 0.0)) for entry in layers.values()))


def sum_linear_copy_bytes(layers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "input_h2d_bytes": 0,
        "weight_h2d_bytes": 0,
        "bias_h2d_bytes": 0,
        "output_d2h_bytes": 0,
        "activation_boundary_bytes": 0,
        "weight_boundary_bytes": 0,
        "total_boundary_bytes": 0,
    }
    for entry in layers.values():
        timings = entry.get("timings", {})
        copy_bytes = timings.get("linear_copy_bytes", {}).get("bytes", {})
        for key, value in copy_bytes.items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def sum_gpu_glue_copy_bytes(layers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "input_h2d_bytes": 0,
        "output_d2h_bytes": 0,
        "total_boundary_bytes": 0,
    }
    for entry in layers.values():
        timings = entry.get("timings", {})
        copy_bytes = timings.get("gpu_glue_copy_total_bytes", {}).get("bytes", {})
        for key, value in copy_bytes.items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def sum_dd_copy_bytes(layers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "ort_input_bytes": 0,
        "ort_output_bytes": 0,
        "visible_boundary_bytes": 0,
    }
    for entry in layers.values():
        timings = entry.get("timings", {})
        copy_bytes = timings.get("dd_copy_total_bytes", {}).get("bytes", {})
        for key, value in copy_bytes.items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    package_root = pathlib.Path(__file__).resolve().parents[1]
    if (package_root / "pi05_amd_runtime").exists():
        current = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(package_root) if not current else f"{package_root}{os.pathsep}{current}"
    return env


def run_cmd(cmd: list[str], log_path: pathlib.Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=subprocess_env())


def run_suffix_layer(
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
    run_cmd(cmd, log_path)


def main() -> None:
    args = parse_args()
    if args.start_layer < 0 or args.end_layer >= 27 or args.start_layer > args.end_layer:
        raise ValueError(f"invalid range {args.start_layer}-{args.end_layer}")
    if args.run_suffix and args.end_layer >= args.suffix_end_layer:
        raise ValueError("--run-suffix requires end-layer < suffix-end-layer")
    if args.suffix_warmup_runs < 0:
        raise ValueError("--suffix-warmup-runs must be non-negative")
    if args.suffix_warmup_runs and not (args.run_suffix and args.suffix_impl == "inprocess"):
        raise ValueError("--suffix-warmup-runs requires --run-suffix --suffix-impl inprocess")
    if args.apply_final_post_layernorm and args.run_suffix:
        raise ValueError("--apply-final-post-layernorm is for range-only layer26 runs; suffix already applies post-layernorm")
    if args.apply_final_post_layernorm and args.end_layer != args.suffix_end_layer:
        raise ValueError("--apply-final-post-layernorm requires end-layer == suffix-end-layer")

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
    if args.range_impl == "device_cached_fp32":
        if args.linear_impl != "cached":
            raise ValueError("--range-impl device_cached_fp32 requires --linear-impl cached")
        if args.run_suffix and args.suffix_impl != "inprocess":
            raise ValueError("--range-impl device_cached_fp32 currently supports only in-process suffix runs")
        for layer in range(args.start_layer, args.end_layer + 1):
            modes = per_layer_modes[str(layer)]
            if any(value != "fp32" for value in modes.values()):
                raise ValueError("--range-impl device_cached_fp32 currently supports all-FP32 layers only")
        if args.save_layer_outputs:
            raise ValueError("--range-impl device_cached_fp32 does not support --save-layer-outputs")

    hidden = as_f32(np.load(args.input_npz)[args.input_key][args.index : args.index + 1])
    if hidden.shape != (1, S, H):
        raise ValueError((args.input_key, hidden.shape))

    ckpt = pathlib.Path(args.checkpoint)
    range_layers = list(range(args.start_layer, args.end_layer + 1))
    suffix_layers = list(range(args.end_layer + 1, args.suffix_end_layer + 1)) if args.run_suffix else []
    inprocess_suffix = args.run_suffix and args.suffix_impl == "inprocess"

    load_t0 = time.perf_counter()
    weights_by_layer = {
        layer: load_block_weights(ckpt, layer)
        for layer in range_layers
    }
    weights_load_ms = (time.perf_counter() - load_t0) * 1000.0
    suffix_weights_load_ms = 0.0

    session_t0 = time.perf_counter()
    dd_handles_by_layer: dict[int, dict[str, Any]] = {}
    dd_session_ms_by_layer: dict[str, dict[str, float]] = {}
    dd_modes_by_layer: dict[int, dict[str, str]] = {
        layer: per_layer_modes[str(layer)]
        for layer in range_layers
    }
    for layer in range_layers:
        handles, session_ms = load_dd_handles(layer, dd_modes_by_layer[layer])
        dd_handles_by_layer[layer] = handles
        dd_session_ms_by_layer[str(layer)] = session_ms
    dd_session_wall_ms = (time.perf_counter() - session_t0) * 1000.0
    suffix_dd_session_wall_ms = 0.0

    lib = load_lib(args.lib)
    init_t0 = time.perf_counter()
    ret = lib.siglip_gpu_workspace_init()
    if ret != 0:
        raise RuntimeError(f"workspace init returned {ret}")
    workspace_init_ms = (time.perf_counter() - init_t0) * 1000.0
    linear_cache_slots_by_layer: dict[int, dict[str, int]] = {}
    linear_cache_entries: dict[str, dict[str, Any]] = {}
    linear_cache_setup_ms = 0.0
    if args.linear_impl == "cached":
        cache_t0 = time.perf_counter()
        next_slot = 0
        for layer in range_layers:
            layer_slots: dict[str, int] = {}
            modes = per_layer_modes[str(layer)]
            cache_specs: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = []
            if modes["qkv"] == "fp32":
                cache_specs.extend([("q", weights_by_layer[layer]["q"]), ("k", weights_by_layer[layer]["k"]), ("v", weights_by_layer[layer]["v"])])
            if modes["out"] == "fp32":
                cache_specs.append(("out", weights_by_layer[layer]["out"]))
            if modes["fc1"] == "fp32":
                cache_specs.append(("fc1", weights_by_layer[layer]["fc1"]))
            if modes["fc2"] == "fp32":
                cache_specs.append(("fc2", weights_by_layer[layer]["fc2"]))
            for name, (weight, bias) in cache_specs:
                slot = next_slot
                next_slot += 1
                layer_slots[name] = slot
                cache_key = f"layer{layer}.{name}"
                linear_cache_entries[cache_key] = cache_linear_weight(lib, slot, cache_key, weight, bias)
            linear_cache_slots_by_layer[layer] = layer_slots
        linear_cache_setup_ms = (time.perf_counter() - cache_t0) * 1000.0

    layer_entries: dict[str, dict[str, Any]] = {}
    layer_outputs: dict[str, np.ndarray] = {}
    suffix_entries: dict[str, dict[str, Any]] = {}
    suffix_warmup_entries: list[dict[str, Any]] = []
    suffix_timings: dict[str, dict[str, float]] = {}
    range_output = None
    layer26 = None
    run_t0 = time.perf_counter()
    range_t0 = run_t0
    range_wall_ms = 0.0
    range_device_resident_copy_bytes = add_mib(
        {
            "input_h2d_bytes": 0,
            "layernorm_weight_h2d_bytes": 0,
            "output_d2h_bytes": 0,
            "total_boundary_bytes": 0,
        }
    )
    try:
        with tempfile.TemporaryDirectory(prefix="amd_siglip_inprocess_range_") as td:
            tmp = pathlib.Path(td)
            if args.range_impl == "device_cached_fp32":
                ret = lib.siglip_gpu_hidden_load(ptr(hidden))
                if ret != 0:
                    raise RuntimeError(f"siglip_gpu_hidden_load returned {ret}")
                ln_weight_bytes_total = 0
                for layer in range_layers:
                    layer_t0 = time.perf_counter()
                    weights = weights_by_layer[layer]
                    slots = linear_cache_slots_by_layer[layer]
                    ln1_gamma = as_f32(weights["ln1"][0])
                    ln1_beta = as_f32(weights["ln1"][1])
                    ln2_gamma = as_f32(weights["ln2"][0])
                    ln2_beta = as_f32(weights["ln2"][1])
                    ln_weight_bytes = int(ln1_gamma.nbytes + ln1_beta.nbytes + ln2_gamma.nbytes + ln2_beta.nbytes)
                    ret = lib.siglip_gpu_block_fp32_cached_inplace(
                        ptr(ln1_gamma),
                        ptr(ln1_beta),
                        ptr(ln2_gamma),
                        ptr(ln2_beta),
                        int(slots["q"]),
                        int(slots["k"]),
                        int(slots["v"]),
                        int(slots["out"]),
                        int(slots["fc1"]),
                        int(slots["fc2"]),
                    )
                    block_ms = (time.perf_counter() - layer_t0) * 1000.0
                    if ret != 0:
                        raise RuntimeError(f"siglip_gpu_block_fp32_cached_inplace(layer{layer}) returned {ret}")
                    ln_weight_bytes_total += ln_weight_bytes
                    layer_entries[str(layer)] = {
                        "impl": "device_cached_fp32",
                        "modes": dict(per_layer_modes[str(layer)]),
                        "dd_session_ms": dd_session_ms_by_layer[str(layer)],
                        "wall_ms": block_ms,
                        "timings": {
                            "device_block_ms": float(block_ms),
                            "steps_total_ms": float(block_ms),
                            "block_wall_ms": float(block_ms),
                            "linear_total_ms": 0.0,
                            "dd_total_ms": 0.0,
                            "gpu_glue_total_ms": 0.0,
                            "cpu_total_ms": 0.0,
                            "device_block_copy_bytes": add_mib(
                                {
                                    "input_h2d_bytes": 0,
                                    "layernorm_weight_h2d_bytes": ln_weight_bytes,
                                    "output_d2h_bytes": 0,
                                    "total_boundary_bytes": ln_weight_bytes,
                                }
                            ),
                            "linear_copy_bytes": add_mib(
                                {
                                    "input_h2d_bytes": 0,
                                    "weight_h2d_bytes": 0,
                                    "bias_h2d_bytes": 0,
                                    "output_d2h_bytes": 0,
                                    "activation_boundary_bytes": 0,
                                    "weight_boundary_bytes": 0,
                                    "total_boundary_bytes": 0,
                                }
                            ),
                            "gpu_glue_copy_bytes": {},
                            "gpu_glue_copy_total_bytes": add_mib(
                                {"input_h2d_bytes": 0, "output_d2h_bytes": 0, "total_boundary_bytes": 0}
                            ),
                            "dd_copy_bytes": {},
                            "dd_copy_total_bytes": add_mib(
                                {"ort_input_bytes": 0, "ort_output_bytes": 0, "visible_boundary_bytes": 0}
                            ),
                        },
                    }
                range_output = np.empty((1, S, H), dtype=np.float32)
                ret = lib.siglip_gpu_hidden_read(ptr(range_output))
                if ret != 0:
                    raise RuntimeError(f"siglip_gpu_hidden_read returned {ret}")
                range_device_resident_copy_bytes = add_mib(
                    {
                        "input_h2d_bytes": int(hidden.nbytes),
                        "layernorm_weight_h2d_bytes": int(ln_weight_bytes_total),
                        "output_d2h_bytes": int(range_output.nbytes),
                        "total_boundary_bytes": int(hidden.nbytes + ln_weight_bytes_total + range_output.nbytes),
                    }
                )
                hidden = range_output
                range_wall_ms = (time.perf_counter() - range_t0) * 1000.0
            else:
                for layer in range_layers:
                    layer_t0 = time.perf_counter()
                    full, timings, _ = run_block(
                        layer=layer,
                        hidden=hidden,
                        weights=weights_by_layer[layer],
                        lib=lib,
                        tmp=tmp,
                        modes=per_layer_modes[str(layer)],
                        linear_binary=args.linear_binary,
                        linear_iters=args.linear_iters,
                        linear_impl=args.linear_impl,
                        attention_impl=args.attention_impl,
                        dd_handles=dd_handles_by_layer[layer],
                        linear_cache_slots=linear_cache_slots_by_layer.get(layer),
                    )
                    layer_entries[str(layer)] = {
                        "modes": dict(per_layer_modes[str(layer)]),
                        "dd_session_ms": dd_session_ms_by_layer[str(layer)],
                        "wall_ms": (time.perf_counter() - layer_t0) * 1000.0,
                        "timings": timings,
                    }
                    hidden = full
                    if args.save_layer_outputs:
                        layer_outputs[f"layer{layer}_output_inprocess"] = full

                range_output = hidden
                range_wall_ms = (time.perf_counter() - range_t0) * 1000.0
            if inprocess_suffix:
                suffix_load_t0 = time.perf_counter()
                for layer in suffix_layers:
                    weights_by_layer[layer] = load_block_weights(ckpt, layer)
                suffix_weights_load_ms = (time.perf_counter() - suffix_load_t0) * 1000.0
                suffix_session_t0 = time.perf_counter()
                for layer in suffix_layers:
                    dd_modes_by_layer[layer] = {"qkv": "dd", "out": "dd", "fc1": "dd", "fc2": "dd"}
                    handles, session_ms = load_dd_handles(layer, dd_modes_by_layer[layer])
                    dd_handles_by_layer[layer] = handles
                    dd_session_ms_by_layer[str(layer)] = session_ms
                suffix_dd_session_wall_ms = (time.perf_counter() - suffix_session_t0) * 1000.0
                for warmup_idx in range(args.suffix_warmup_runs):
                    warmup_hidden = range_output.copy()
                    warmup_layers: dict[str, dict[str, Any]] = {}
                    warmup_t0 = time.perf_counter()
                    for layer in suffix_layers:
                        layer_t0 = time.perf_counter()
                        full, timings, _ = run_block(
                            layer=layer,
                            hidden=warmup_hidden,
                            weights=weights_by_layer[layer],
                            lib=lib,
                            tmp=tmp,
                            modes=dd_modes_by_layer[layer],
                            linear_binary=args.linear_binary,
                            linear_iters=args.linear_iters,
                            linear_impl=args.linear_impl,
                            attention_impl=args.attention_impl,
                            dd_handles=dd_handles_by_layer[layer],
                            linear_cache_slots=linear_cache_slots_by_layer.get(layer),
                        )
                        warmup_layers[str(layer)] = {
                            "impl": "inprocess",
                            "modes": dict(dd_modes_by_layer[layer]),
                            "wall_ms": (time.perf_counter() - layer_t0) * 1000.0,
                            "timings": timings,
                        }
                        warmup_hidden = full
                    suffix_warmup_entries.append(
                        {
                            "warmup_index": warmup_idx,
                            "wall_ms": (time.perf_counter() - warmup_t0) * 1000.0,
                            "layer_entries": warmup_layers,
                        }
                    )
                hidden = range_output.copy()
                for layer in suffix_layers:
                    layer_t0 = time.perf_counter()
                    full, timings, _ = run_block(
                        layer=layer,
                        hidden=hidden,
                        weights=weights_by_layer[layer],
                        lib=lib,
                        tmp=tmp,
                        modes=dd_modes_by_layer[layer],
                        linear_binary=args.linear_binary,
                        linear_iters=args.linear_iters,
                        linear_impl=args.linear_impl,
                        attention_impl=args.attention_impl,
                        dd_handles=dd_handles_by_layer[layer],
                        linear_cache_slots=linear_cache_slots_by_layer.get(layer),
                    )
                    suffix_entries[str(layer)] = {
                        "impl": "inprocess",
                        "modes": dict(dd_modes_by_layer[layer]),
                        "dd_session_ms": dd_session_ms_by_layer[str(layer)],
                        "wall_ms": (time.perf_counter() - layer_t0) * 1000.0,
                        "timings": timings,
                    }
                    hidden = full
                    if args.save_layer_outputs:
                        layer_outputs[f"layer{layer}_output_inprocess"] = full
                layer26 = hidden
    finally:
        lib.siglip_gpu_workspace_free()
    inprocess_runner_wall_ms = (time.perf_counter() - run_t0) * 1000.0
    if range_output is None:
        raise RuntimeError("range output was not produced")

    range_output_npz = out_dir / "siglip_range_output_inprocess.npz"
    npz_payload = {
        "full_hybrid_output": range_output,
        f"layer{args.end_layer}_output_inprocess": range_output,
        **layer_outputs,
    }
    np.savez_compressed(range_output_npz, **npz_payload)

    ref_probe = np.load(args.ref_probe)
    comparisons: dict[str, Any] = {}
    ref_end_key = f"layer{args.end_layer}_output"
    if ref_end_key in ref_probe:
        comparisons[ref_end_key] = compare(range_output, ref_probe[ref_end_key][ref_index : ref_index + 1].astype(np.float32))

    final_npz = None
    if args.run_suffix:
        if args.suffix_impl == "subprocess":
            input_npz = range_output_npz
            input_key = "full_hybrid_output"
            input_index = 0
            subprocess_suffix_entries: dict[str, dict[str, str]] = {}
            for layer in suffix_layers:
                output_json = out_dir / f"layer{layer}_suffix_dd.json"
                output_npz = out_dir / f"layer{layer}_suffix_dd.npz"
                log_path = out_dir / f"layer{layer}_suffix_dd.log"
                run_suffix_layer(layer, input_npz, input_key, input_index, output_json, output_npz, log_path)
                subprocess_suffix_entries[str(layer)] = {"json": str(output_json), "npz": str(output_npz), "log": str(log_path), "impl": "subprocess"}
                input_npz = output_npz
                input_key = "full_hybrid_output"
                input_index = 0
            suffix_entries = subprocess_suffix_entries
            layer26 = np.load(input_npz)["layer26_output_hybrid"].astype(np.float32)
            suffix_timings = {layer: read_timing(pathlib.Path(entry["json"])) for layer, entry in suffix_entries.items()}
        if layer26 is None:
            raise RuntimeError("suffix requested but layer26 was not produced")
        final = apply_post_layernorm(layer26, args.post_layernorm_weights)
        final_npz_path = out_dir / "siglip_output_inprocess_range_suffix.npz"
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
    elif args.apply_final_post_layernorm:
        layer26 = range_output
        final = apply_post_layernorm(layer26, args.post_layernorm_weights)
        final_npz_path = out_dir / "siglip_output_inprocess_range.npz"
        np.savez_compressed(
            final_npz_path,
            siglip_output_mixed=final,
            layer26_output_mixed=layer26,
        )
        final_npz = str(final_npz_path)
        if "layer26_output" in ref_probe:
            comparisons["layer26_output"] = compare(layer26, ref_probe["layer26_output"][ref_index : ref_index + 1].astype(np.float32))
        if "siglip_output" in ref_probe:
            comparisons["siglip_output"] = compare(final, ref_probe["siglip_output"][ref_index : ref_index + 1].astype(np.float32))

    range_steps_total_ms = sum_timing(layer_entries, "steps_total_ms")
    range_linear_total_ms = sum_timing(layer_entries, "linear_total_ms")
    range_dd_total_ms = sum_timing(layer_entries, "dd_total_ms")
    range_gpu_glue_total_ms = sum_timing(layer_entries, "gpu_glue_total_ms")
    range_cpu_total_ms = sum_timing(layer_entries, "cpu_total_ms")
    range_block_wall_total_ms = sum_timing(layer_entries, "block_wall_ms")
    range_fp32_linear_copy_bytes = sum_linear_copy_bytes(layer_entries)
    range_gpu_glue_copy_bytes = sum_gpu_glue_copy_bytes(layer_entries)
    range_dd_visible_copy_bytes = sum_dd_copy_bytes(layer_entries)
    if args.run_suffix and args.suffix_impl == "inprocess":
        suffix_steps_total_ms = sum_timing(suffix_entries, "steps_total_ms")
        suffix_block_wall_total_ms = sum_timing(suffix_entries, "block_wall_ms")
        suffix_dd_total_ms = sum_timing(suffix_entries, "dd_total_ms")
        suffix_gpu_glue_total_ms = sum_timing(suffix_entries, "gpu_glue_total_ms")
        suffix_cpu_total_ms = sum_timing(suffix_entries, "cpu_total_ms")
        suffix_fp32_linear_copy_bytes = sum_linear_copy_bytes(suffix_entries)
        suffix_gpu_glue_copy_bytes = sum_gpu_glue_copy_bytes(suffix_entries)
        suffix_dd_visible_copy_bytes = sum_dd_copy_bytes(suffix_entries)
    else:
        suffix_steps_total_ms = float(sum(t["steps_total_ms"] for t in suffix_timings.values()))
        suffix_block_wall_total_ms = 0.0
        suffix_dd_total_ms = 0.0
        suffix_gpu_glue_total_ms = 0.0
        suffix_cpu_total_ms = 0.0
        suffix_fp32_linear_copy_bytes = sum_linear_copy_bytes({})
        suffix_gpu_glue_copy_bytes = sum_gpu_glue_copy_bytes({})
        suffix_dd_visible_copy_bytes = sum_dd_copy_bytes({})
    linear_cache_copy_bytes = summarize_linear_cache_copy_bytes(linear_cache_entries)
    suffix_warmup_timing_summary_ms = [
        {
            "warmup_index": int(entry["warmup_index"]),
            "wall_ms": float(entry["wall_ms"]),
            "steps_total_ms": sum_timing(entry["layer_entries"], "steps_total_ms"),
            "dd_total_ms": sum_timing(entry["layer_entries"], "dd_total_ms"),
            "gpu_glue_total_ms": sum_timing(entry["layer_entries"], "gpu_glue_total_ms"),
            "cpu_total_ms": sum_timing(entry["layer_entries"], "cpu_total_ms"),
        }
        for entry in suffix_warmup_entries
    ]

    summary = {
        "purpose": "G35 in-process compact SigLIP range runner for boundary-collapsed G33 systems work.",
        "scope": "Runs layers start-layer..end-layer in one Python process. Suffix layers are intentionally not included.",
        "input_npz": args.input_npz,
        "input_key": args.input_key,
        "index": args.index,
        "ref_probe": args.ref_probe,
        "ref_index": ref_index,
        "range": [args.start_layer, args.end_layer],
        "run_suffix": args.run_suffix,
        "apply_final_post_layernorm": args.apply_final_post_layernorm,
        "suffix_impl": args.suffix_impl if args.run_suffix else None,
        "suffix_end_layer": args.suffix_end_layer if args.run_suffix else None,
        "suffix_warmup_runs": args.suffix_warmup_runs,
        "modes": default_modes,
        "policy_json": policy_json,
        "per_layer_modes": per_layer_modes,
        "attention_impl": args.attention_impl,
        "linear_iters": args.linear_iters,
        "linear_impl": args.linear_impl,
        "range_impl": args.range_impl,
        "checkpoint": args.checkpoint,
        "lib": args.lib,
        "linear_binary": args.linear_binary,
        "output_dir": str(out_dir),
        "range_output_npz": str(range_output_npz),
        "final_npz": final_npz,
        "boundary_status": {
            "single_python_process_for_range": True,
            "per_layer_runner_subprocess": False,
            "per_layer_npz_handoff": False,
            "single_hip_workspace_for_range": True,
            "range_impl": args.range_impl,
            "range_hidden_device_resident_between_layers": args.range_impl == "device_cached_fp32",
            "weights_loaded_once_per_layer_before_range": True,
            "dd_sessions_preloaded_before_range": True,
            "fp32_linear_external_binary_still_used": args.linear_impl == "binary",
            "fp32_linear_inprocess_c_abi": args.linear_impl in ("inprocess", "cached"),
            "fp32_linear_cached_device_weights": args.linear_impl == "cached",
            "dd_suffix_executed": args.run_suffix,
            "dd_suffix_external_subprocess": args.run_suffix and args.suffix_impl == "subprocess",
            "dd_suffix_inprocess": args.run_suffix and args.suffix_impl == "inprocess",
            "dd_suffix_still_external_to_range_core": args.run_suffix and args.suffix_impl == "subprocess",
            "final_post_layernorm_applied_after_range": args.apply_final_post_layernorm,
        },
        "setup_timing_ms": {
            "weights_load_ms": weights_load_ms,
            "dd_session_wall_ms": dd_session_wall_ms,
            "suffix_weights_load_ms": suffix_weights_load_ms,
            "suffix_dd_session_wall_ms": suffix_dd_session_wall_ms,
            "workspace_init_ms": workspace_init_ms,
            "linear_cache_setup_ms": linear_cache_setup_ms,
            "linear_cache_entries": linear_cache_entries,
            "linear_cache_copy_bytes": linear_cache_copy_bytes,
            "dd_session_ms_by_layer": dd_session_ms_by_layer,
        },
        "copy_summary": {
            "scope": (
                "Counts FP32 Linear, HIP glue, and ORT sess.run DD input/output bytes visible in this runner. "
                "DD custom-op internal copies are not included."
            ),
            "range_fp32_linear_copy_bytes": range_fp32_linear_copy_bytes,
            "range_gpu_glue_copy_bytes": range_gpu_glue_copy_bytes,
            "range_dd_visible_copy_bytes": range_dd_visible_copy_bytes,
            "range_device_resident_copy_bytes": range_device_resident_copy_bytes,
            "suffix_fp32_linear_copy_bytes": suffix_fp32_linear_copy_bytes,
            "suffix_gpu_glue_copy_bytes": suffix_gpu_glue_copy_bytes,
            "suffix_dd_visible_copy_bytes": suffix_dd_visible_copy_bytes,
            "linear_cache_setup_copy_bytes": linear_cache_copy_bytes,
        },
        "timing_summary": {
            "range_wall_ms": range_wall_ms,
            "inprocess_runner_wall_ms": inprocess_runner_wall_ms,
            "range_block_wall_total_ms": range_block_wall_total_ms,
            "range_steps_total_ms": range_steps_total_ms,
            "range_linear_total_ms": range_linear_total_ms,
            "range_dd_total_ms": range_dd_total_ms,
            "range_gpu_glue_total_ms": range_gpu_glue_total_ms,
            "range_cpu_total_ms": range_cpu_total_ms,
            "suffix_steps_total_ms": suffix_steps_total_ms,
            "suffix_block_wall_total_ms": suffix_block_wall_total_ms,
            "suffix_dd_total_ms": suffix_dd_total_ms,
            "suffix_gpu_glue_total_ms": suffix_gpu_glue_total_ms,
            "suffix_cpu_total_ms": suffix_cpu_total_ms,
            "range_plus_suffix_steps_total_ms": range_steps_total_ms + suffix_steps_total_ms,
            "suffix_timings": suffix_timings,
            "suffix_warmup_timing_summary_ms": suffix_warmup_timing_summary_ms,
        },
        "layer_entries": layer_entries,
        "suffix_warmup_entries": suffix_warmup_entries,
        "suffix_entries": suffix_entries,
        "comparisons": comparisons,
    }

    summary_path = pathlib.Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    compact = {
        "range": summary["range"],
        "range_impl": summary["range_impl"],
        "policy_json": policy_json,
        "range_wall_ms": range_wall_ms,
        "range_steps_total_ms": range_steps_total_ms,
        "range_plus_suffix_steps_total_ms": range_steps_total_ms + suffix_steps_total_ms,
        "boundary_status": summary["boundary_status"],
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
