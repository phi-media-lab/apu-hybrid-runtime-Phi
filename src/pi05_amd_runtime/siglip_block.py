"""Run one SigLIP block with HIP/hipBLAS FP32 linears and HIP glue."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from .npu_block_runner import dd_session, run_dd


S = 256
H = 1152
HEADS = 16
HD = 72
I = 4304
I_PAD = 4352
TILE = 1152
VISION_LAYER_PREFIX = "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers"


def as_f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def ptr(x: np.ndarray) -> ctypes.c_void_p:
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def read_header(path: pathlib.Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        return header_len, json.loads(fh.read(header_len))


def load_bf16_tensor(path: pathlib.Path, key: str) -> np.ndarray:
    header_len, header = read_header(path)
    meta = header[key]
    if meta["dtype"] not in {"BF16", "F32"}:
        raise ValueError(f"{key} dtype is {meta['dtype']}, expected BF16 or F32")
    begin, end = meta["data_offsets"]
    offset = 8 + header_len + begin
    with path.open("rb") as fh:
        fh.seek(offset)
        raw = fh.read(end - begin)
    if meta["dtype"] == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        f32_bits = u16.astype(np.uint32) << 16
        return f32_bits.view(np.float32).reshape(meta["shape"])
    return np.frombuffer(raw, dtype="<f4").reshape(meta["shape"])


def compare(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    gf = got.reshape(got.shape[0], -1).astype(np.float32)
    rf = ref.reshape(ref.shape[0], -1).astype(np.float32)
    diff = gf - rf
    cosine = np.sum(gf * rf, axis=1) / np.maximum(np.linalg.norm(gf, axis=1) * np.linalg.norm(rf, axis=1), 1e-12)
    rel_l2 = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(rf, axis=1), 1e-12)
    abs_diff = np.abs(diff).reshape(-1)
    return {
        "cosine": float(cosine.mean()),
        "relative_l2": float(rel_l2.mean()),
        "max_abs": float(abs_diff.max()),
        "mean_abs": float(abs_diff.mean()),
        "p95_abs": float(np.percentile(abs_diff, 95)),
    }


def bytes_to_mib(nbytes: int | float) -> float:
    return float(nbytes) / (1024.0 * 1024.0)


def linear_copy_bytes(
    *,
    input_bytes: int,
    weight_bytes: int,
    bias_bytes: int,
    output_bytes: int,
) -> dict[str, int]:
    activation_boundary = int(input_bytes) + int(output_bytes)
    weight_boundary = int(weight_bytes) + int(bias_bytes)
    return {
        "input_h2d_bytes": int(input_bytes),
        "weight_h2d_bytes": int(weight_bytes),
        "bias_h2d_bytes": int(bias_bytes),
        "output_d2h_bytes": int(output_bytes),
        "activation_boundary_bytes": int(activation_boundary),
        "weight_boundary_bytes": int(weight_boundary),
        "total_boundary_bytes": int(activation_boundary + weight_boundary),
    }


def add_mib(copy_bytes: dict[str, int]) -> dict[str, Any]:
    return {
        "bytes": {key: int(value) for key, value in copy_bytes.items()},
        "mib": {
            key.replace("_bytes", "_mib"): bytes_to_mib(value)
            for key, value in copy_bytes.items()
        },
    }


def summarize_linear_copy_bytes(linear_entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "input_h2d_bytes": 0,
        "weight_h2d_bytes": 0,
        "bias_h2d_bytes": 0,
        "output_d2h_bytes": 0,
        "activation_boundary_bytes": 0,
        "weight_boundary_bytes": 0,
        "total_boundary_bytes": 0,
    }
    for entry in linear_entries.values():
        for key, value in entry.get("copy_bytes", {}).items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def summarize_linear_cache_copy_bytes(cache_entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "weight_cache_h2d_bytes": 0,
        "bias_cache_h2d_bytes": 0,
        "total_cache_h2d_bytes": 0,
    }
    for entry in cache_entries.values():
        for key, value in entry.get("copy_bytes", {}).items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def gpu_glue_copy_bytes(input_arrays: list[np.ndarray], output_arrays: list[np.ndarray]) -> dict[str, int]:
    input_bytes = int(sum(arr.nbytes for arr in input_arrays))
    output_bytes = int(sum(arr.nbytes for arr in output_arrays))
    return {
        "input_h2d_bytes": input_bytes,
        "output_d2h_bytes": output_bytes,
        "total_boundary_bytes": input_bytes + output_bytes,
    }


def gpu_glue_copy_bytes_with_output_bytes(input_arrays: list[np.ndarray], output_bytes: int) -> dict[str, int]:
    input_bytes = int(sum(arr.nbytes for arr in input_arrays))
    return {
        "input_h2d_bytes": input_bytes,
        "output_d2h_bytes": int(output_bytes),
        "total_boundary_bytes": input_bytes + int(output_bytes),
    }


def summarize_gpu_glue_copy_bytes(glue_entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "input_h2d_bytes": 0,
        "output_d2h_bytes": 0,
        "total_boundary_bytes": 0,
    }
    for entry in glue_entries.values():
        for key, value in entry.items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def dd_visible_copy_bytes(x: np.ndarray, y: np.ndarray) -> dict[str, int]:
    input_bytes = int(as_f32(x).nbytes)
    output_bytes = int(as_f32(y).nbytes)
    return {
        "ort_input_bytes": input_bytes,
        "ort_output_bytes": output_bytes,
        "visible_boundary_bytes": input_bytes + output_bytes,
    }


def summarize_dd_copy_bytes(dd_entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "ort_input_bytes": 0,
        "ort_output_bytes": 0,
        "visible_boundary_bytes": 0,
    }
    for entry in dd_entries.values():
        for key, value in entry.items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def summarize_fc2_backend_copy_bytes(copy_entries: dict[str, dict[str, int]]) -> dict[str, Any]:
    totals: dict[str, int] = {
        "xrt_input_sync_bytes": 0,
        "xrt_output_sync_bytes": 0,
        "visible_boundary_bytes": 0,
        "total_boundary_bytes": 0,
    }
    for entry in copy_entries.values():
        for key, value in entry.items():
            totals[key] = totals.get(key, 0) + int(value)
    return add_mib(totals)


def to_heads(x: np.ndarray) -> np.ndarray:
    return as_f32(x.reshape(1, S, HEADS, HD).transpose(0, 2, 1, 3).reshape(HEADS, S, HD))


def load_lib(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    fargs = [ctypes.POINTER(ctypes.c_float)]
    lib.siglip_gpu_workspace_init.argtypes = []
    lib.siglip_gpu_workspace_free.argtypes = []
    lib.siglip_gpu_layernorm_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_heads_fused_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_heads_fused_loop_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_heads_parallel_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_heads_reference_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_heads_score_reference_av_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_pack_fused_persistent.argtypes = fargs * 7
    lib.siglip_gpu_attention_qkv_padded_fused_persistent.argtypes = fargs * 5
    lib.siglip_gpu_add_out_bias_residual_persistent.argtypes = fargs * 5
    lib.siglip_gpu_add_out_bias_residual_after_only_persistent.argtypes = fargs * 4
    lib.siglip_gpu_gelu_tiles_persistent.argtypes = fargs * 6
    lib.siglip_gpu_gelu_tiles_compact_t3_persistent.argtypes = fargs * 6
    lib.siglip_gpu_sum_full_persistent.argtypes = fargs * 8
    lib.siglip_gpu_sum_full_full_only_persistent.argtypes = fargs * 7
    lib.siglip_gpu_linear_persistent.argtypes = fargs * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.siglip_gpu_linear_cache_weight.argtypes = [ctypes.c_int] + fargs * 2 + [ctypes.c_int, ctypes.c_int]
    lib.siglip_gpu_linear_cached.argtypes = [ctypes.c_int] + fargs * 2 + [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.siglip_gpu_block_fp32_cached.argtypes = fargs * 5 + [ctypes.c_int] * 6 + fargs
    lib.siglip_gpu_hidden_load.argtypes = fargs
    lib.siglip_gpu_hidden_read.argtypes = fargs
    lib.siglip_gpu_block_fp32_cached_inplace.argtypes = fargs * 4 + [ctypes.c_int] * 6
    return lib


def call_gpu(fn: Any, *arrays: np.ndarray) -> float:
    t0 = time.perf_counter()
    ret = fn(*[ptr(a) for a in arrays])
    if ret != 0:
        raise RuntimeError(f"GPU function returned {ret}")
    return (time.perf_counter() - t0) * 1000.0


def call_gpu_accounted(
    timings: dict[str, Any],
    name: str,
    fn: Any,
    input_arrays: list[np.ndarray],
    output_arrays: list[np.ndarray],
) -> float:
    dt = call_gpu(fn, *(input_arrays + output_arrays))
    timings["gpu_glue_ms"][name] = dt
    timings.setdefault("gpu_glue_copy_bytes", {})[name] = gpu_glue_copy_bytes(input_arrays, output_arrays)
    return dt


def call_gpu_accounted_with_output_bytes(
    timings: dict[str, Any],
    name: str,
    fn: Any,
    input_arrays: list[np.ndarray],
    output_arrays: list[np.ndarray],
    output_bytes: int,
) -> float:
    dt = call_gpu(fn, *(input_arrays + output_arrays))
    timings["gpu_glue_ms"][name] = dt
    timings.setdefault("gpu_glue_copy_bytes", {})[name] = gpu_glue_copy_bytes_with_output_bytes(input_arrays, output_bytes)
    return dt


def run_dd_accounted(
    timings: dict[str, Any],
    name: str,
    handle: Any,
    x: np.ndarray,
) -> tuple[np.ndarray, float]:
    y, dt = run_dd(handle, x)
    timings.setdefault("dd_copy_bytes", {})[name] = dd_visible_copy_bytes(x, y)
    return y, dt


def run_device_cached_fp32_block(
    lib: ctypes.CDLL,
    hidden: np.ndarray,
    weights: dict[str, tuple[np.ndarray, np.ndarray]],
    linear_cache_slots: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    required = ["q", "k", "v", "out", "fc1", "fc2"]
    missing = [name for name in required if name not in linear_cache_slots]
    if missing:
        raise ValueError(f"missing cached linear slots for device block: {missing}")
    hidden = as_f32(hidden)
    if hidden.shape != (1, S, H):
        raise ValueError(("device_block_input", hidden.shape))
    y = np.empty((1, S, H), dtype=np.float32)
    t0 = time.perf_counter()
    ret = lib.siglip_gpu_block_fp32_cached(
        ptr(hidden),
        ptr(as_f32(weights["ln1"][0])),
        ptr(as_f32(weights["ln1"][1])),
        ptr(as_f32(weights["ln2"][0])),
        ptr(as_f32(weights["ln2"][1])),
        int(linear_cache_slots["q"]),
        int(linear_cache_slots["k"]),
        int(linear_cache_slots["v"]),
        int(linear_cache_slots["out"]),
        int(linear_cache_slots["fc1"]),
        int(linear_cache_slots["fc2"]),
        ptr(y),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ret != 0:
        raise RuntimeError(f"siglip_gpu_block_fp32_cached returned {ret}")
    copy_bytes = {
        "input_h2d_bytes": int(hidden.nbytes),
        "layernorm_weight_h2d_bytes": int(
            weights["ln1"][0].nbytes + weights["ln1"][1].nbytes + weights["ln2"][0].nbytes + weights["ln2"][1].nbytes
        ),
        "output_d2h_bytes": int(y.nbytes),
    }
    copy_bytes["total_boundary_bytes"] = int(sum(copy_bytes.values()))
    timings = {
        "device_block_ms": float(total_ms),
        "steps_total_ms": float(total_ms),
        "block_wall_ms": float(total_ms),
        "device_block_copy_bytes": add_mib(copy_bytes),
        "linear_total_ms": 0.0,
        "dd_total_ms": 0.0,
        "gpu_glue_total_ms": 0.0,
        "cpu_total_ms": 0.0,
        "linear_copy_bytes": summarize_linear_copy_bytes({}),
        "gpu_glue_copy_bytes": {},
        "gpu_glue_copy_total_bytes": summarize_gpu_glue_copy_bytes({}),
        "dd_copy_bytes": {},
        "dd_copy_total_bytes": summarize_dd_copy_bytes({}),
    }
    return as_f32(y), timings


def run_linear(
    binary: str,
    tmp: pathlib.Path,
    name: str,
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    iters: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    x2 = as_f32(x.reshape(-1, x.shape[-1]))
    weight = as_f32(weight)
    bias = as_f32(bias)
    m, k = x2.shape
    n, wk = weight.shape
    if wk != k or bias.shape != (n,):
        raise ValueError((name, x2.shape, weight.shape, bias.shape))
    input_bin = tmp / f"{name}_input.bin"
    weight_bin = tmp / f"{name}_weight.bin"
    bias_bin = tmp / f"{name}_bias.bin"
    output_bin = tmp / f"{name}_output.bin"
    runtime_json = tmp / f"{name}_runtime.json"
    x2.tofile(input_bin)
    weight.tofile(weight_bin)
    bias.tofile(bias_bin)
    cmd = [
        binary,
        str(input_bin),
        str(weight_bin),
        str(bias_bin),
        str(output_bin),
        str(runtime_json),
        str(m),
        str(k),
        str(n),
        str(iters),
    ]
    subprocess.run(cmd, check=True)
    y = np.fromfile(output_bin, dtype=np.float32).reshape(1, S, n)
    runtime = json.loads(runtime_json.read_text())
    runtime["copy_bytes"] = linear_copy_bytes(
        input_bytes=x2.nbytes,
        weight_bytes=weight.nbytes,
        bias_bytes=bias.nbytes,
        output_bytes=y.nbytes,
    )
    return as_f32(y), runtime


def run_linear_inprocess(
    lib: ctypes.CDLL,
    name: str,
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    x2 = as_f32(x.reshape(-1, x.shape[-1]))
    weight = as_f32(weight)
    bias = as_f32(bias)
    m, k = x2.shape
    n, wk = weight.shape
    if wk != k or bias.shape != (n,):
        raise ValueError((name, x2.shape, weight.shape, bias.shape))
    y = np.empty((1, S, n), dtype=np.float32)
    t0 = time.perf_counter()
    ret = lib.siglip_gpu_linear_persistent(
        ptr(x2),
        ptr(weight),
        ptr(bias),
        ptr(y.reshape(-1, n)),
        int(m),
        int(k),
        int(n),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ret != 0:
        raise RuntimeError(f"siglip_gpu_linear_persistent({name}) returned {ret}")
    return as_f32(y), {
        "m": int(m),
        "k": int(k),
        "n": int(n),
        "latency_ms": {
            "total": float(total_ms),
        },
        "impl": "inprocess",
        "copy_bytes": linear_copy_bytes(
            input_bytes=x2.nbytes,
            weight_bytes=weight.nbytes,
            bias_bytes=bias.nbytes,
            output_bytes=y.nbytes,
        ),
    }


def cache_linear_weight(
    lib: ctypes.CDLL,
    slot: int,
    name: str,
    weight: np.ndarray,
    bias: np.ndarray,
) -> dict[str, Any]:
    weight = as_f32(weight)
    bias = as_f32(bias)
    n, k = weight.shape
    if bias.shape != (n,):
        raise ValueError((name, weight.shape, bias.shape))
    t0 = time.perf_counter()
    ret = lib.siglip_gpu_linear_cache_weight(
        int(slot),
        ptr(weight),
        ptr(bias),
        int(k),
        int(n),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ret != 0:
        raise RuntimeError(f"siglip_gpu_linear_cache_weight({name}, slot={slot}) returned {ret}")
    return {
        "slot": int(slot),
        "k": int(k),
        "n": int(n),
        "weight_shape": [int(v) for v in weight.shape],
        "bias_shape": [int(v) for v in bias.shape],
        "cache_ms": float(total_ms),
        "copy_bytes": {
            "weight_cache_h2d_bytes": int(weight.nbytes),
            "bias_cache_h2d_bytes": int(bias.nbytes),
            "total_cache_h2d_bytes": int(weight.nbytes + bias.nbytes),
        },
    }


def run_linear_cached(
    lib: ctypes.CDLL,
    name: str,
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    slot: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    x2 = as_f32(x.reshape(-1, x.shape[-1]))
    weight = as_f32(weight)
    bias = as_f32(bias)
    m, k = x2.shape
    n, wk = weight.shape
    if wk != k or bias.shape != (n,):
        raise ValueError((name, x2.shape, weight.shape, bias.shape))
    y = np.empty((1, S, n), dtype=np.float32)
    t0 = time.perf_counter()
    ret = lib.siglip_gpu_linear_cached(
        int(slot),
        ptr(x2),
        ptr(y.reshape(-1, n)),
        int(m),
        int(k),
        int(n),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ret != 0:
        raise RuntimeError(f"siglip_gpu_linear_cached({name}, slot={slot}) returned {ret}")
    return as_f32(y), {
        "m": int(m),
        "k": int(k),
        "n": int(n),
        "slot": int(slot),
        "latency_ms": {
            "total": float(total_ms),
        },
        "impl": "cached",
        "copy_bytes": linear_copy_bytes(
            input_bytes=x2.nbytes,
            weight_bytes=0,
            bias_bytes=0,
            output_bytes=y.nbytes,
        ),
    }


def layer_weight(ckpt: pathlib.Path, layer: int, suffix: str) -> tuple[np.ndarray, np.ndarray]:
    base = f"{VISION_LAYER_PREFIX}.{layer}.{suffix}"
    return (
        load_bf16_tensor(ckpt, base + ".weight").astype(np.float32),
        load_bf16_tensor(ckpt, base + ".bias").astype(np.float32),
    )


def load_block_weights(ckpt: pathlib.Path, layer: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "ln1": layer_weight(ckpt, layer, "layer_norm1"),
        "ln2": layer_weight(ckpt, layer, "layer_norm2"),
        "q": layer_weight(ckpt, layer, "self_attn.q_proj"),
        "k": layer_weight(ckpt, layer, "self_attn.k_proj"),
        "v": layer_weight(ckpt, layer, "self_attn.v_proj"),
        "out": layer_weight(ckpt, layer, "self_attn.out_proj"),
        "fc1": layer_weight(ckpt, layer, "mlp.fc1"),
        "fc2": layer_weight(ckpt, layer, "mlp.fc2"),
    }


def dd_model(layer: int, kind: str) -> str:
    dd_base = os.environ.get("AMD_SIGLIP_DD_PREFIX", "reports/amd_npu_dd_siglip")
    dd_prefix = f"{dd_base}_l{layer}"
    models = {
        "qkv": f"{dd_prefix}_qkv_p4352_proj_real/partitioned/siglip_l{layer}_qkv_p4352_proj_real_dd.onnx",
        "out": f"{dd_prefix}_out_proj_real/partitioned/siglip_l{layer}_out_proj_real_dd.onnx",
        "fc1": f"{dd_prefix}_mlp_fc1_p4352_real/partitioned/siglip_l{layer}_mlp_fc1_p4352_real_dd.onnx",
        "fc20": f"{dd_prefix}_mlp_fc2_tile0_real/partitioned/siglip_l{layer}_mlp_fc2_tile0_real_dd.onnx",
        "fc21": f"{dd_prefix}_mlp_fc2_tile1_real/partitioned/siglip_l{layer}_mlp_fc2_tile1_real_dd.onnx",
        "fc22": f"{dd_prefix}_mlp_fc2_tile2_real/partitioned/siglip_l{layer}_mlp_fc2_tile2_real_dd.onnx",
        "fc23": f"{dd_prefix}_mlp_fc2_tile3_real/partitioned/siglip_l{layer}_mlp_fc2_tile3_real_dd.onnx",
    }
    return models[kind]


def load_dd_handles(layer: int, modes: dict[str, str]) -> tuple[dict[str, Any], dict[str, float]]:
    needed: list[str] = []
    if modes["qkv"] == "dd":
        needed.append("qkv")
    if modes["out"] == "dd":
        needed.append("out")
    if modes["fc1"] == "dd":
        needed.append("fc1")
    if modes["fc2"] == "dd":
        needed.extend(["fc20", "fc21", "fc22", "fc23"])

    handles: dict[str, Any] = {}
    session_ms: dict[str, float] = {}
    for name in needed:
        model = dd_model(layer, name)
        cache = str(pathlib.Path(model).parent / "cache")
        handle = dd_session(model, cache)
        handles[name] = handle
        session_ms[name] = handle[3]
    return handles, session_ms


def run_block(
    *,
    layer: int,
    hidden: np.ndarray,
    weights: dict[str, tuple[np.ndarray, np.ndarray]],
    lib: ctypes.CDLL,
    tmp: pathlib.Path | None,
    modes: dict[str, str],
    linear_binary: str,
    linear_iters: int,
    linear_impl: str,
    attention_impl: str,
    dd_handles: dict[str, Any] | None = None,
    linear_cache_slots: dict[str, int] | None = None,
    save_debug_tensors: bool = False,
    drop_unused_outputs: bool = False,
    fc2_backend: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    hidden = as_f32(hidden)
    if hidden.shape != (1, S, H):
        raise ValueError((f"layer{layer}_input", hidden.shape))
    if dd_handles is None:
        dd_handles, _ = load_dd_handles(layer, modes)

    timings: dict[str, Any] = {"gpu_glue_ms": {}, "gpu_glue_copy_bytes": {}, "linear_ms": {}, "dd_copy_bytes": {}}
    zero_h = np.zeros((H,), dtype=np.float32)
    zero_i_pad = np.zeros((I_PAD,), dtype=np.float32)
    fc1_bias_pad = np.zeros((I_PAD,), dtype=np.float32)
    fc1_bias_pad[:I] = weights["fc1"][1]
    debug_tensors: dict[str, np.ndarray] = {}

    def fp32_linear(name: str, x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        if linear_impl == "cached":
            if linear_cache_slots is None or name not in linear_cache_slots:
                raise ValueError(f"missing cached linear slot for layer{layer} {name}")
            return run_linear_cached(lib, name, x, weight, bias, linear_cache_slots[name])
        if linear_impl == "inprocess":
            return run_linear_inprocess(lib, name, x, weight, bias)
        if tmp is None:
            raise ValueError("tmp is required when linear_impl='binary'")
        return run_linear(linear_binary, tmp, name, x, weight, bias, linear_iters)

    block_t0 = time.perf_counter()
    norm1 = np.empty((1, S, H), dtype=np.float32)
    call_gpu_accounted(
        timings,
        "norm1",
        lib.siglip_gpu_layernorm_persistent,
        [hidden, weights["ln1"][0], weights["ln1"][1]],
        [norm1],
    )

    context = np.empty((1, S, H), dtype=np.float32)
    if modes["qkv"] == "fp32":
        q, timings["linear_ms"]["q"] = fp32_linear("q", norm1, *weights["q"])
        k, timings["linear_ms"]["k"] = fp32_linear("k", norm1, *weights["k"])
        v, timings["linear_ms"]["v"] = fp32_linear("v", norm1, *weights["v"])
        if save_debug_tensors:
            debug_tensors["q_matmul_bias"] = q
            debug_tensors["k_matmul_bias"] = k
            debug_tensors["v_matmul_bias"] = v
        qh = to_heads(q)
        kh = to_heads(k)
        vh = to_heads(v)
        attention_fn = {
            "fused": lib.siglip_gpu_attention_heads_fused_persistent,
            "fused_loop": lib.siglip_gpu_attention_heads_fused_loop_persistent,
            "parallel": lib.siglip_gpu_attention_heads_parallel_persistent,
            "reference": lib.siglip_gpu_attention_heads_reference_persistent,
            "score_ref_av": lib.siglip_gpu_attention_heads_score_reference_av_persistent,
        }[attention_impl]
        call_gpu_accounted(
            timings,
            f"attention_heads_{attention_impl}",
            attention_fn,
            [qh, kh, vh],
            [context],
        )
    else:
        qkv, timings.setdefault("dd_ms", {})["qkv"] = run_dd_accounted(timings, "qkv", dd_handles["qkv"], norm1)
        if attention_impl == "qkv_padded_direct":
            call_gpu_accounted(
                timings,
                "attention_qkv_padded_direct",
                lib.siglip_gpu_attention_qkv_padded_fused_persistent,
                [as_f32(qkv), weights["q"][1], weights["k"][1], weights["v"][1]],
                [context],
            )
        else:
            t0 = time.perf_counter()
            q = as_f32(qkv[:, :, 0:H])
            k = as_f32(qkv[:, :, H : 2 * H])
            v = as_f32(qkv[:, :, 2 * H : 3 * H])
            timings.setdefault("cpu_ms", {})["qkv_slice"] = (time.perf_counter() - t0) * 1000.0
            call_gpu_accounted(
                timings,
                "attention_pack",
                lib.siglip_gpu_attention_pack_fused_persistent,
                [q, k, v, weights["q"][1], weights["k"][1], weights["v"][1]],
                [context],
            )
    if save_debug_tensors:
        debug_tensors["attention_context"] = context

    if modes["out"] == "fp32":
        out, timings["linear_ms"]["out"] = fp32_linear("out", context, *weights["out"])
        out_bias = zero_h
    else:
        out, timings.setdefault("dd_ms", {})["out"] = run_dd_accounted(timings, "out", dd_handles["out"], context)
        out_bias = weights["out"][1]
    if save_debug_tensors:
        debug_tensors["self_attn_output"] = out + out_bias.reshape(1, 1, -1)
    after_attn = np.empty((1, S, H), dtype=np.float32)
    if drop_unused_outputs and not save_debug_tensors:
        call_gpu_accounted(
            timings,
            "attn_residual_after_only",
            lib.siglip_gpu_add_out_bias_residual_after_only_persistent,
            [out, out_bias, hidden],
            [after_attn],
        )
    else:
        attn = np.empty((1, S, H), dtype=np.float32)
        call_gpu_accounted(
            timings,
            "attn_residual",
            lib.siglip_gpu_add_out_bias_residual_persistent,
            [out, out_bias, hidden],
            [attn, after_attn],
        )

    norm2 = np.empty((1, S, H), dtype=np.float32)
    call_gpu_accounted(
        timings,
        "norm2",
        lib.siglip_gpu_layernorm_persistent,
        [after_attn, weights["ln2"][0], weights["ln2"][1]],
        [norm2],
    )

    if modes["fc1"] == "fp32":
        fc1, timings["linear_ms"]["fc1"] = fp32_linear("fc1", norm2, *weights["fc1"])
        if save_debug_tensors:
            debug_tensors["mlp_fc1"] = fc1
        fc1_pad = np.zeros((1, S, I_PAD), dtype=np.float32)
        fc1_pad[..., :I] = fc1
        fc1_gelu_bias = zero_i_pad
    else:
        fc1_pad, timings.setdefault("dd_ms", {})["fc1"] = run_dd_accounted(timings, "fc1", dd_handles["fc1"], norm2)
        if fc1_pad.shape[-1] == I:
            padded = np.zeros((1, S, I_PAD), dtype=np.float32)
            padded[..., :I] = fc1_pad
            fc1_pad = padded
        if fc1_pad.shape != (1, S, I_PAD):
            raise ValueError(f"fc1 DD output shape is {fc1_pad.shape}, expected {(1, S, I_PAD)}")
        fc1_gelu_bias = fc1_bias_pad
        if save_debug_tensors:
            debug_tensors["mlp_fc1"] = fc1_pad[..., :I] + fc1_bias_pad[:I].reshape(1, 1, -1)
    tiles = [np.empty((1, S, TILE), dtype=np.float32) for _ in range(4)]
    if drop_unused_outputs and not save_debug_tensors:
        call_gpu_accounted_with_output_bytes(
            timings,
            "gelu_tiles_compact_t3",
            lib.siglip_gpu_gelu_tiles_compact_t3_persistent,
            [fc1_pad, fc1_gelu_bias],
            tiles,
            int(3 * S * TILE * 4 + S * (I - 3 * TILE) * 4),
        )
    else:
        call_gpu_accounted(
            timings,
            "gelu_tiles",
            lib.siglip_gpu_gelu_tiles_persistent,
            [fc1_pad, fc1_gelu_bias],
            tiles,
        )
    if save_debug_tensors:
        for i, tile in enumerate(tiles):
            debug_tensors[f"mlp_act_tile{i}"] = as_f32(tile)
    act = None
    if save_debug_tensors or modes["fc2"] == "fp32":
        act = np.concatenate(
            [
                tiles[0],
                tiles[1],
                tiles[2],
                tiles[3][..., : I - 3 * TILE],
            ],
            axis=-1,
        )
        if save_debug_tensors:
            debug_tensors["mlp_act"] = act
    mlp: np.ndarray | None = None
    full = np.empty((1, S, H), dtype=np.float32)
    if modes["fc2"] == "fp32":
        if act is None:
            raise RuntimeError("act tensor was not materialized")
        fc2, timings["linear_ms"]["fc2"] = fp32_linear("fc2", act, *weights["fc2"])
        if save_debug_tensors:
            debug_tensors["mlp_fc2"] = fc2
        mlp = np.empty((1, S, H), dtype=np.float32)
        call_gpu_accounted(
            timings,
            "mlp_residual",
            lib.siglip_gpu_add_out_bias_residual_persistent,
            [fc2, zero_h, after_attn],
            [mlp, full],
        )
    else:
        partials = []
        if fc2_backend is not None:
            if layer != 16:
                raise ValueError("guarded fc2_backend is currently only validated for layer16")
            want_mlp = bool(save_debug_tensors or not drop_unused_outputs)
            full, mlp, backend_entry = fc2_backend.run_layer16_fc2(
                tiles=tiles,
                bias=weights["fc2"][1],
                after_attn=after_attn,
                want_mlp=want_mlp,
            )
            latency_ms = backend_entry.get("latency_ms", {})
            timings.setdefault("fc2_backend_ms", {})["l16_fc2_bridge_total"] = float(latency_ms.get("total", 0.0))
            timings.setdefault("dd_ms", {})["fc2_bridge_xrt"] = float(latency_ms.get("xrt", 0.0))
            timings["gpu_glue_ms"]["fc2_bridge_hip_rne"] = float(latency_ms.get("hip_rne", 0.0))
            timings["gpu_glue_ms"]["fc2_bridge_hip_bf16_sum"] = float(latency_ms.get("hip_bf16_sum", 0.0))
            timings.setdefault("cpu_ms", {})["fc2_bridge_python_wall_minus_backend"] = max(
                0.0,
                float(latency_ms.get("python_wall", 0.0)) - float(latency_ms.get("total", 0.0)),
            )
            timings.setdefault("fc2_backend_copy_bytes", {})["l16_fc2_bridge"] = backend_entry.get("copy_bytes", {})
            timings["fc2_backend"] = {
                "impl": backend_entry.get("impl", "unknown"),
                "layer": 16,
                "xrt_schedule_mode": backend_entry.get("xrt_schedule_mode"),
                "xrt_schedule_description": backend_entry.get("xrt_schedule_description"),
                "run_symbol": backend_entry.get("run_symbol"),
                "copy_scope": backend_entry.get("copy_scope", "xrt_activation_sync"),
                "host_ptr_xrt_bo_sync_required": bool(backend_entry.get("host_ptr_xrt_bo_sync_required", True)),
                "device_resident_hip_xrt_zero_copy": bool(backend_entry.get("device_resident_hip_xrt_zero_copy", False)),
            }
        else:
            for i, tile in enumerate(tiles):
                y, dt = run_dd_accounted(timings, f"fc2_tile{i}", dd_handles[f"fc2{i}"], tile)
                partials.append(y)
                if save_debug_tensors:
                    debug_tensors[f"mlp_fc2_partial{i}"] = as_f32(y)
                timings.setdefault("dd_ms", {})[f"fc2_tile{i}"] = dt
            if drop_unused_outputs and not save_debug_tensors:
                call_gpu_accounted(
                    timings,
                    "sum_full_full_only",
                    lib.siglip_gpu_sum_full_full_only_persistent,
                    [partials[0], partials[1], partials[2], partials[3], weights["fc2"][1], after_attn],
                    [full],
                )
            else:
                mlp = np.empty((1, S, H), dtype=np.float32)
                call_gpu_accounted(
                    timings,
                    "sum_full",
                    lib.siglip_gpu_sum_full_persistent,
                    [partials[0], partials[1], partials[2], partials[3], weights["fc2"][1], after_attn],
                    [mlp, full],
                )

    timings["linear_total_ms"] = float(sum(v["latency_ms"]["total"] for v in timings["linear_ms"].values()))
    timings["dd_total_ms"] = float(sum(timings.get("dd_ms", {}).values()))
    timings["gpu_glue_total_ms"] = float(sum(timings["gpu_glue_ms"].values()))
    timings["cpu_total_ms"] = float(sum(timings.get("cpu_ms", {}).values()))
    timings["linear_copy_bytes"] = summarize_linear_copy_bytes(timings["linear_ms"])
    timings["gpu_glue_copy_total_bytes"] = summarize_gpu_glue_copy_bytes(timings["gpu_glue_copy_bytes"])
    timings["dd_copy_total_bytes"] = summarize_dd_copy_bytes(timings["dd_copy_bytes"])
    timings["fc2_backend_copy_total_bytes"] = summarize_fc2_backend_copy_bytes(
        timings.get("fc2_backend_copy_bytes", {})
    )
    timings["steps_total_ms"] = (
        timings["linear_total_ms"] + timings["dd_total_ms"] + timings["gpu_glue_total_ms"] + timings["cpu_total_ms"]
    )
    timings["block_wall_ms"] = (time.perf_counter() - block_t0) * 1000.0

    tensors = {
        "after_attn": after_attn,
        "norm1": norm1,
        "norm2": norm2,
        **debug_tensors,
    }
    if mlp is not None:
        tensors["mlp_output"] = mlp
    return full, timings, tensors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", default="build/libamd_siglip_kernels.so")
    parser.add_argument("--linear-binary", default="build/amd_gpu_linear_hipblas")
    parser.add_argument("--checkpoint", default="models/pi05_modules/vision_encoder_full.safetensors")
    parser.add_argument("--probe", default="reports/pi05_siglip_layer2_probe_i4_20260703.npz")
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--input-key", default="")
    parser.add_argument("--hf-key", default="")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--linear-iters", type=int, default=10)
    parser.add_argument("--linear-impl", choices=["binary", "inprocess", "cached"], default="binary")
    parser.add_argument("--block-impl", choices=["python", "device_cached_fp32"], default="python")
    parser.add_argument("--qkv-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument("--out-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument("--fc1-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument("--fc2-mode", choices=["fp32", "dd"], default="fp32")
    parser.add_argument(
        "--attention-impl",
        choices=["fused", "fused_loop", "parallel", "reference", "score_ref_av", "qkv_padded_direct"],
        default="fused",
    )
    parser.add_argument("--save-debug-tensors", action="store_true")
    parser.add_argument("--output-json", default="reports/amd_gpu_fp32_oneblock_l2_i4_20260703.json")
    parser.add_argument("--output-npz", default="reports/amd_gpu_fp32_oneblock_l2_i4_20260703.npz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layer = args.layer
    input_key = args.input_key or f"layer{layer}_input"
    hf_key = args.hf_key or f"layer{layer}_output"
    ckpt = pathlib.Path(args.checkpoint)
    probe = np.load(args.probe)
    hidden = as_f32(probe[input_key][args.index : args.index + 1])
    hf_ref = None if args.no_compare else as_f32(probe[hf_key][args.index : args.index + 1])
    if hidden.shape != (1, S, H):
        raise ValueError((input_key, hidden.shape))

    lib = load_lib(args.lib)
    lib.siglip_gpu_workspace_init()

    modes = {
        "qkv": args.qkv_mode,
        "out": args.out_mode,
        "fc1": args.fc1_mode,
        "fc2": args.fc2_mode,
    }
    if args.qkv_mode == "fp32" and args.attention_impl == "qkv_padded_direct":
        raise ValueError("--attention-impl qkv_padded_direct requires --qkv-mode dd")
    if args.block_impl == "device_cached_fp32":
        if args.linear_impl != "cached":
            raise ValueError("--block-impl device_cached_fp32 requires --linear-impl cached")
        if any(value != "fp32" for value in modes.values()):
            raise ValueError("--block-impl device_cached_fp32 currently supports all-FP32 blocks only")
    weights = load_block_weights(ckpt, layer)
    dd_handles, dd_session_ms = load_dd_handles(layer, modes)
    linear_cache_slots = None
    linear_cache_ms: dict[str, Any] = {}
    if args.linear_impl == "cached":
        linear_cache_slots = {}
        next_slot = 0
        cache_specs: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = []
        if modes["qkv"] == "fp32":
            cache_specs.extend([("q", weights["q"]), ("k", weights["k"]), ("v", weights["v"])])
        if modes["out"] == "fp32":
            cache_specs.append(("out", weights["out"]))
        if modes["fc1"] == "fp32":
            cache_specs.append(("fc1", weights["fc1"]))
        if modes["fc2"] == "fp32":
            cache_specs.append(("fc2", weights["fc2"]))
        for name, (weight, bias) in cache_specs:
            linear_cache_slots[name] = next_slot
            linear_cache_ms[name] = cache_linear_weight(lib, next_slot, f"layer{layer}.{name}", weight, bias)
            next_slot += 1
    try:
        with tempfile.TemporaryDirectory(prefix=f"amd_gpu_fp32_l{layer}_") as td:
            if args.block_impl == "device_cached_fp32":
                if linear_cache_slots is None:
                    raise RuntimeError("device_cached_fp32 requires cached linear slots")
                full, timings = run_device_cached_fp32_block(lib, hidden, weights, linear_cache_slots)
                tensors: dict[str, np.ndarray] = {}
            else:
                full, timings, tensors = run_block(
                    layer=layer,
                    hidden=hidden,
                    weights=weights,
                    lib=lib,
                    tmp=pathlib.Path(td),
                    modes=modes,
                    linear_binary=args.linear_binary,
                    linear_iters=args.linear_iters,
                    linear_impl=args.linear_impl,
                    attention_impl=args.attention_impl,
                    dd_handles=dd_handles,
                    linear_cache_slots=linear_cache_slots,
                    save_debug_tensors=args.save_debug_tensors,
                )
    finally:
        lib.siglip_gpu_workspace_free()

    intermediate_comparisons = None
    if not args.no_compare and args.block_impl == "python":
        intermediate_comparisons = {}
        for name, arr in {
            "norm1": tensors["norm1"],
            "after_attn": tensors["after_attn"],
            "norm2": tensors["norm2"],
            "mlp_output": tensors["mlp_output"],
        }.items():
            key = f"layer{layer}_{name}"
            if key in probe:
                intermediate_comparisons[name] = compare(arr, as_f32(probe[key][args.index : args.index + 1]))

    result = {
        "purpose": "SigLIP block with selectable HIP/hipBLAS FP32 linears, ORT/DD NPU linears, and HIP glue.",
        "layer": layer,
        "probe": args.probe,
        "input_key": input_key,
        "hf_key": None if args.no_compare else hf_key,
        "index": args.index,
        "modes": modes,
        "attention_impl": args.attention_impl if args.qkv_mode == "fp32" else (
            "qkv_padded_direct" if args.attention_impl == "qkv_padded_direct" else "pack_fused"
        ),
        "linear_impl": args.linear_impl,
        "block_impl": args.block_impl,
        "linear_binary": args.linear_binary,
        "lib": args.lib,
        "dd_session_ms": dd_session_ms,
        "linear_cache_ms": linear_cache_ms,
        "linear_cache_copy_bytes": summarize_linear_cache_copy_bytes(linear_cache_ms),
        "comparison": None if hf_ref is None else compare(full, hf_ref),
        "intermediate_comparisons": intermediate_comparisons,
        "timings": timings,
    }
    out_json = pathlib.Path(args.output_json)
    out_npz = pathlib.Path(args.output_npz)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    npz_tensors = {
        "full_hybrid_output": full,
        f"layer{layer}_output_hybrid": full,
    }
    for name in ("after_attn", "norm1", "norm2", "mlp_output"):
        if name in tensors:
            npz_tensors[name] = tensors[name]
    npz_tensors.update({k: v for k, v in tensors.items() if k not in npz_tensors})
    np.savez_compressed(
        out_npz,
        **npz_tensors,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
