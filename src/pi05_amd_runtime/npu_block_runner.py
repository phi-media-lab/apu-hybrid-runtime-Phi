#!/usr/bin/env python3
"""Run SigLIP layer0 as one Python process using ORT/DD NPU ops and HIP GPU glue."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import time

import numpy as np
import onnxruntime as ort


S = 256
H = 1152
I_PAD = 4352
TILE = 1152


def as_f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def ptr(x: np.ndarray) -> ctypes.c_void_p:
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def stat(x: np.ndarray) -> dict[str, float]:
    return {
        "min": float(x.min()),
        "mean": float(x.mean()),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }


def stat_list(xs: list[float]) -> dict[str, float | int | None]:
    if not xs:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(xs, dtype=np.float64)
    return {"count": int(arr.size), **stat(arr)}


def compare(got: np.ndarray, ref: np.ndarray) -> dict[str, object]:
    gf = got.reshape(got.shape[0], -1).astype(np.float32)
    rf = ref.reshape(ref.shape[0], -1).astype(np.float32)
    diff = gf - rf
    cosine = np.sum(gf * rf, axis=1) / np.maximum(np.linalg.norm(gf, axis=1) * np.linalg.norm(rf, axis=1), 1e-12)
    rel_l2 = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(rf, axis=1), 1e-12)
    return {"cosine": stat(cosine), "relative_l2": stat(rel_l2), "abs_diff": stat(np.abs(diff).reshape(-1))}


COPY_KEYS = ("ort_input_bytes", "ort_output_bytes", "hip_h2d_bytes", "hip_d2h_bytes", "host_copy_bytes")


def add_copy_event(timings: dict[str, object], name: str, **kwargs: int) -> None:
    events = timings.setdefault("copy_events", [])
    if not isinstance(events, list):
        raise TypeError("copy_events must be a list")
    event: dict[str, int | str] = {"name": name}
    for key in COPY_KEYS:
        value = int(kwargs.get(key, 0))
        if value:
            event[key] = value
    events.append(event)


def f32_bytes(x: np.ndarray) -> int:
    return int(x.size * np.dtype(np.float32).itemsize)


def arr_bytes(arrays: list[np.ndarray | int] | tuple[np.ndarray | int, ...]) -> int:
    total = 0
    for item in arrays:
        if item is None:
            continue
        if isinstance(item, int):
            total += item
        else:
            total += int(item.nbytes)
    return int(total)


def finalize_copy_accounting(timings: dict[str, object]) -> dict[str, object]:
    events = timings.get("copy_events", [])
    if not isinstance(events, list):
        raise TypeError("copy_events must be a list")
    totals = {key: 0 for key in COPY_KEYS}
    for event in events:
        if not isinstance(event, dict):
            continue
        for key in COPY_KEYS:
            totals[key] += int(event.get(key, 0))
    totals["hip_boundary_bytes"] = totals["hip_h2d_bytes"] + totals["hip_d2h_bytes"]
    totals["ort_boundary_bytes"] = totals["ort_input_bytes"] + totals["ort_output_bytes"]
    totals["device_boundary_bytes"] = totals["hip_boundary_bytes"] + totals["ort_boundary_bytes"]
    totals["all_accounted_bytes"] = totals["device_boundary_bytes"] + totals["host_copy_bytes"]
    totals_mib = {key.replace("_bytes", "_mib"): value / (1024.0 * 1024.0) for key, value in totals.items()}
    return {"events": events, "totals_bytes": totals, "totals_mib": totals_mib}


def summarize_runs(runs: list[dict[str, object]], warmup_skip: int) -> dict[str, object]:
    def run_metric(run: dict[str, object], metric: str) -> float | None:
        comparison = run.get("comparison")
        if not isinstance(comparison, dict):
            return None
        stat_block = comparison.get(metric)
        if not isinstance(stat_block, dict):
            return None
        return float(stat_block["mean"])

    def summarize_subset(subset: list[dict[str, object]]) -> dict[str, object]:
        step_sums = []
        cosines = []
        rel_l2s = []
        per_step: dict[str, list[float]] = {}
        copy_totals: dict[str, list[float]] = {}
        for run in subset:
            timings = run["timings"]
            if not isinstance(timings, dict):
                raise TypeError("timings must be a dict")
            step_sums.append(float(timings["oneblock_steps_sum_ms"]))
            cosine = run_metric(run, "cosine")
            rel_l2 = run_metric(run, "relative_l2")
            if cosine is not None:
                cosines.append(cosine)
            if rel_l2 is not None:
                rel_l2s.append(rel_l2)
            steps = timings["steps_ms"]
            if not isinstance(steps, dict):
                raise TypeError("steps_ms must be a dict")
            for name, value in steps.items():
                per_step.setdefault(name, []).append(float(value))
            copy_accounting = timings.get("copy_accounting", {})
            if isinstance(copy_accounting, dict):
                totals = copy_accounting.get("totals_bytes", {})
                if isinstance(totals, dict):
                    for name, value in totals.items():
                        copy_totals.setdefault(str(name), []).append(float(value))
        return {
            "count": len(subset),
            "oneblock_steps_sum_ms": stat_list(step_sums),
            "cosine_mean": stat_list(cosines),
            "relative_l2_mean": stat_list(rel_l2s),
            "steps_ms": {name: stat_list(values) for name, values in sorted(per_step.items())},
            "copy_totals_bytes": {name: stat_list(values) for name, values in sorted(copy_totals.items())},
        }

    after = runs[warmup_skip:] if warmup_skip < len(runs) else runs
    return {
        "warmup_skip": int(warmup_skip),
        "all": summarize_subset(runs),
        "after_warmup": summarize_subset(after),
    }


def dd_session(model: str, cache: str) -> tuple[ort.InferenceSession, list[str], str, float]:
    custom_op = pathlib.Path.home() / "ryzen_ai-1.7.1/venv-official/deployment/lib/libonnx_custom_ops.so"
    so = ort.SessionOptions()
    so.register_custom_ops_library(str(custom_op))
    so.add_session_config_entry("dd_cache", str(pathlib.Path(cache).resolve()))
    so.add_session_config_entry("compile_fusion_rt", "True")
    so.add_session_config_entry("dd_root", str(pathlib.Path.home() / "ryzen_ai-1.7.1/venv-official"))
    so.enable_mem_pattern = False
    t0 = time.perf_counter()
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    session_ms = (time.perf_counter() - t0) * 1000.0
    return sess, [inp.name for inp in sess.get_inputs()], sess.get_outputs()[0].name, session_ms


def run_dd(
    handle: tuple[ort.InferenceSession, list[str], str, float],
    x: np.ndarray,
    timings: dict[str, object] | None = None,
    label: str = "dd",
) -> tuple[np.ndarray, float]:
    sess, inputs, out, _ = handle
    feed = as_f32(x)
    t0 = time.perf_counter()
    y = np.ascontiguousarray(sess.run([out], {inputs[0]: feed})[0], dtype=np.float32)
    if timings is not None:
        add_copy_event(timings, label, ort_input_bytes=feed.nbytes, ort_output_bytes=y.nbytes)
    return y, (time.perf_counter() - t0) * 1000.0


def run_dd_multi(
    handle: tuple[ort.InferenceSession, list[str], str, float],
    xs: list[np.ndarray],
    timings: dict[str, object] | None = None,
    label: str = "dd_multi",
) -> tuple[np.ndarray, float]:
    sess, inputs, out, _ = handle
    if len(inputs) != len(xs):
        raise ValueError(f"model expects {len(inputs)} inputs, got {len(xs)}")
    feeds = {name: as_f32(x) for name, x in zip(inputs, xs, strict=True)}
    t0 = time.perf_counter()
    y = np.ascontiguousarray(sess.run([out], feeds)[0], dtype=np.float32)
    if timings is not None:
        add_copy_event(
            timings,
            label,
            ort_input_bytes=sum(feed.nbytes for feed in feeds.values()),
            ort_output_bytes=y.nbytes,
        )
    return y, (time.perf_counter() - t0) * 1000.0


def load_lib(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    fargs = [ctypes.POINTER(ctypes.c_float)]
    lib.siglip_gpu_workspace_init.argtypes = []
    lib.siglip_gpu_workspace_free.argtypes = []
    lib.siglip_gpu_layernorm.argtypes = fargs * 4
    lib.siglip_gpu_layernorm_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_fused.argtypes = fargs * 7
    lib.siglip_gpu_attention_naive.argtypes = fargs * 7
    lib.siglip_gpu_attention_heads_fused.argtypes = fargs * 4
    lib.siglip_gpu_attention_heads_fused_persistent.argtypes = fargs * 4
    lib.siglip_gpu_attention_pack_fused_persistent.argtypes = fargs * 7
    lib.siglip_gpu_attention_qkv_padded_fused_persistent.argtypes = fargs * 5
    lib.siglip_gpu_add_out_bias_residual.argtypes = fargs * 5
    lib.siglip_gpu_add_out_bias_residual_persistent.argtypes = fargs * 5
    lib.siglip_gpu_gelu_tiles.argtypes = fargs * 6
    lib.siglip_gpu_gelu_tiles_persistent.argtypes = fargs * 6
    lib.siglip_gpu_sum_full.argtypes = fargs * 8
    lib.siglip_gpu_sum_full_persistent.argtypes = fargs * 8
    return lib


def call_timed(
    fn,
    *arrays: np.ndarray,
    timings: dict[str, object] | None = None,
    label: str = "gpu",
    h2d: list[np.ndarray | int] | tuple[np.ndarray | int, ...] | None = None,
    d2h: list[np.ndarray | int] | tuple[np.ndarray | int, ...] | None = None,
    gpu_staging: str = "device",
) -> float:
    h2d_bytes = arr_bytes(h2d or ())
    d2h_bytes = arr_bytes(d2h or ())
    t0 = time.perf_counter()
    ret = fn(*[ptr(a) for a in arrays])
    if ret != 0:
        raise RuntimeError(f"GPU function returned {ret}")
    if timings is not None:
        if gpu_staging == "managed":
            add_copy_event(timings, label, host_copy_bytes=h2d_bytes + d2h_bytes)
        elif gpu_staging == "pinned":
            add_copy_event(
                timings,
                label,
                hip_h2d_bytes=h2d_bytes,
                hip_d2h_bytes=d2h_bytes,
                host_copy_bytes=h2d_bytes + d2h_bytes,
            )
        else:
            add_copy_event(timings, label, hip_h2d_bytes=h2d_bytes, hip_d2h_bytes=d2h_bytes)
    return (time.perf_counter() - t0) * 1000.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--lib", default="build/libamd_siglip_kernels.so")
    p.add_argument("--probe", default="reports/pi05_siglip_layer0_probe_20260703.npz")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--input-key", default="")
    p.add_argument("--hf-key", default="")
    p.add_argument("--no-compare", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output-json", default="reports/amd_gpu_npu_oneblock_l0_i0_20260703.json")
    p.add_argument("--output-npz", default="reports/amd_gpu_npu_oneblock_l0_i0_20260703.npz")
    p.add_argument("--attention", choices=["naive", "hipblas", "heads", "pack"], default="heads")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--warmup-skip", type=int, default=2)
    p.add_argument("--persistent", action="store_true")
    p.add_argument("--gpu-staging", choices=["device", "pinned", "managed"], default=os.environ.get("SIGLIP_GPU_STAGING", "device"))
    p.add_argument("--qkv-model", default="")
    p.add_argument("--qkv-cache", default="")
    p.add_argument("--qkv-gpu-direct", action="store_true")
    p.add_argument("--fc2-multi-model", default="")
    p.add_argument("--fc2-multi-cache", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["SIGLIP_GPU_STAGING"] = args.gpu_staging
    layer = int(args.layer)
    lib = load_lib(args.lib)
    if args.persistent:
        ret = lib.siglip_gpu_workspace_init()
        if ret != 0:
            raise RuntimeError(f"workspace init returned {ret}")
    probe = np.load(args.probe)
    input_key = args.input_key or ("embedding_output" if layer == 0 else f"layer{layer}_input")
    hf_key = args.hf_key or f"layer{layer}_output"
    emb = as_f32(probe[input_key][args.index : args.index + 1])
    hf_ref = None if args.no_compare else as_f32(probe[hf_key][args.index : args.index + 1])

    prefix = f"reports/pi05_siglip_l{layer}"
    dd_prefix = f"reports/amd_npu_dd_siglip_l{layer}"

    weights = {
        "ln1": np.load(f"{prefix}_layer_norm1_weights_20260703.npz"),
        "ln2": np.load(f"{prefix}_layer_norm2_weights_20260703.npz"),
        "q": np.load(f"{prefix}_q_proj_matmulnbits_20260703.npz"),
        "k": np.load(f"{prefix}_k_proj_matmulnbits_20260703.npz"),
        "v": np.load(f"{prefix}_v_proj_matmulnbits_20260703.npz"),
        "out": np.load(f"{prefix}_out_proj_matmulnbits_20260703.npz"),
        "fc1": np.load(f"{prefix}_mlp_fc1_p4352_matmulnbits_20260703.npz"),
        "fc2": np.load(f"{prefix}_mlp_fc2_tile0_matmulnbits_20260703.npz"),
    }

    models = {
        "out": f"{dd_prefix}_out_proj_real/partitioned/siglip_l{layer}_out_proj_real_dd.onnx",
        "fc1": f"{dd_prefix}_mlp_fc1_p4352_real/partitioned/siglip_l{layer}_mlp_fc1_p4352_real_dd.onnx",
    }
    if args.fc2_multi_model:
        models["fc2multi"] = args.fc2_multi_model
    else:
        models.update(
            {
                "fc20": f"{dd_prefix}_mlp_fc2_tile0_real/partitioned/siglip_l{layer}_mlp_fc2_tile0_real_dd.onnx",
                "fc21": f"{dd_prefix}_mlp_fc2_tile1_real/partitioned/siglip_l{layer}_mlp_fc2_tile1_real_dd.onnx",
                "fc22": f"{dd_prefix}_mlp_fc2_tile2_real/partitioned/siglip_l{layer}_mlp_fc2_tile2_real_dd.onnx",
                "fc23": f"{dd_prefix}_mlp_fc2_tile3_real/partitioned/siglip_l{layer}_mlp_fc2_tile3_real_dd.onnx",
            }
        )
    if args.qkv_model:
        models["qkv"] = args.qkv_model
    else:
        models.update(
            {
                "q": f"{dd_prefix}_q_proj_real/partitioned/siglip_l{layer}_q_proj_real_dd.onnx",
                "k": f"{dd_prefix}_k_proj_real/partitioned/siglip_l{layer}_k_proj_real_dd.onnx",
                "v": f"{dd_prefix}_v_proj_real/partitioned/siglip_l{layer}_v_proj_real_dd.onnx",
            }
        )
    handles = {}
    session_ms = {}
    for name, model in models.items():
        if name == "qkv" and args.qkv_cache:
            cache = args.qkv_cache
        elif name == "fc2multi" and args.fc2_multi_cache:
            cache = args.fc2_multi_cache
        else:
            cache = str(pathlib.Path(model).parent / "cache")
        handles[name] = dd_session(model, cache)
        session_ms[name] = handles[name][3]

    def run_block() -> tuple[dict[str, object], dict[str, np.ndarray]]:
        timings: dict[str, object] = {"steps_ms": {}}
        norm1 = np.empty((1, S, H), dtype=np.float32)
        layernorm_fn = lib.siglip_gpu_layernorm_persistent if args.persistent else lib.siglip_gpu_layernorm
        attention_heads_fn = (
            lib.siglip_gpu_attention_heads_fused_persistent if args.persistent else lib.siglip_gpu_attention_heads_fused
        )
        out_bias_fn = (
            lib.siglip_gpu_add_out_bias_residual_persistent if args.persistent else lib.siglip_gpu_add_out_bias_residual
        )
        gelu_tiles_fn = lib.siglip_gpu_gelu_tiles_persistent if args.persistent else lib.siglip_gpu_gelu_tiles
        sum_full_fn = lib.siglip_gpu_sum_full_persistent if args.persistent else lib.siglip_gpu_sum_full

        timings["steps_ms"]["gpu_norm1"] = call_timed(
            layernorm_fn,
            emb,
            as_f32(weights["ln1"]["weight"]),
            as_f32(weights["ln1"]["bias"]),
            norm1,
            timings=timings,
            label="gpu_norm1",
            h2d=[emb, f32_bytes(weights["ln1"]["weight"]), f32_bytes(weights["ln1"]["bias"])],
            d2h=[norm1],
            gpu_staging=args.gpu_staging,
        )

        qkv = None
        if "qkv" in handles:
            qkv, timings["steps_ms"]["npu_qkv_p4352"] = run_dd(
                handles["qkv"], norm1, timings=timings, label="npu_qkv_p4352"
            )
            if args.qkv_gpu_direct:
                q = k = v = None
            else:
                t_slice = time.perf_counter()
                q = as_f32(qkv[:, :, 0:H])
                k = as_f32(qkv[:, :, H : 2 * H])
                v = as_f32(qkv[:, :, 2 * H : 3 * H])
                timings["steps_ms"]["cpu_qkv_slice_copy"] = (time.perf_counter() - t_slice) * 1000.0
                add_copy_event(timings, "cpu_qkv_slice_copy", host_copy_bytes=q.nbytes + k.nbytes + v.nbytes)
        else:
            q, timings["steps_ms"]["npu_q"] = run_dd(handles["q"], norm1, timings=timings, label="npu_q")
            k, timings["steps_ms"]["npu_k"] = run_dd(handles["k"], norm1, timings=timings, label="npu_k")
            v, timings["steps_ms"]["npu_v"] = run_dd(handles["v"], norm1, timings=timings, label="npu_v")

        context_heads = np.empty((1, S, H), dtype=np.float32)
        if args.attention == "pack":
            if not args.persistent:
                raise ValueError("--attention pack requires --persistent")
            if args.qkv_gpu_direct:
                if qkv is None:
                    raise ValueError("--qkv-gpu-direct requires --qkv-model")
                timings["steps_ms"]["gpu_attention_qkv_padded_fused"] = call_timed(
                    lib.siglip_gpu_attention_qkv_padded_fused_persistent,
                    as_f32(qkv),
                    as_f32(weights["q"]["bias"]),
                    as_f32(weights["k"]["bias"]),
                    as_f32(weights["v"]["bias"]),
                    context_heads,
                    timings=timings,
                    label="gpu_attention_qkv_padded_fused",
                    h2d=[qkv, f32_bytes(weights["q"]["bias"]), f32_bytes(weights["k"]["bias"]), f32_bytes(weights["v"]["bias"])],
                    d2h=[context_heads],
                    gpu_staging=args.gpu_staging,
                )
            else:
                timings["steps_ms"]["gpu_attention_pack_fused"] = call_timed(
                    lib.siglip_gpu_attention_pack_fused_persistent,
                    q,
                    k,
                    v,
                    as_f32(weights["q"]["bias"]),
                    as_f32(weights["k"]["bias"]),
                    as_f32(weights["v"]["bias"]),
                    context_heads,
                    timings=timings,
                    label="gpu_attention_pack_fused",
                    h2d=[q, k, v, f32_bytes(weights["q"]["bias"]), f32_bytes(weights["k"]["bias"]), f32_bytes(weights["v"]["bias"])],
                    d2h=[context_heads],
                    gpu_staging=args.gpu_staging,
                )
        elif args.attention == "heads":
            if q is None or k is None or v is None:
                raise ValueError("--attention heads is incompatible with --qkv-gpu-direct")
            def to_heads(x: np.ndarray, bias: np.ndarray) -> np.ndarray:
                y = x + bias.reshape(1, 1, -1)
                return as_f32(y.reshape(1, S, 16, 72).transpose(0, 2, 1, 3).reshape(16, S, 72))

            t_pack = time.perf_counter()
            qh = to_heads(q, as_f32(weights["q"]["bias"]))
            kh = to_heads(k, as_f32(weights["k"]["bias"]))
            vh = to_heads(v, as_f32(weights["v"]["bias"]))
            timings["steps_ms"]["cpu_attention_pack_heads"] = (time.perf_counter() - t_pack) * 1000.0
            add_copy_event(timings, "cpu_attention_pack_heads", host_copy_bytes=qh.nbytes + kh.nbytes + vh.nbytes)
            timings["steps_ms"]["gpu_attention_heads"] = call_timed(
                attention_heads_fn,
                qh,
                kh,
                vh,
                context_heads,
                timings=timings,
                label="gpu_attention_heads",
                h2d=[qh, kh, vh],
                d2h=[context_heads],
                gpu_staging=args.gpu_staging,
            )
        else:
            if q is None or k is None or v is None:
                raise ValueError(f"--attention {args.attention} is incompatible with --qkv-gpu-direct")
            attention_fn = lib.siglip_gpu_attention_fused if args.attention == "hipblas" else lib.siglip_gpu_attention_naive
            timings["steps_ms"][f"gpu_attention_{args.attention}"] = call_timed(
                attention_fn,
                q,
                k,
                v,
                as_f32(weights["q"]["bias"]),
                as_f32(weights["k"]["bias"]),
                as_f32(weights["v"]["bias"]),
                context_heads,
                timings=timings,
                label=f"gpu_attention_{args.attention}",
                h2d=[q, k, v, f32_bytes(weights["q"]["bias"]), f32_bytes(weights["k"]["bias"]), f32_bytes(weights["v"]["bias"])],
                d2h=[context_heads],
                gpu_staging=args.gpu_staging,
            )
        out_dd, timings["steps_ms"]["npu_out_proj"] = run_dd(
            handles["out"], context_heads, timings=timings, label="npu_out_proj"
        )

        attn = np.empty((1, S, H), dtype=np.float32)
        after_attn = np.empty((1, S, H), dtype=np.float32)
        timings["steps_ms"]["gpu_out_bias_residual"] = call_timed(
            out_bias_fn,
            out_dd,
            as_f32(weights["out"]["bias"]),
            emb,
            attn,
            after_attn,
            timings=timings,
            label="gpu_out_bias_residual",
            h2d=[out_dd, f32_bytes(weights["out"]["bias"]), emb],
            d2h=[attn, after_attn],
            gpu_staging=args.gpu_staging,
        )

        norm2 = np.empty((1, S, H), dtype=np.float32)
        timings["steps_ms"]["gpu_norm2"] = call_timed(
            layernorm_fn,
            after_attn,
            as_f32(weights["ln2"]["weight"]),
            as_f32(weights["ln2"]["bias"]),
            norm2,
            timings=timings,
            label="gpu_norm2",
            h2d=[after_attn, f32_bytes(weights["ln2"]["weight"]), f32_bytes(weights["ln2"]["bias"])],
            d2h=[norm2],
            gpu_staging=args.gpu_staging,
        )
        fc1, timings["steps_ms"]["npu_fc1"] = run_dd(handles["fc1"], norm2, timings=timings, label="npu_fc1")
        tiles = [np.empty((1, S, TILE), dtype=np.float32) for _ in range(4)]
        timings["steps_ms"]["gpu_gelu_tiles"] = call_timed(
            gelu_tiles_fn,
            fc1,
            as_f32(weights["fc1"]["bias"]),
            tiles[0],
            tiles[1],
            tiles[2],
            tiles[3],
            timings=timings,
            label="gpu_gelu_tiles",
            h2d=[fc1, f32_bytes(weights["fc1"]["bias"])],
            d2h=tiles,
            gpu_staging=args.gpu_staging,
        )
        mlp = np.empty((1, S, H), dtype=np.float32)
        full = np.empty((1, S, H), dtype=np.float32)
        if "fc2multi" in handles:
            fc2_sum, timings["steps_ms"]["npu_fc2_multi_tile_sum"] = run_dd_multi(
                handles["fc2multi"], tiles, timings=timings, label="npu_fc2_multi_tile_sum"
            )
            timings["steps_ms"]["gpu_fc2_bias_residual"] = call_timed(
                out_bias_fn,
                fc2_sum,
                as_f32(weights["fc2"]["bias"]),
                after_attn,
                mlp,
                full,
                timings=timings,
                label="gpu_fc2_bias_residual",
                h2d=[fc2_sum, f32_bytes(weights["fc2"]["bias"]), after_attn],
                d2h=[mlp, full],
                gpu_staging=args.gpu_staging,
            )
        else:
            partials = []
            for i, tile in enumerate(tiles):
                y, dt = run_dd(handles[f"fc2{i}"], tile, timings=timings, label=f"npu_fc2_tile{i}")
                partials.append(y)
                timings["steps_ms"][f"npu_fc2_tile{i}"] = dt
            timings["steps_ms"]["gpu_sum_full"] = call_timed(
                sum_full_fn,
                partials[0],
                partials[1],
                partials[2],
                partials[3],
                as_f32(weights["fc2"]["bias"]),
                after_attn,
                mlp,
                full,
                timings=timings,
                label="gpu_sum_full",
                h2d=[partials[0], partials[1], partials[2], partials[3], f32_bytes(weights["fc2"]["bias"]), after_attn],
                d2h=[mlp, full],
                gpu_staging=args.gpu_staging,
            )
        steps = timings["steps_ms"]
        timings["oneblock_steps_sum_ms"] = float(sum(float(v) for v in steps.values()))
        timings["copy_accounting"] = finalize_copy_accounting(timings)
        return timings, {"full": full, "after_attn": after_attn, "norm1": norm1, "norm2": norm2, "mlp": mlp}

    runs = []
    tensors = None
    for _ in range(args.runs):
        timings, tensors = run_block()
        assert tensors is not None
        comparison = None if hf_ref is None else compare(tensors["full"], hf_ref)
        runs.append({"comparison": comparison, "timings": timings})
    assert tensors is not None
    result = {
        "layer": layer,
        "shape": list(tensors["full"].shape),
        "probe": args.probe,
        "input_key": input_key,
        "hf_key": None if hf_ref is None else hf_key,
        "attention": args.attention,
        "persistent": args.persistent,
        "gpu_staging": args.gpu_staging,
        "qkv_model": args.qkv_model or None,
        "qkv_gpu_direct": args.qkv_gpu_direct,
        "fc2_multi_model": args.fc2_multi_model or None,
        "runs": runs,
        "run_summary": summarize_runs(runs, args.warmup_skip),
        "comparison": runs[-1]["comparison"],
        "timings": {"dd_session_ms": session_ms, **runs[-1]["timings"]},
    }
    out_json = pathlib.Path(args.output_json)
    out_npz = pathlib.Path(args.output_npz)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(
        out_npz,
        full_hybrid_output=tensors["full"],
        **{f"layer{layer}_output_hybrid": tensors["full"]},
        after_attn=tensors["after_attn"],
        **{f"layer{layer}_after_attn_hybrid": tensors["after_attn"]},
        norm1=tensors["norm1"],
        **{f"layer{layer}_norm1_hybrid": tensors["norm1"]},
        norm2=tensors["norm2"],
        **{f"layer{layer}_norm2_hybrid": tensors["norm2"]},
        mlp_output=tensors["mlp"],
        **{f"layer{layer}_mlp_output_hybrid": tensors["mlp"]},
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
