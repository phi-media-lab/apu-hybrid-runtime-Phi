"""Warm SO101 SigLIP runners for G47 hybrid/NPU and pure-GPU comparison."""

from __future__ import annotations

import os
import pathlib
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
from .siglip_range import apply_post_layernorm, compare


FP32_MODES = {"qkv": "fp32", "out": "fp32", "fc1": "fp32", "fc2": "fp32"}
DD_MODES = {"qkv": "dd", "out": "dd", "fc1": "dd", "fc2": "dd"}


def sum_timing(layers: dict[str, dict[str, Any]], key: str) -> float:
    return float(sum(float(entry["timings"].get(key, 0.0)) for entry in layers.values()))


class WarmSO101SiglipRuntime:
    """Reusable SigLIP runtime with persistent HIP workspace, weights, and DD sessions."""

    def __init__(
        self,
        *,
        checkpoint: str | pathlib.Path,
        post_layernorm_weights: str | pathlib.Path,
        dd_prefix: str = "reports/so101_amd_npu_dd_siglip",
        lib_path: str = "build/libamd_siglip_kernels.so",
        attention_impl: str = "fused",
        linear_binary: str = "build/amd_gpu_linear_hipblas",
        linear_iters: int = 1,
        fc2_backend_by_layer: dict[int, Any] | None = None,
    ) -> None:
        os.environ["AMD_SIGLIP_DD_PREFIX"] = dd_prefix
        self.checkpoint = pathlib.Path(checkpoint)
        self.post_layernorm_weights = str(post_layernorm_weights)
        self.dd_prefix = dd_prefix
        self.lib_path = lib_path
        self.attention_impl = attention_impl
        self.linear_binary = linear_binary
        self.linear_iters = linear_iters
        self.fc2_backend_by_layer = dict(fc2_backend_by_layer or {})
        self.layers = list(range(2, 27))
        self.range_layers = list(range(2, 16))
        self.suffix_layers = list(range(16, 27))
        self.closed = False

        init_t0 = time.perf_counter()
        weights_t0 = time.perf_counter()
        self.weights_by_layer = {layer: load_block_weights(self.checkpoint, layer) for layer in self.layers}
        self.weights_load_ms = (time.perf_counter() - weights_t0) * 1000.0

        self.lib = load_lib(self.lib_path)
        workspace_t0 = time.perf_counter()
        ret = self.lib.siglip_gpu_workspace_init()
        if ret != 0:
            raise RuntimeError(f"workspace init returned {ret}")
        self.workspace_init_ms = (time.perf_counter() - workspace_t0) * 1000.0

        cache_t0 = time.perf_counter()
        self.linear_cache_slots_by_layer: dict[int, dict[str, int]] = {}
        self.linear_cache_entries: dict[str, dict[str, Any]] = {}
        slot = 0
        for layer in self.layers:
            layer_slots: dict[str, int] = {}
            for name in ("q", "k", "v", "out", "fc1", "fc2"):
                cache_key = f"layer{layer}.{name}"
                layer_slots[name] = slot
                self.linear_cache_entries[cache_key] = cache_linear_weight(
                    self.lib,
                    slot,
                    cache_key,
                    *self.weights_by_layer[layer][name],
                )
                slot += 1
            self.linear_cache_slots_by_layer[layer] = layer_slots
        self.linear_cache_setup_ms = (time.perf_counter() - cache_t0) * 1000.0

        session_t0 = time.perf_counter()
        self.dd_handles_by_layer: dict[int, dict[str, Any]] = {}
        self.dd_session_ms_by_layer: dict[str, dict[str, float]] = {}
        for layer in self.suffix_layers:
            handles, session_ms = load_dd_handles(layer, DD_MODES)
            self.dd_handles_by_layer[layer] = handles
            self.dd_session_ms_by_layer[str(layer)] = session_ms
        self.dd_session_wall_ms = (time.perf_counter() - session_t0) * 1000.0
        self.init_wall_ms = (time.perf_counter() - init_t0) * 1000.0

    def close(self) -> None:
        if not self.closed:
            self.lib.siglip_gpu_workspace_free()
            self.closed = True

    def __enter__(self) -> "WarmSO101SiglipRuntime":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def setup_summary(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint),
            "post_layernorm_weights": self.post_layernorm_weights,
            "dd_prefix": self.dd_prefix,
            "lib_path": self.lib_path,
            "weights_load_ms": self.weights_load_ms,
            "workspace_init_ms": self.workspace_init_ms,
            "linear_cache_setup_ms": self.linear_cache_setup_ms,
            "dd_session_wall_ms": self.dd_session_wall_ms,
            "init_wall_ms": self.init_wall_ms,
            "linear_cache_entries": len(self.linear_cache_entries),
            "linear_cache_copy_bytes": summarize_linear_cache_copy_bytes(self.linear_cache_entries),
            "dd_session_ms_by_layer": self.dd_session_ms_by_layer,
            "fc2_backend_layers": sorted(self.fc2_backend_by_layer),
        }

    def _run_device_cached_fp32_layers(
        self,
        hidden: np.ndarray,
        layers: list[int],
    ) -> tuple[np.ndarray, dict[str, dict[str, Any]], dict[str, Any]]:
        hidden = as_f32(hidden)
        if hidden.shape != (1, S, H):
            raise ValueError(("hidden", hidden.shape))
        load_t0 = time.perf_counter()
        ret = self.lib.siglip_gpu_hidden_load(ptr(hidden))
        if ret != 0:
            raise RuntimeError(f"siglip_gpu_hidden_load returned {ret}")

        entries: dict[str, dict[str, Any]] = {}
        ln_weight_bytes_total = 0
        run_t0 = time.perf_counter()
        for layer in layers:
            weights = self.weights_by_layer[layer]
            slots = self.linear_cache_slots_by_layer[layer]
            ln1_gamma = as_f32(weights["ln1"][0])
            ln1_beta = as_f32(weights["ln1"][1])
            ln2_gamma = as_f32(weights["ln2"][0])
            ln2_beta = as_f32(weights["ln2"][1])
            ln_weight_bytes = int(ln1_gamma.nbytes + ln1_beta.nbytes + ln2_gamma.nbytes + ln2_beta.nbytes)
            layer_t0 = time.perf_counter()
            ret = self.lib.siglip_gpu_block_fp32_cached_inplace(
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
            entries[str(layer)] = {
                "impl": "device_cached_fp32",
                "modes": dict(FP32_MODES),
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
                },
            }

        out = np.empty((1, S, H), dtype=np.float32)
        ret = self.lib.siglip_gpu_hidden_read(ptr(out))
        if ret != 0:
            raise RuntimeError(f"siglip_gpu_hidden_read returned {ret}")
        timing = {
            "input_h2d_ms": (run_t0 - load_t0) * 1000.0,
            "wall_ms": (time.perf_counter() - run_t0) * 1000.0,
            "steps_total_ms": sum_timing(entries, "steps_total_ms"),
            "copy_bytes": add_mib(
                {
                    "input_h2d_bytes": int(hidden.nbytes),
                    "layernorm_weight_h2d_bytes": int(ln_weight_bytes_total),
                    "output_d2h_bytes": int(out.nbytes),
                    "total_boundary_bytes": int(hidden.nbytes + ln_weight_bytes_total + out.nbytes),
                }
            ),
        }
        return out, entries, timing

    def _run_dd_suffix(self, hidden: np.ndarray) -> tuple[np.ndarray, dict[str, dict[str, Any]], dict[str, Any]]:
        hidden = as_f32(hidden)
        entries: dict[str, dict[str, Any]] = {}
        run_t0 = time.perf_counter()
        for layer in self.suffix_layers:
            layer_t0 = time.perf_counter()
            full, timings, _ = run_block(
                layer=layer,
                hidden=hidden,
                weights=self.weights_by_layer[layer],
                lib=self.lib,
                tmp=None,
                modes=DD_MODES,
                linear_binary=self.linear_binary,
                linear_iters=self.linear_iters,
                linear_impl="cached",
                attention_impl=self.attention_impl,
                dd_handles=self.dd_handles_by_layer[layer],
                linear_cache_slots=self.linear_cache_slots_by_layer[layer],
                drop_unused_outputs=True,
                fc2_backend=self.fc2_backend_by_layer.get(layer),
            )
            entries[str(layer)] = {
                "impl": "inprocess_dd_suffix",
                "modes": dict(DD_MODES),
                "dd_session_ms": self.dd_session_ms_by_layer[str(layer)],
                "wall_ms": (time.perf_counter() - layer_t0) * 1000.0,
                "timings": timings,
            }
            hidden = full
        timing = {
            "wall_ms": (time.perf_counter() - run_t0) * 1000.0,
            "steps_total_ms": sum_timing(entries, "steps_total_ms"),
            "dd_total_ms": sum_timing(entries, "dd_total_ms"),
            "gpu_glue_total_ms": sum_timing(entries, "gpu_glue_total_ms"),
            "cpu_total_ms": sum_timing(entries, "cpu_total_ms"),
        }
        return hidden, entries, timing

    def run_hybrid(self, layer1: np.ndarray, *, exact_siglip: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        call_t0 = time.perf_counter()
        range_out, range_entries, range_timing = self._run_device_cached_fp32_layers(layer1, self.range_layers)
        layer26, suffix_entries, suffix_timing = self._run_dd_suffix(range_out)
        siglip = apply_post_layernorm(layer26, self.post_layernorm_weights)
        result = {
            "route": "warm_hybrid_npu",
            "range": [self.range_layers[0], self.range_layers[-1]],
            "suffix": [self.suffix_layers[0], self.suffix_layers[-1]],
            "call_wall_ms": (time.perf_counter() - call_t0) * 1000.0,
            "timing_summary": {
                "range_steps_total_ms": range_timing["steps_total_ms"],
                "range_wall_ms": range_timing["wall_ms"],
                "suffix_steps_total_ms": suffix_timing["steps_total_ms"],
                "suffix_wall_ms": suffix_timing["wall_ms"],
                "suffix_dd_total_ms": suffix_timing["dd_total_ms"],
                "suffix_gpu_glue_total_ms": suffix_timing["gpu_glue_total_ms"],
                "range_plus_suffix_steps_total_ms": range_timing["steps_total_ms"] + suffix_timing["steps_total_ms"],
            },
            "range_entries": range_entries,
            "suffix_entries": suffix_entries,
        }
        if exact_siglip is not None:
            result["comparison"] = compare(siglip, exact_siglip.astype(np.float32))
        return siglip, result

    def run_pure_gpu(self, layer1: np.ndarray, *, exact_siglip: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        call_t0 = time.perf_counter()
        layer26, entries, timing = self._run_device_cached_fp32_layers(layer1, self.layers)
        siglip = apply_post_layernorm(layer26, self.post_layernorm_weights)
        result = {
            "route": "warm_pure_gpu_fp32",
            "range": [self.layers[0], self.layers[-1]],
            "call_wall_ms": (time.perf_counter() - call_t0) * 1000.0,
            "timing_summary": {
                "range_steps_total_ms": timing["steps_total_ms"],
                "range_wall_ms": timing["wall_ms"],
            },
            "layer_entries": entries,
        }
        if exact_siglip is not None:
            result["comparison"] = compare(siglip, exact_siglip.astype(np.float32))
        return siglip, result
