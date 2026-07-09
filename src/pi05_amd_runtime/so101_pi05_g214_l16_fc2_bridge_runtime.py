#!/usr/bin/env python3
"""Runtime wrapper for the SO101 layer16 fc2 G214 C ABI bridge."""

from __future__ import annotations

import ctypes
import os
import pathlib
import time
from typing import Any

import numpy as np

from .siglip_block import H, S, as_f32


REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BRIDGE_SO = REPO / "build/g214_l16_fc2_bridge_lib/libso101_pi05_g214_l16_fc2_bridge.so"
DEFAULT_XCLBIN = pathlib.Path(
    os.environ.get(
        "PI05_AMD_RUNTIME_XCLBIN",
        str(REPO / "external/ryzen_ai/flexml/flexml_extras/data/ryzen-ai/stx/llm-2x4x4.xclbin"),
    )
)
DEFAULT_DD_BASE_DIR = pathlib.Path(
    os.environ.get(
        "PI05_AMD_RUNTIME_DD_BASE_DIR",
        str(REPO / "external/ryzen_ai/ryzenai_dynamic_dispatch"),
    )
)
SCHEDULE_MODE_DESCRIPTIONS = {
    0: "tile_major_execute_wait_true_baseline",
    3: "chunk_major_execute_wait_true",
}


def default_tile_metas() -> list[pathlib.Path]:
    return [
        REPO
        / f"reports/so101_amd_npu_dd_siglip_l16_mlp_fc2_tile{tile}_real/partitioned/cache/MatMulNBits_0_meta.json"
        for tile in range(4)
    ]


def default_tile_partition_dirs() -> list[pathlib.Path]:
    return [
        REPO / f"reports/so101_amd_npu_dd_siglip_l16_mlp_fc2_tile{tile}_real/partitioned"
        for tile in range(4)
    ]


def fptr(x: np.ndarray) -> Any:
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class SO101Layer16FC2BridgeBackend:
    """Thin Python owner for the G214 layer16 fc2 C ABI backend."""

    def __init__(
        self,
        *,
        bridge_so: str | pathlib.Path = DEFAULT_BRIDGE_SO,
        tile_meta: list[str | pathlib.Path] | None = None,
        tile_partition_dir: list[str | pathlib.Path] | None = None,
        dd_base_dir: str | pathlib.Path = DEFAULT_DD_BASE_DIR,
        xclbin: str | pathlib.Path = DEFAULT_XCLBIN,
        kernel_prefix: str = "DPU",
        host_buffer_alignment: int = 4096,
        chunk_rows: int = 64,
        xrt_schedule_mode: int = 0,
    ) -> None:
        self.bridge_so = pathlib.Path(bridge_so)
        if not self.bridge_so.exists():
            raise FileNotFoundError(f"G214 bridge shared library not found: {self.bridge_so}")
        self.tile_meta = [pathlib.Path(p) for p in (tile_meta or default_tile_metas())]
        self.tile_partition_dir = [pathlib.Path(p) for p in (tile_partition_dir or default_tile_partition_dirs())]
        if len(self.tile_meta) != 4 or len(self.tile_partition_dir) != 4:
            raise ValueError("exactly four tile metadata and partition paths are required")
        self.dd_base_dir = pathlib.Path(dd_base_dir)
        self.xclbin = pathlib.Path(xclbin)
        self.kernel_prefix = kernel_prefix
        self.host_buffer_alignment = int(host_buffer_alignment)
        self.chunk_rows = int(chunk_rows)
        self.xrt_schedule_mode = int(xrt_schedule_mode)
        if self.xrt_schedule_mode not in SCHEDULE_MODE_DESCRIPTIONS:
            raise ValueError(
                "xrt_schedule_mode must be 0 or 3; wait=false modes are excluded from the runtime path"
            )
        self.closed = False
        self.lib = self._load_lib(self.bridge_so)
        self.has_scheduled_run = hasattr(self.lib, "so101_l16_fc2_bridge_run_scheduled")
        if self.xrt_schedule_mode != 0 and not self.has_scheduled_run:
            raise RuntimeError("bridge shared library does not export so101_l16_fc2_bridge_run_scheduled")
        self.handle = ctypes.c_void_p()
        self._create()
        self.info = self._info()

    @staticmethod
    def _load_lib(path: pathlib.Path) -> ctypes.CDLL:
        lib = ctypes.CDLL(str(path))
        char_array = ctypes.POINTER(ctypes.c_char_p)
        lib.so101_l16_fc2_bridge_last_error.argtypes = []
        lib.so101_l16_fc2_bridge_last_error.restype = ctypes.c_char_p
        lib.so101_l16_fc2_bridge_create.argtypes = [
            char_array,
            char_array,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.so101_l16_fc2_bridge_create.restype = ctypes.c_int
        lib.so101_l16_fc2_bridge_destroy.argtypes = [ctypes.c_void_p]
        lib.so101_l16_fc2_bridge_destroy.restype = ctypes.c_int
        float_p = ctypes.POINTER(ctypes.c_float)
        double_p = ctypes.POINTER(ctypes.c_double)
        lib.so101_l16_fc2_bridge_run.argtypes = [
            ctypes.c_void_p,
            float_p,
            float_p,
            float_p,
            float_p,
            float_p,
            float_p,
            float_p,
            float_p,
            double_p,
            double_p,
            double_p,
            double_p,
        ]
        lib.so101_l16_fc2_bridge_run.restype = ctypes.c_int
        try:
            scheduled_run = lib.so101_l16_fc2_bridge_run_scheduled
        except AttributeError:
            scheduled_run = None
        if scheduled_run is not None:
            scheduled_run.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                float_p,
                float_p,
                float_p,
                float_p,
                float_p,
                float_p,
                float_p,
                float_p,
                double_p,
                double_p,
                double_p,
                double_p,
            ]
            scheduled_run.restype = ctypes.c_int
        size_p = ctypes.POINTER(ctypes.c_size_t)
        lib.so101_l16_fc2_bridge_info.argtypes = [
            ctypes.c_void_p,
            size_p,
            size_p,
            size_p,
            size_p,
            size_p,
            size_p,
        ]
        lib.so101_l16_fc2_bridge_info.restype = ctypes.c_int
        return lib

    def _last_error(self) -> str:
        raw = self.lib.so101_l16_fc2_bridge_last_error()
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            error = self._last_error()
            raise RuntimeError(f"{what} failed: {error}")

    def _create(self) -> None:
        meta_array_t = ctypes.c_char_p * 4
        metas = meta_array_t(*[str(path).encode("utf-8") for path in self.tile_meta])
        partitions = meta_array_t(*[str(path).encode("utf-8") for path in self.tile_partition_dir])
        rc = self.lib.so101_l16_fc2_bridge_create(
            metas,
            partitions,
            4,
            str(self.dd_base_dir).encode("utf-8"),
            str(self.xclbin).encode("utf-8"),
            self.kernel_prefix.encode("utf-8"),
            ctypes.c_size_t(self.host_buffer_alignment),
            ctypes.c_size_t(self.chunk_rows),
            ctypes.byref(self.handle),
        )
        self._check(rc, "so101_l16_fc2_bridge_create")

    def _info(self) -> dict[str, int]:
        values = [ctypes.c_size_t() for _ in range(6)]
        rc = self.lib.so101_l16_fc2_bridge_info(self.handle, *[ctypes.byref(v) for v in values])
        self._check(rc, "so101_l16_fc2_bridge_info")
        keys = [
            "resident_const_bytes",
            "per_call_xrt_activation_sync_bytes",
            "input_bytes_per_tile",
            "output_bytes_per_tile",
            "chunk_rows",
            "chunk_count",
        ]
        return {key: int(value.value) for key, value in zip(keys, values, strict=True)}

    def run_layer16_fc2(
        self,
        *,
        tiles: list[np.ndarray],
        bias: np.ndarray,
        after_attn: np.ndarray,
        want_mlp: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        if self.closed:
            raise RuntimeError("SO101Layer16FC2BridgeBackend is closed")
        if len(tiles) != 4:
            raise ValueError("exactly four fc2 tiles are required")
        tile_arrays = [as_f32(tile) for tile in tiles]
        for idx, tile in enumerate(tile_arrays):
            if tile.shape != (1, S, H):
                raise ValueError((f"tile{idx}", tile.shape))
        bias = as_f32(bias)
        after_attn = as_f32(after_attn)
        if bias.shape != (H,):
            raise ValueError(("bias", bias.shape))
        if after_attn.shape != (1, S, H):
            raise ValueError(("after_attn", after_attn.shape))

        mlp = np.empty((1, S, H), dtype=np.float32) if want_mlp else None
        full = np.empty((1, S, H), dtype=np.float32)
        total = ctypes.c_double()
        rne = ctypes.c_double()
        xrt = ctypes.c_double()
        hip_sum = ctypes.c_double()
        mlp_ptr = fptr(mlp) if mlp is not None else None

        wall_t0 = time.perf_counter()
        if self.xrt_schedule_mode == 0:
            rc = self.lib.so101_l16_fc2_bridge_run(
                self.handle,
                fptr(tile_arrays[0]),
                fptr(tile_arrays[1]),
                fptr(tile_arrays[2]),
                fptr(tile_arrays[3]),
                fptr(bias),
                fptr(after_attn),
                mlp_ptr,
                fptr(full),
                ctypes.byref(total),
                ctypes.byref(rne),
                ctypes.byref(xrt),
                ctypes.byref(hip_sum),
            )
            run_symbol = "so101_l16_fc2_bridge_run"
        else:
            rc = self.lib.so101_l16_fc2_bridge_run_scheduled(
                self.handle,
                ctypes.c_int(self.xrt_schedule_mode),
                fptr(tile_arrays[0]),
                fptr(tile_arrays[1]),
                fptr(tile_arrays[2]),
                fptr(tile_arrays[3]),
                fptr(bias),
                fptr(after_attn),
                mlp_ptr,
                fptr(full),
                ctypes.byref(total),
                ctypes.byref(rne),
                ctypes.byref(xrt),
                ctypes.byref(hip_sum),
            )
            run_symbol = "so101_l16_fc2_bridge_run_scheduled"
        python_wall = (time.perf_counter() - wall_t0) * 1000.0
        self._check(rc, run_symbol)

        input_sync = int(self.info["input_bytes_per_tile"]) * 4
        output_sync = int(self.info["output_bytes_per_tile"]) * 4
        impl = "g214_ctypes_cabi_layer16_fc2_bridge"
        if self.xrt_schedule_mode == 3:
            impl = "g220_ctypes_cabi_layer16_fc2_bridge_chunk_major_wait_true"
        return full, mlp, {
            "impl": impl,
            "xrt_schedule_mode": self.xrt_schedule_mode,
            "xrt_schedule_description": SCHEDULE_MODE_DESCRIPTIONS[self.xrt_schedule_mode],
            "run_symbol": run_symbol,
            "latency_ms": {
                "total": float(total.value),
                "hip_rne": float(rne.value),
                "xrt": float(xrt.value),
                "hip_bf16_sum": float(hip_sum.value),
                "python_wall": float(python_wall),
            },
            "copy_scope": "xrt_activation_sync",
            "copy_bytes": {
                "xrt_input_sync_bytes": input_sync,
                "xrt_output_sync_bytes": output_sync,
                "visible_boundary_bytes": input_sync + output_sync,
                "total_boundary_bytes": input_sync + output_sync,
            },
            "bridge_info": dict(self.info),
            "host_ptr_xrt_bo_sync_required": True,
            "device_resident_hip_xrt_zero_copy": False,
        }

    def close(self) -> None:
        if not self.closed:
            rc = self.lib.so101_l16_fc2_bridge_destroy(self.handle)
            self.closed = True
            self._check(rc, "so101_l16_fc2_bridge_destroy")

    def __enter__(self) -> "SO101Layer16FC2BridgeBackend":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not getattr(self, "closed", True):
                self.close()
        except Exception:
            pass
