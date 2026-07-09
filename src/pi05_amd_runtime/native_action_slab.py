"""Native no-profile action slab runtime helpers.

This module contains the small runtime subset that the warm action loop needs
for the optional ``four_layer_slab_native_guarded`` candidate. It intentionally
does not import the historical G342/G372 probe scripts.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import time
import types
from typing import Any, Callable

from .paths import default_repo_root


REPO = default_repo_root()
ROWS = 712
HIDDEN = 2048
HEAD_DIM = 256
NATIVE_CANDIDATE = "runtime_callable_no_profile_four_layer_slab_guarded_preflight"
EXPECTED_WORKSPACE_BYTES = 104441856
EXPECTED_PROFILE_DEBUG_BYTES = 0
G267_WEIGHT_MANIFEST = (
    REPO
    / "reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json"
)


class G346RunArgs(ctypes.Structure):
    _fields_ = [
        ("hidden_in_bf16", ctypes.c_void_p),
        ("hidden_out_bf16", ctypes.c_void_p),
        ("attention_mask_f32", ctypes.c_void_p),
        ("position_ids_i64", ctypes.c_void_p),
        ("cache_position_i64", ctypes.c_void_p),
        ("position_embeddings0_f32", ctypes.c_void_p),
        ("position_embeddings1_f32", ctypes.c_void_p),
        ("dynamic_cache_state", ctypes.c_void_p),
        ("profile_buffer", ctypes.c_void_p),
        ("hip_stream", ctypes.c_void_p),
    ]


def run_cmd(cmd: list[str], *, cwd: Path, timeout_s: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "cwd": str(cwd),
            "returncode": -1,
            "timed_out": True,
            "elapsed_s": time.perf_counter() - t0,
            "stdout_tail": str(exc.stdout or "").splitlines()[-80:],
            "stderr_tail": str(exc.stderr or "").splitlines()[-80:],
        }
    return {
        "cmd": cmd,
        "cwd": str(cwd),
        "returncode": int(proc.returncode),
        "timed_out": timed_out,
        "elapsed_s": time.perf_counter() - t0,
        "stdout_tail": proc.stdout.splitlines()[-80:],
        "stderr_tail": proc.stderr.splitlines()[-80:],
    }


def build_lib(args: Any) -> dict[str, Any]:
    if bool(getattr(args, "skip_build_lib", False)):
        return {"skipped": True, "returncode": 0, "cmd": [], "stdout_tail": [], "stderr_tail": [], "timed_out": False}
    args.lib.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.hipcc),
        "-O3",
        "-shared",
        "-fPIC",
        "--offload-arch=" + str(args.offload_arch),
        str(args.source),
        "-L" + str(args.rocm_lib),
        "-lhipblas",
        "-o",
        str(args.lib),
    ]
    return run_cmd(cmd, cwd=REPO, timeout_s=float(args.timeout_s))


def configure_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.so101_pi05_g346_full_slab_no_profile_runner_last_error.argtypes = []
    lib.so101_pi05_g346_full_slab_no_profile_runner_last_error.restype = ctypes.c_char_p
    lib.so101_pi05_g346_full_slab_no_profile_runner_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.so101_pi05_g346_full_slab_no_profile_runner_create.restype = ctypes.c_int
    lib.so101_pi05_g346_full_slab_no_profile_runner_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(G346RunArgs),
    ]
    lib.so101_pi05_g346_full_slab_no_profile_runner_run.restype = ctypes.c_int
    lib.so101_pi05_g346_full_slab_no_profile_runner_get_run_count.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    lib.so101_pi05_g346_full_slab_no_profile_runner_get_run_count.restype = ctypes.c_int
    lib.so101_pi05_g346_full_slab_no_profile_runner_get_workspace_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    lib.so101_pi05_g346_full_slab_no_profile_runner_get_workspace_bytes.restype = ctypes.c_int
    lib.so101_pi05_g346_full_slab_no_profile_runner_get_profile_debug_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    lib.so101_pi05_g346_full_slab_no_profile_runner_get_profile_debug_bytes.restype = ctypes.c_int
    lib.so101_pi05_g346_full_slab_no_profile_runner_destroy.argtypes = [ctypes.c_void_p]
    lib.so101_pi05_g346_full_slab_no_profile_runner_destroy.restype = None
    return lib


def configure_runner(lib_path: Path) -> ctypes.CDLL:
    return configure_lib(lib_path)


def last_error(lib: ctypes.CDLL) -> str:
    raw = lib.so101_pi05_g346_full_slab_no_profile_runner_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def tensor_meta(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): tensor_meta(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_meta(item) for item in value]
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {
            "shape": [int(dim) for dim in value.shape],
            "dtype": str(value.dtype),
            "device": str(value.device) if hasattr(value, "device") else None,
            "is_contiguous": bool(value.is_contiguous()) if hasattr(value, "is_contiguous") else None,
            "requires_grad": bool(getattr(value, "requires_grad", False)),
        }
    return str(type(value))


def numel_for_shape(shape: list[int]) -> int:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return int(numel)


def contiguous_ptr_tensor(
    tensor: Any,
    *,
    dtype: Any,
    shape: list[int],
    name: str,
    pointer_preserving_boundary: bool = False,
) -> tuple[Any, dict[str, Any], bool, int]:
    if (
        pointer_preserving_boundary
        and str(tensor.dtype) == str(dtype)
        and bool(tensor.is_contiguous())
        and int(tensor.numel()) == numel_for_shape(shape)
    ):
        record = {
            "name": name,
            "before": tensor_meta(tensor),
            "after": tensor_meta(tensor),
            "copied": False,
            "copy_bytes": 0,
            "pointer_preserving_fast_path": True,
            "target_shape": list(shape),
        }
        return tensor, record, False, 0
    before_ptr = int(tensor.data_ptr()) if hasattr(tensor, "data_ptr") else 0
    converted = tensor.reshape(shape).to(dtype=dtype).contiguous()
    after_ptr = int(converted.data_ptr())
    copied = before_ptr != after_ptr or str(tensor.dtype) != str(dtype) or not bool(tensor.is_contiguous())
    bytes_count = int(converted.numel() * converted.element_size()) if copied else 0
    return converted, {
        "name": name,
        "before": tensor_meta(tensor),
        "after": tensor_meta(converted),
        "copied": copied,
        "copy_bytes": bytes_count,
        "pointer_preserving_fast_path": False,
        "target_shape": list(shape),
    }, copied, bytes_count


def make_identity_forward(capture: dict[str, Any], index: int) -> Callable[..., Any]:
    def identity_forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        del self, args
        phase = str(capture.get("phase"))
        key = str(index)
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_identity_call_count_by_layer"][key] += 1
            capture.setdefault(f"{phase}_identity_input_meta_by_layer", {}).setdefault(key, tensor_meta(hidden_states))
            capture.setdefault(f"{phase}_identity_kwargs_meta_by_layer", {}).setdefault(key, tensor_meta(kwargs))
        return hidden_states

    return identity_forward


def install_native_slab_wrapper(
    *,
    args: Any,
    torch: Any,
    layers: Any,
    lib: ctypes.CDLL,
    handle: ctypes.c_void_p,
    capture: dict[str, Any],
) -> tuple[list[Any], Callable[[], None]]:
    slab_start = int(args.slab_start)
    slab_end = slab_start + int(args.slab_layers) - 1
    original_forwards = [layers[index].forward for index in range(slab_start, slab_end + 1)]

    def native_slab_forward(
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
        del self, past_key_values, use_cache, adarms_cond, kwargs
        phase = str(capture.get("phase"))
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_native_slab_call_count"] += 1
        if hidden_states is None or attention_mask is None or position_ids is None or cache_position is None:
            raise RuntimeError("native slab wrapper requires hidden_states, attention_mask, position_ids, and cache_position")
        if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
            raise RuntimeError("native slab wrapper requires two position embedding tensors")

        hidden, hidden_conv, _, hidden_copy_bytes = contiguous_ptr_tensor(
            hidden_states,
            dtype=torch.bfloat16,
            shape=[1, ROWS, HIDDEN],
            name="hidden_in_bf16",
            pointer_preserving_boundary=bool(getattr(args, "pointer_preserving_boundary", False)),
        )
        output = torch.empty_like(hidden)
        mask, mask_conv, _, mask_copy_bytes = contiguous_ptr_tensor(
            attention_mask,
            dtype=torch.float32,
            shape=[ROWS, ROWS],
            name="attention_mask_f32",
            pointer_preserving_boundary=bool(getattr(args, "pointer_preserving_boundary", False)),
        )
        pos_ids, pos_ids_conv, _, pos_ids_copy_bytes = contiguous_ptr_tensor(
            position_ids,
            dtype=torch.int64,
            shape=[1, ROWS],
            name="position_ids_i64",
            pointer_preserving_boundary=bool(getattr(args, "pointer_preserving_boundary", False)),
        )
        cache_pos, cache_pos_conv, _, cache_pos_copy_bytes = contiguous_ptr_tensor(
            cache_position,
            dtype=torch.int64,
            shape=[ROWS],
            name="cache_position_i64",
            pointer_preserving_boundary=bool(getattr(args, "pointer_preserving_boundary", False)),
        )
        pos0, pos0_conv, _, pos0_copy_bytes = contiguous_ptr_tensor(
            position_embeddings[0],
            dtype=torch.float32,
            shape=[ROWS, HEAD_DIM],
            name="position_embeddings0_f32",
            pointer_preserving_boundary=bool(getattr(args, "pointer_preserving_boundary", False)),
        )
        pos1, pos1_conv, _, pos1_copy_bytes = contiguous_ptr_tensor(
            position_embeddings[1],
            dtype=torch.float32,
            shape=[ROWS, HEAD_DIM],
            name="position_embeddings1_f32",
            pointer_preserving_boundary=bool(getattr(args, "pointer_preserving_boundary", False)),
        )

        stream = torch.cuda.current_stream(device=hidden.device) if torch.cuda.is_available() else None
        stream_value = int(getattr(stream, "cuda_stream", 0) or 0)
        run_args = G346RunArgs(
            ctypes.c_void_p(int(hidden.data_ptr())),
            ctypes.c_void_p(int(output.data_ptr())),
            ctypes.c_void_p(int(mask.data_ptr())),
            ctypes.c_void_p(int(pos_ids.data_ptr())),
            ctypes.c_void_p(int(cache_pos.data_ptr())),
            ctypes.c_void_p(int(pos0.data_ptr())),
            ctypes.c_void_p(int(pos1.data_ptr())),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(stream_value),
        )
        pointer_summary = {key: int(getattr(run_args, key) or 0) for key, _ctype in G346RunArgs._fields_}
        conversion_records = [hidden_conv, mask_conv, pos_ids_conv, cache_pos_conv, pos0_conv, pos1_conv]
        copy_bytes = hidden_copy_bytes + mask_copy_bytes + pos_ids_copy_bytes + cache_pos_copy_bytes + pos0_copy_bytes + pos1_copy_bytes
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_conversion_records"].append(conversion_records)
            capture[f"{phase}_conversion_copy_bytes"] += int(copy_bytes)
            capture[f"{phase}_pointer_summaries"].append(pointer_summary)
            capture.setdefault(f"{phase}_native_input_meta", tensor_meta(hidden_states))
            capture.setdefault(f"{phase}_native_output_meta", tensor_meta(output))

        if bool(args.sync_native_wrapper) and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rc = lib.so101_pi05_g346_full_slab_no_profile_runner_run(handle, ctypes.byref(run_args))
        if bool(args.sync_native_wrapper) and torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        error = last_error(lib)
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_native_run_records"].append({"rc": int(rc), "last_error": error, "wall_ms": float(wall_ms)})
        if int(rc) != 0:
            raise RuntimeError(f"native slab runner failed rc={rc}: {error}")
        return output

    layers[slab_start].forward = types.MethodType(native_slab_forward, layers[slab_start])
    for index in range(slab_start + 1, slab_end + 1):
        layers[index].forward = types.MethodType(make_identity_forward(capture, index), layers[index])

    def restore() -> None:
        for index, original_forward in zip(range(slab_start, slab_end + 1), original_forwards, strict=True):
            layers[index].forward = original_forward

    capture["original_forward_types"] = [
        f"{type(forward).__module__}.{type(forward).__qualname__}" for forward in original_forwards
    ]
    capture["patch_order"] = (
        "apply legacy action cache mode, install native C ABI layer0 four-layer slab wrapper and "
        "layers1-3 identity, then run guarded prewarm/measured action without deployment default change"
    )
    capture["native_candidate"] = NATIVE_CANDIDATE
    return original_forwards, restore


def runner_stat_queries(lib: ctypes.CDLL, handle: ctypes.c_void_p) -> dict[str, Any]:
    run_count = ctypes.c_ulonglong()
    run_count_rc = lib.so101_pi05_g346_full_slab_no_profile_runner_get_run_count(handle, ctypes.byref(run_count))
    workspace_bytes = ctypes.c_ulonglong()
    workspace_rc = lib.so101_pi05_g346_full_slab_no_profile_runner_get_workspace_bytes(handle, ctypes.byref(workspace_bytes))
    profile_debug_bytes = ctypes.c_ulonglong()
    profile_debug_rc = lib.so101_pi05_g346_full_slab_no_profile_runner_get_profile_debug_bytes(
        handle,
        ctypes.byref(profile_debug_bytes),
    )
    return {
        "run_count_rc": int(run_count_rc),
        "run_count": int(run_count.value),
        "workspace_rc": int(workspace_rc),
        "workspace_bytes": int(workspace_bytes.value),
        "profile_debug_rc": int(profile_debug_rc),
        "profile_debug_bytes": int(profile_debug_bytes.value),
    }
