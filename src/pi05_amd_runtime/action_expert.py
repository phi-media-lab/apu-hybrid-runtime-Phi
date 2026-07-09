"""Action expert runtime adapters for the AMD APU-specialized Pi0.5 stack."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time
import types
from typing import Any, Callable

from .build import NativeBuildConfig, build_action_slab_dispatcher


DISPATCHER_PLUS_PREFIX_CANDIDATE = "four_layer_slab_dispatcher_native_op_plus_prefix_compile"
DISPATCHER_CANDIDATE = "four_layer_slab_dispatcher_native_op_guarded"
ROWS = 712
HIDDEN = 2048
HEAD_DIM = 256


def _stat(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(float(value) for value in values)
    count = len(ordered)

    def percentile(p: float) -> float:
        if count == 1:
            return ordered[0]
        index = (count - 1) * (p / 100.0)
        lower = int(index)
        upper = min(lower + 1, count - 1)
        weight = index - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": count,
        "min": ordered[0],
        "mean": sum(ordered) / count,
        "p50": percentile(50),
        "p95": percentile(95),
        "max": ordered[-1],
    }


def _compile_forward(torch: Any, forward: Any, compile_kwargs: dict[str, Any]) -> Any:
    try:
        return torch.compile(forward, dynamic=False, **compile_kwargs)
    except TypeError:
        return torch.compile(forward, **compile_kwargs)


def tensor_meta(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): tensor_meta(val) for key, val in value.items()}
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


def _numel_for_shape(shape: list[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return int(out)


def prepare_dispatcher_tensor(
    tensor: Any,
    *,
    torch: Any,
    dtype: Any,
    shape: list[int],
    name: str,
) -> tuple[Any, dict[str, Any], int]:
    before = tensor_meta(tensor)
    original_dtype = str(getattr(tensor, "dtype", ""))
    original_contiguous = bool(tensor.is_contiguous()) if hasattr(tensor, "is_contiguous") else False
    original_numel = int(tensor.numel()) if hasattr(tensor, "numel") else -1
    expected_numel = _numel_for_shape(shape)
    if original_numel != expected_numel:
        raise RuntimeError(f"{name} has {original_numel} elements, expected {expected_numel}")
    converted = tensor.reshape(shape).to(dtype=dtype).contiguous()
    dtype_changed = original_dtype != str(dtype)
    contiguous_repair = not original_contiguous
    estimated_copy_bytes = int(converted.numel() * converted.element_size()) if (dtype_changed or contiguous_repair) else 0
    record = {
        "name": name,
        "before": before,
        "after": tensor_meta(converted),
        "target_shape": list(shape),
        "target_dtype": str(dtype),
        "dtype_changed": bool(dtype_changed),
        "contiguous_repair": bool(contiguous_repair),
        "estimated_copy_bytes": int(estimated_copy_bytes),
        "copy_accounting_method": "dtype/contiguity estimate without Python pointer inspection",
    }
    return converted, record, estimated_copy_bytes


def make_identity_forward(capture: dict[str, Any], index: int) -> Any:
    def identity_forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        del self, args, kwargs
        phase = str(capture.get("phase"))
        key = str(index)
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_identity_call_count_by_layer"][key] += 1
            capture.setdefault(f"{phase}_identity_input_meta_by_layer", {}).setdefault(key, tensor_meta(hidden_states))
        return hidden_states

    return identity_forward


def install_dispatcher_slab_wrapper(
    *,
    args: Any,
    torch: Any,
    layers: Any,
    capture: dict[str, Any],
) -> tuple[list[Any], Callable[[], None]]:
    slab_start = int(args.slab_start)
    slab_end = slab_start + int(args.slab_layers) - 1
    original_forwards = [layers[index].forward for index in range(slab_start, slab_end + 1)]

    def dispatcher_slab_forward(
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
            capture[f"{phase}_dispatcher_slab_call_count"] += 1
        if hidden_states is None or attention_mask is None or position_ids is None or cache_position is None:
            raise RuntimeError("dispatcher slab wrapper requires hidden_states, attention_mask, position_ids, and cache_position")
        if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
            raise RuntimeError("dispatcher slab wrapper requires two position embedding tensors")

        hidden, hidden_conv, hidden_copy_bytes = prepare_dispatcher_tensor(
            hidden_states,
            torch=torch,
            dtype=torch.bfloat16,
            shape=[1, ROWS, HIDDEN],
            name="hidden_bf16",
        )
        mask, mask_conv, mask_copy_bytes = prepare_dispatcher_tensor(
            attention_mask,
            torch=torch,
            dtype=torch.float32,
            shape=[1, 1, ROWS, ROWS],
            name="attention_mask_f32",
        )
        pos_ids, pos_ids_conv, pos_ids_copy_bytes = prepare_dispatcher_tensor(
            position_ids,
            torch=torch,
            dtype=torch.int64,
            shape=[1, ROWS],
            name="position_ids_i64",
        )
        cache_pos, cache_pos_conv, cache_pos_copy_bytes = prepare_dispatcher_tensor(
            cache_position,
            torch=torch,
            dtype=torch.int64,
            shape=[ROWS],
            name="cache_position_i64",
        )
        pos0, pos0_conv, pos0_copy_bytes = prepare_dispatcher_tensor(
            position_embeddings[0],
            torch=torch,
            dtype=torch.float32,
            shape=[1, ROWS, HEAD_DIM],
            name="position_embeddings0_f32",
        )
        pos1, pos1_conv, pos1_copy_bytes = prepare_dispatcher_tensor(
            position_embeddings[1],
            torch=torch,
            dtype=torch.float32,
            shape=[1, ROWS, HEAD_DIM],
            name="position_embeddings1_f32",
        )
        conversion_records = [hidden_conv, mask_conv, pos_ids_conv, cache_pos_conv, pos0_conv, pos1_conv]
        copy_bytes = (
            hidden_copy_bytes
            + mask_copy_bytes
            + pos_ids_copy_bytes
            + cache_pos_copy_bytes
            + pos0_copy_bytes
            + pos1_copy_bytes
        )
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_conversion_records"].append(conversion_records)
            capture[f"{phase}_estimated_conversion_copy_bytes"] += int(copy_bytes)
            capture.setdefault(f"{phase}_dispatcher_input_meta", tensor_meta(hidden_states))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        output = torch.ops.so101_pi05_g384.four_layer_slab(hidden, mask, pos_ids, cache_pos, pos0, pos1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if phase in {"prewarm", "measured"}:
            capture[f"{phase}_dispatcher_run_records"].append(
                {
                    "wall_ms": float(wall_ms),
                    "output": tensor_meta(output),
                    "estimated_conversion_copy_bytes": int(copy_bytes),
                }
            )
            capture.setdefault(f"{phase}_dispatcher_output_meta", tensor_meta(output))
        return output

    layers[slab_start].forward = types.MethodType(dispatcher_slab_forward, layers[slab_start])
    for index in range(slab_start + 1, slab_end + 1):
        layers[index].forward = types.MethodType(make_identity_forward(capture, index), layers[index])

    def restore() -> None:
        for index, original_forward in zip(range(slab_start, slab_end + 1), original_forwards, strict=True):
            layers[index].forward = original_forward

    capture["original_forward_types"] = [
        f"{type(forward).__module__}.{type(forward).__qualname__}" for forward in original_forwards
    ]
    capture["patch_order"] = (
        "apply legacy action cache mode, install dispatcher-backed layer0 four-layer slab wrapper and "
        "layers1-3 identity, then run guarded prewarm/measured action without deployment default change"
    )
    capture["dispatcher_candidate"] = DISPATCHER_CANDIDATE
    return original_forwards, restore


def build_dispatcher(args: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    config = NativeBuildConfig(
        repo_root=Path.cwd(),
        dispatcher_source=args.dispatcher_source,
        dispatcher_build_dir=args.dispatcher_build_dir,
        dispatcher_extension_name=args.dispatcher_extension_name,
        dispatcher_runner_lib=args.runner_lib,
        dispatcher_weight_manifest=args.weight_manifest,
        allow_reexec=False,
    )
    build = build_action_slab_dispatcher(config)
    return build.get("source_summary", {}), build


def apply_dispatcher_plus_prefix_compile_candidate(
    *,
    args: Any,
    torch: Any,
    policy: Any,
    started: float | None = None,
    stat_fn: Callable[[list[float]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Callable[[], None]]:
    """Install the accepted dispatcher-native-op plus prefix-compile action path."""

    stat = stat_fn or _stat
    started = time.perf_counter() if started is None else started

    dispatcher_args = SimpleNamespace(
        artifact_dir=args.action_dispatcher_slab_source.parent,
        dispatcher_source=args.action_dispatcher_slab_source,
        dispatcher_build_dir=args.action_dispatcher_slab_build_dir,
        dispatcher_extension_name=args.action_dispatcher_slab_extension_name,
        runner_lib=args.action_dispatcher_slab_runner_lib,
        weight_manifest=args.action_dispatcher_slab_weight_manifest,
        slab_start=0,
        slab_layers=4,
    )
    source, build = build_dispatcher(dispatcher_args)
    if build.get("build_pass") is not True:
        raise RuntimeError(f"dispatcher action slab build/load failed: {build}")
    if not hasattr(torch.ops, "so101_pi05_g384") or getattr(torch.ops.so101_pi05_g384, "four_layer_slab", None) is None:
        raise RuntimeError("dispatcher action slab op is not registered")

    lm = policy.model.paligemma_with_expert.paligemma.model.language_model
    capture: dict[str, Any] = {
        "phase": "measured",
        "prewarm_dispatcher_slab_call_count": 0,
        "measured_dispatcher_slab_call_count": 0,
        "prewarm_identity_call_count_by_layer": {str(index): 0 for index in range(1, 4)},
        "measured_identity_call_count_by_layer": {str(index): 0 for index in range(1, 4)},
        "prewarm_dispatcher_run_records": [],
        "measured_dispatcher_run_records": [],
        "prewarm_conversion_records": [],
        "measured_conversion_records": [],
        "prewarm_estimated_conversion_copy_bytes": 0,
        "measured_estimated_conversion_copy_bytes": 0,
    }
    original_forwards, restore_dispatcher = install_dispatcher_slab_wrapper(
        args=dispatcher_args,
        torch=torch,
        layers=lm.layers,
        capture=capture,
    )
    del original_forwards

    original_forward = lm.forward
    compile_kwargs = {
        "backend": args.compile_backend,
        "mode": args.compile_mode,
        "fullgraph": bool(args.compile_fullgraph),
    }
    compile_t0 = time.perf_counter()
    try:
        compiled = _compile_forward(torch, original_forward, compile_kwargs)
    except Exception:
        restore_dispatcher()
        raise
    lm.forward = compiled
    setup_s = time.perf_counter() - started
    summary: dict[str, Any] = {
        "candidate": DISPATCHER_PLUS_PREFIX_CANDIDATE,
        "applied": True,
        "target": (
            "policy.model.paligemma_with_expert.paligemma.model.language_model.forward "
            "with torch.ops.so101_pi05_g384.four_layer_slab for layers[0:4]"
        ),
        "torch_compile": True,
        "compile_kwargs": compile_kwargs,
        "dynamic": False,
        "compile_setup_s": time.perf_counter() - compile_t0,
        "setup_s": setup_s,
        "native_four_layer_slab": True,
        "dispatcher_native_op": True,
        "dispatcher_component": DISPATCHER_CANDIDATE,
        "dispatcher_source": source,
        "dispatcher_build": build,
        "composition_order": "install_dispatcher_slab_wrapper_then_compile_language_model_forward",
        "deployment_default_change_allowed_now": False,
        "production_route_change_allowed_now": False,
        "npu_route_allowed_now": False,
        "dispatcher_wrapper": {"capture": capture},
        "native_wrapper": {},
        "native_runner": {},
    }

    def restore_dispatcher_action_candidate() -> None:
        lm.forward = original_forward
        capture["phase"] = "restored"
        prewarm_run_ms = [float(row["wall_ms"]) for row in capture.get("prewarm_dispatcher_run_records", [])]
        measured_run_ms = [float(row["wall_ms"]) for row in capture.get("measured_dispatcher_run_records", [])]
        dispatcher_wrapper = {
            "capture": capture,
            "timing_ms": {
                "prewarm": stat(prewarm_run_ms),
                "measured": stat(measured_run_ms),
            },
            "copy_accounting": {
                "prewarm_estimated_conversion_copy_bytes": int(
                    capture.get("prewarm_estimated_conversion_copy_bytes", 0)
                ),
                "measured_conversion_copy_bytes": int(
                    capture.get("measured_estimated_conversion_copy_bytes", 0)
                ),
                "measured_conversion_copy_mib": float(
                    int(capture.get("measured_estimated_conversion_copy_bytes", 0)) / (1024.0 * 1024.0)
                ),
            },
            "measured_dispatcher_slab_call_count": int(capture.get("measured_dispatcher_slab_call_count", 0)),
            "measured_identity_call_count_by_layer": capture.get("measured_identity_call_count_by_layer", {}),
        }
        summary["dispatcher_wrapper"] = dispatcher_wrapper
        summary["native_wrapper"] = dispatcher_wrapper
        summary["native_component"] = {
            "dispatcher_native_op": True,
            "dispatcher_component": DISPATCHER_CANDIDATE,
        }
        summary["restore_order"] = "restore_compiled_forward_then_dispatcher_slab_wrapper"
        restore_dispatcher()

    return summary, restore_dispatcher_action_candidate
