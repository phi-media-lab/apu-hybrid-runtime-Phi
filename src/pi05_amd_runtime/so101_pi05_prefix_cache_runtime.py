#!/usr/bin/env python3
"""Guarded prefix-cache helpers for SO101 Pi0.5 action inference."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def tensor_digest(tensor: Any) -> dict[str, Any]:
    cpu_tensor = tensor.detach().cpu().contiguous()
    original_dtype = str(cpu_tensor.dtype)
    if original_dtype == "torch.bfloat16":
        cpu_tensor = cpu_tensor.float()
    arr = cpu_tensor.numpy()
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("utf-8"))
    digest.update(str(arr.dtype).encode("utf-8"))
    digest.update(arr.tobytes())
    return {
        "sha256": digest.hexdigest(),
        "shape": list(arr.shape),
        "dtype": f"{original_dtype}/{arr.dtype}",
    }


def sync_cuda(torch: Any, device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def prefix_identity(
    *,
    image_feature_order: list[str],
    img_masks: list[Any],
    tokens: Any,
    masks: Any,
    projected_overrides: dict[int, Any],
    effective_num_inference_steps: int,
) -> dict[str, Any]:
    components: dict[str, Any] = {
        "image_feature_order": list(image_feature_order),
        "effective_num_inference_steps": int(effective_num_inference_steps),
        "tokens": tensor_digest(tokens),
        "masks": tensor_digest(masks),
        "img_masks": [tensor_digest(mask) for mask in img_masks],
        "projected_overrides": {
            str(index): tensor_digest(projected_overrides[index])
            for index in sorted(projected_overrides)
        },
    }
    digest = hashlib.sha256()
    digest.update(str(components["image_feature_order"]).encode("utf-8"))
    digest.update(str(components["effective_num_inference_steps"]).encode("utf-8"))
    for item in [components["tokens"], components["masks"], *components["img_masks"]]:
        digest.update(item["sha256"].encode("utf-8"))
    for index in sorted(projected_overrides):
        digest.update(str(index).encode("utf-8"))
        digest.update(components["projected_overrides"][str(index)]["sha256"].encode("utf-8"))
    return {
        "sha256": digest.hexdigest(),
        "short": digest.hexdigest()[:16],
        "components": components,
    }


def patch_embed_image(module: Any, overrides: dict[int, Any]) -> Any:
    original = module.embed_image
    call_idx = 0

    def patched_embed_image(img: Any) -> Any:
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        if idx in overrides:
            return overrides[idx].to(device=img.device, dtype=img.dtype)
        return original(img)

    module.embed_image = patched_embed_image
    return original


@dataclass
class PrefixCacheEntry:
    identity: dict[str, Any]
    prefix_pad_masks: Any
    past_key_values: Any
    build_elapsed_s: float
    prefix_shape: list[int]
    prefix_valid_tokens: list[int]


def build_prefix_cache_entry(
    *,
    args: Any,
    torch: Any,
    policy: Any,
    images: list[Any],
    img_masks: list[Any],
    tokens: Any,
    masks: Any,
    projected_overrides: dict[int, Any],
    identity: dict[str, Any],
) -> PrefixCacheEntry:
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

    model = policy.model
    module = model.paligemma_with_expert
    original_embed_image = patch_embed_image(module, projected_overrides)
    try:
        sync_cuda(torch, args.device)
        start = time.perf_counter()
        with torch.inference_mode():
            prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
                images,
                img_masks,
                tokens,
                masks,
            )
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
            module.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001
            _, past_key_values = module.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
        sync_cuda(torch, args.device)
        elapsed_s = time.perf_counter() - start
    finally:
        module.embed_image = original_embed_image

    return PrefixCacheEntry(
        identity=identity,
        prefix_pad_masks=prefix_pad_masks,
        past_key_values=past_key_values,
        build_elapsed_s=elapsed_s,
        prefix_shape=list(prefix_embs.shape),
        prefix_valid_tokens=[int(value) for value in torch.sum(prefix_pad_masks, dim=1).detach().cpu().tolist()],
    )


def sample_actions_from_prefix_cache(
    *,
    args: Any,
    torch: Any,
    policy: Any,
    cache_entry: PrefixCacheEntry,
    noise: Any,
    num_steps: int,
) -> tuple[Any, float]:
    model = policy.model
    bsize = int(cache_entry.prefix_pad_masks.shape[0])
    device = noise.device

    sync_cuda(torch, args.device)
    start = time.perf_counter()
    with torch.inference_mode():
        dt_step = -1.0 / num_steps
        x_t = noise
        for step in range(num_steps):
            time_value = 1.0 + step * dt_step
            time_tensor = torch.tensor(time_value, dtype=torch.float32, device=device).expand(bsize)
            v_t = model.denoise_step(
                prefix_pad_masks=cache_entry.prefix_pad_masks,
                past_key_values=cache_entry.past_key_values,
                x_t=x_t,
                timestep=time_tensor,
            )
            x_t = x_t + dt_step * v_t
        original_action_dim = policy.config.output_features["action"].shape[0]
        actions = x_t[:, :, :original_action_dim]
    sync_cuda(torch, args.device)
    return actions, time.perf_counter() - start


class GuardedPrefixCache:
    def __init__(self) -> None:
        self.entry: PrefixCacheEntry | None = None
        self.hits = 0
        self.misses = 0

    def lookup(self, identity: dict[str, Any]) -> tuple[PrefixCacheEntry | None, str]:
        if self.entry is not None and self.entry.identity["sha256"] == identity["sha256"]:
            self.hits += 1
            return self.entry, "hit"
        self.misses += 1
        reason = "empty" if self.entry is None else "identity_mismatch"
        return None, reason

    def store(self, entry: PrefixCacheEntry) -> None:
        self.entry = entry

    def summary(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": int(self.hits),
            "misses": int(self.misses),
            "total_lookups": int(total),
            "hit_rate": float(self.hits / total) if total else 0.0,
            "current_identity_short": None if self.entry is None else self.entry.identity["short"],
        }


def to_numpy_f32(tensor: Any) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().float().cpu().numpy(), dtype=np.float32)
