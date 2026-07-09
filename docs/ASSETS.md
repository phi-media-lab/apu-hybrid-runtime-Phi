# Runtime Assets

This source tree is pushable without committing the multi-GB model weights or generated native
weight caches. Real deploy requires the following external files to be restored at their exact
paths.

## Required External Weights

| Path | Size Bytes | SHA256 |
|---|---:|---|
| `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/model.safetensors` | `9354050752` | `887f549c44f0178bfc375ef12376bd31b68b82050db0bb0161a842293905a420` |
| `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors` | `1659291248` | `f9a2fcca9e47c1ed3e6df998bf5d5d732545af2090443363cd2e4e2fdd21fd48` |

The remaining small HF config/preprocessor files are included in this tree.

## Required Generated Native Cache

The prefix-LM slab backend also expects a generated BF16 weight cache:

```text
reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/weights_bf16/
```

The public repo includes the small manifest:

```text
reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json
```

The manifest records the expected relative paths and per-file SHA256 values for the BF16 cache.
The cache itself is about `840 MiB` and must not be committed. Restore or regenerate it from the
restored Pi0.5/SO101 model weights before running the full native prefix-LM slab path.

## Restore From Hugging Face

Use a token with read access to the model repository:

```bash
huggingface-cli download zkxuerb/pi05_so101_pick_cube_v1_expert_only \
  model.safetensors \
  vision_encoder_g47_runner.safetensors \
  --local-dir external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only
```

Then verify checksums:

```bash
sha256sum -c docs/runtime_assets.sha256
```

## Included Binary Evidence

The G110 reference tensors and post-layernorm weights are included because they are required by the
current local runtime manifest and are small enough for normal git use in this project context:

- `reports/pi05_g110_so101_exact_siglip_reference_20260705_top.npz`
- `reports/pi05_g110_so101_exact_siglip_reference_20260705_wrist.npz`
- `reports/pi05_g110_so101_exact_siglip_reference_20260705_actions.npz`
- `reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz`

If the target remote has a strict binary-file policy, move these files to Git LFS and keep the same
paths.
