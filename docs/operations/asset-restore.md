# Asset Restore

This repo is designed to be pushable without committing multi-GB model weights or generated native
weight caches. Full deploy requires restoring the excluded weights at their exact paths and
verifying checksums.

## Required Large Assets

| Path | Size bytes | SHA256 |
|---|---:|---|
| `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/model.safetensors` | `9354050752` | `887f549c44f0178bfc375ef12376bd31b68b82050db0bb0161a842293905a420` |
| `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors` | `1659291248` | `f9a2fcca9e47c1ed3e6df998bf5d5d732545af2090443363cd2e4e2fdd21fd48` |

The checksum source of truth is:

```text
docs/runtime_assets.sha256
```

## Restore With Hugging Face CLI

Use a read token through normal Hugging Face tooling. Do not write tokens into shell history,
source files, docs, or reports.

```bash
huggingface-cli download zkxuerb/pi05_so101_pick_cube_v1_expert_only \
  model.safetensors \
  vision_encoder_g47_runner.safetensors \
  --local-dir external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only
```

Then verify:

```bash
sha256sum -c docs/runtime_assets.sha256
```

Expected output is two `OK` lines.

## Restore Prefix-LM Slab Cache

The native prefix-LM slab also needs its generated BF16 weight cache under:

```text
reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/weights_bf16/
```

The public repo keeps only the manifest at:

```text
reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json
```

That manifest contains the expected `relative_path`, byte size, and SHA256 for each BF16 weight
file. The full cache is generated runtime data, about `840 MiB`, and should be restored or
regenerated locally from the Pi0.5/SO101 model weights rather than committed.

## Included Small Assets

The package includes small metadata and runtime evidence needed for reproducibility:

- HF config/preprocessor/postprocessor metadata under `external/hf_small/...`;
- SO101 MuJoCo scene assets under `external/lerobot_notes_so101_sim/`;
- G110 reference tensors under `reports/`;
- post-layernorm weights under `reports/`;
- prefix-LM slab weight manifest under `reports/pi05_g267.../`.

These are small enough for the current repo context. If the target remote enforces a stricter binary
policy, move `.npz` files to Git LFS without changing their paths.

## What Must Not Be Committed

Do not commit:

- `model.safetensors`;
- `vision_encoder_g47_runner.safetensors`;
- generated prefix-LM slab BF16 weight cache files under `weights_bf16/`;
- Hugging Face tokens;
- virtual environments;
- generated native build outputs under `build/`;
- profiler databases or large traces.

## Restore Validation Checklist

After restore:

1. `sha256sum -c docs/runtime_assets.sha256`
2. `pi05-amd-runtime-deploy --mode deploy --dry-run`
3. `pi05-amd-runtime-build --component all --offload-arch gfx1150`
4. short deploy smoke from `docs/operations/build-and-smoke.md`

If dry run still reports missing required artifacts after restore, inspect the path in the dry-run
JSON. The runtime expects the exact repo-relative paths listed in `docs/runtime_assets.sha256`.
