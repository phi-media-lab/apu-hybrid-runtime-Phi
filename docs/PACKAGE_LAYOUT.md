# Package Layout

`src/pi05_amd_runtime/` is the accepted runtime source of truth.

`native/` contains the hardware-facing C++/HIP sources:

- `native/siglip/amd_gpu_siglip_kernels_lib.cpp`
- `native/action_slab/g346_full_slab_backend.cpp`
- `native/torch_ops/action_slab_dispatcher.cpp`

`scripts/` contains only the 18 compatibility shims retained for historical command
reproducibility. The packaged runtime does not import historical probe scripts as source of truth.

`docs/` contains the human-readable documentation surface:

- `docs/README.md` is the entrypoint.
- `docs/DOCS_ORGANIZATION_PLAN.md` describes how detailed analysis should be curated before push.
- `docs/analysis/`, `docs/design/`, `docs/benchmarks/`, `docs/operations/`, and `docs/evidence/`
  split narrative analysis from generated evidence.

`reports/` is intentionally pruned to the minimal evidence and required runtime artifacts for this
package migration:

- goal and boundary docs
- package completion audit
- deploy smoke and steady benchmark reports
- generated benchmark summaries
- small required reference/manifest artifacts

`external/` contains only small HF metadata/preprocessor files and SO101 MuJoCo scene assets. Large
HF safetensors are external assets documented in `docs/ASSETS.md`.
