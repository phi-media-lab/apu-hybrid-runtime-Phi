# Pi0.5 AMD Runtime

Standalone source export for the AMD APU-specialized Pi0.5/SO101 inference runtime.

This repository contains the accepted packaged runtime surface:

- Python package and CLIs under `src/pi05_amd_runtime/`
- AMD native C++/HIP sources under `native/`
- optional legacy compatibility shims under `scripts/`
- curated design and analysis documentation under `docs/`
- minimal runtime evidence, manifests, and benchmark reports under `reports/`
- SO101 MuJoCo scene assets under `external/lerobot_notes_so101_sim/`

The runtime is not a pure-Python implementation. The package shell drives C++/HIP native backends
for SigLIP GPU kernels, the prefix-LM slab backend, and the PyTorch dispatcher native op.

## What Is Excluded

Large model weights are intentionally not committed:

- `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/model.safetensors`
- `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors`

Restore them before running real deploy or full completion audit. See
`docs/ASSETS.md` and `docs/runtime_assets.sha256`.

Generated build products under `build/` are also excluded. Rebuild them locally with
`pi05-amd-runtime-build`.

## Quick Start

Use the same AMD ROCm/RyzenAI environment that produced the included reports.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

Install the ROCm PyTorch stack and RyzenAI/XRT dependencies separately; generic PyPI `torch` is not
enough for this runtime. The validated local environment used ROCm 7.2.1, PyTorch
`2.9.1+rocm7.2.1`, XRT/RyzenAI deployment libraries, and gfx1150.

## Source-Tree Checks

These checks do not need the large model weights:

```bash
python -m compileall -q src
pi05-amd-runtime-audit --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json
pi05-amd-runtime-build --smoke --json-out reports/pi05_amd_runtime_build_smoke_latest.json
```

## Full Runtime Checks

After restoring external assets and building native outputs:

```bash
pi05-amd-runtime-deploy --dry-run \
  --control-steps 30 \
  --n-action-steps 3 \
  --min-model-requests 10 \
  --route-warmup-requests 1

pi05-amd-runtime-completion-audit \
  --json-out reports/pi05_amd_runtime_package_migration_completion_audit_20260709.json \
  --md-out reports/pi05_amd_runtime_package_migration_completion_audit_20260709.md
```

The source environment's latest completion audit records:

- `package_migration_complete=true`
- `thread_goal_can_be_marked_complete=true`
- `remaining_required_work=[]`
- current 30x10 route-warmup throughput: `0.659719047` model requests/s and `1.979157140` actions/s

## Documentation

Start with `docs/README.md`. The detailed push-ready documentation plan is in
`docs/DOCS_ORGANIZATION_PLAN.md`.

Narrative analysis belongs under `docs/`; generated benchmark/audit evidence belongs under
`reports/`.

## Entry Points

- `pi05-amd-runtime-deploy`
- `pi05-amd-runtime-build`
- `pi05-amd-runtime-audit`
- `pi05-amd-runtime-summary`
- `pi05-amd-runtime-completion-audit`

## Scope Limits

This runtime package demonstrates the local AMD APU-specialized Pi0.5/SO101 inference stack and its
hybrid GPU+NPU route. It does not claim real-robot safety, task success, or energy advantage.
