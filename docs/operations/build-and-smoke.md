# Build And Smoke

This runbook separates source-only checks from full runtime checks.

Source-only checks should work after installing the Python package and ROCm build dependencies.
Full runtime checks additionally require restored model weights, native build outputs, and the
validated ROCm/PyTorch/XRT/RyzenAI environment.

## Install Editable Package

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

Install ROCm PyTorch and RyzenAI/XRT dependencies separately. Generic CPU-only PyTorch is not
sufficient for full deploy.

## Source-Only Checks

These checks do not require the multi-GB model weights:

```bash
python -m compileall -q src
pi05-amd-runtime-audit \
  --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json
pi05-amd-runtime-build \
  --smoke \
  --json-out reports/pi05_amd_runtime_build_smoke_latest.json
```

Expected source-only result:

- Python files compile;
- migration audit reports no package dependency on historical probe scripts;
- smoke build writes temporary build outputs under `build/runtime_artifact_smoke/`;
- smoke build report has `overall_pass=true`.

## Native Build

Build all accepted native components for the local AMD APU:

```bash
pi05-amd-runtime-build \
  --component all \
  --offload-arch gfx1150 \
  --json-out reports/pi05_amd_runtime_build_latest.json
```

Components:

| Component | Source | Output |
|---|---|---|
| SigLIP GPU kernels | `native/siglip/amd_gpu_siglip_kernels_lib.cpp` | `build/libamd_siglip_kernels.so` |
| prefix-LM slab backend | `native/action_slab/g346_full_slab_backend.cpp` | `build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/...so` |
| PyTorch dispatcher op | `native/torch_ops/action_slab_dispatcher.cpp` | `build/g389_dispatcher_native_op_prefix_compile_deploy_integration_preflight/...so` |

The dispatcher source is rewritten into the build directory with resolved runner-library and weight
manifest paths. The committed source should remain repo-relative and machine-independent.

## Dry Run

Use dry run to inspect resolved warm-loop argv and artifact status:

```bash
pi05-amd-runtime-deploy \
  --mode deploy \
  --control-steps 30 \
  --n-action-steps 3 \
  --min-model-requests 10 \
  --route-warmup-requests 1 \
  --dry-run
```

Dry run returns non-zero if required artifacts are missing. This is expected before restoring large
weights and building native outputs.

## Full Deploy Smoke

After restoring assets and building native outputs:

```bash
pi05-amd-runtime-deploy \
  --mode deploy \
  --control-steps 9 \
  --n-action-steps 3 \
  --min-model-requests 3 \
  --route-warmup-requests 1 \
  --json-out reports/pi05_amd_runtime_package_deploy_smoke_latest.json \
  --md-out reports/pi05_amd_runtime_package_deploy_smoke_latest.md
```

Expected result:

- `measurement_mode=deploy`;
- `executed_route=hybrid_npu`;
- no pure-GPU/exact-reference/action-drift side branches in measured deploy timing;
- route warmup requested and excluded from rollout timing;
- `starvation_count=0`;
- positive model-request and action/control throughput.

## Completion Audit

Run completion audit after source checks, build smoke, restored assets, and deploy smoke:

```bash
pi05-amd-runtime-completion-audit \
  --json-out reports/pi05_amd_runtime_package_migration_completion_audit_20260709.json \
  --md-out reports/pi05_amd_runtime_package_migration_completion_audit_20260709.md
```

The audit is a package-level consistency check. It does not replace a fresh deploy benchmark when
performance claims change.

## Common Failure Modes

| Symptom | Likely cause | Action |
|---|---|---|
| missing model weights | large assets not restored | follow `docs/operations/asset-restore.md` |
| HIP build cannot find `hipcc` | ROCm path mismatch | pass `--rocm-home` or update environment |
| dispatcher build imports CPU-only torch | wrong PyTorch wheel | install ROCm PyTorch stack |
| DD/NPU route cannot load | RyzenAI/XRT/DD path mismatch | check `docs/operations/amd-runtime-environment.md` |
| dry run reports missing build outputs | native build not run | run `pi05-amd-runtime-build --component all` |
