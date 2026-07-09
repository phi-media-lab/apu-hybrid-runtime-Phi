# Pi0.5/SO101 Packaged Deploy Steady Benchmark Summary

Generated from:

- JSON: `reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.json`
- Markdown: `reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.md`

Command:

```bash
.venv-rocm721-gfx1150/bin/pi05-amd-runtime-deploy \
  --control-steps 12 \
  --n-action-steps 3 \
  --min-model-requests 4 \
  --json-out reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.json \
  --md-out reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.md
```

## Result

- `overall_pass=true`
- host: `amd`
- device: `AMD Radeon Graphics`
- PyTorch: `2.9.1+rocm7.2.1.gitff65f5bc`
- HIP: `7.2.53211-e1a6bc5663`
- MuJoCo: `3.7.0` with `egl`
- measurement mode: `deploy`
- executed route: `hybrid_npu`
- pure-GPU/exact-reference/raw-action/drift side branches: not executed
- action runtime candidate:
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`
- control steps: `12`
- model requests: `4`
- actions enqueued: `12`
- starvation count: `0`
- queue final length: `0`

## Throughput

All measured requests:

- rollout elapsed: `7.415400434 s`
- model requests per second: `0.539417936`
- actions/control steps per second: `1.618253809`
- nominal fixed control rate: `29.411764706 Hz`
- actual wall-clock control rate / nominal: `0.055020630`
- request wall mean: `1.850502624 s`
- chunk total mean: `1.842540765 s`
- route mean: `0.862344358 s`
- action mean: `0.882039430 s`

Drop-first steady tail (`requests 2-4`):

- chunk total mean: `1.507756446 s`
- route mean: `0.566184606 s`
- action mean: `0.863855435 s`
- layer1 extract mean: `0.063231197 s`
- projector mean: `0.004847767 s`
- postprocess mean: `0.000278083 s`
- model requests per second by chunk-total sum: `0.663237092`
- actions/control steps per second by chunk-total sum: `1.989711275`

The first measured request still contains a visible route warmup tail:

- request 1 route: `1.750823612 s`
- requests 2-4 route mean: `0.566184606 s`

Therefore the all-request value is the conservative packaged loop number, while
the drop-first tail better reflects the current steady-state hot path after the
hybrid/NPU route is warm.

## Copy Accounting

- entry count: `452`
- copy count: `452`
- total: `4454.520020 MiB`
- per model request: `1113.630005 MiB`

Largest visible directions:

- `runtime_internal_hip_glue_boundary`: `2431.816406 MiB`
- `runtime_internal_dd_visible_boundary`: `1936.000000 MiB`
- `processor_output_to_policy_input`: `28.131958 MiB`
- `gpu_resident_projector_to_action`: `16.000000 MiB`

This is instrumented logical boundary accounting, not a whole-system memory
traffic counter.

## Power Scope

- valid samples: `12`
- GPU package proxy mean: `46.307583 W`
- min / p50 / p95 / max: `45.079 / 46.079 / 47.0652 / 47.096 W`

This remains `rocm-smi` GPU package proxy only. It does not directly measure
NPU, CPU package, DRAM, wall, or whole-system power.

## Interpretation

This run replaces the earlier one-request smoke as the current packaged
deploy-loop throughput evidence. It validates the migrated package entrypoint
through multiple hybrid/NPU action chunks without relying on historical
`scripts/` runtime entrypoints.

It is still a runtime/action-loop benchmark only. It does not claim task success
or task-quality convergence.
