# Pi0.5 AMD Runtime Scripts Boundary Audit

Generated: `2026-07-09T10:05:09+08:00`

## Purpose

This audit records the current migration boundary for the AMD APU-specialized
Pi0.5/SO101 runtime. The intended accepted runtime implementation now lives in
`src/pi05_amd_runtime/`; top-level files under `scripts/` are either legacy
compatibility shims or historical probe/report scripts.

## Accepted Package Surface

Package modules currently present under `src/pi05_amd_runtime/`: `31`.

Accepted console entrypoints:

- `pi05-amd-runtime-deploy = pi05_amd_runtime.cli:main`
- `pi05-amd-runtime-build = pi05_amd_runtime.build:main`
- `pi05-amd-runtime-audit = pi05_amd_runtime.migration_audit:main`
- `pi05-amd-runtime-summary = pi05_amd_runtime.benchmark_summary:main`
- `pi05-amd-runtime-completion-audit = pi05_amd_runtime.completion_audit:main`

Primary package runtime modules:

- `warm_multichunk_action_loop.py`
- `runtime.py`
- `cli.py`
- `config.py`
- `artifacts.py`
- `build.py`
- `vision_runtime.py`
- `vision.py`
- `siglip_block.py`
- `siglip_range.py`
- `siglip_compact_range.py`
- `npu_block_runner.py`
- `action_expert.py`
- `native_action_slab.py`
- `measure_rocm_smi_power.py`
- `migration_audit.py`
- `benchmark_summary.py`
- `completion_audit.py`

SO101 helper modules migrated into the package:

- `so101_motor_mujoco_adapter.py`
- `so101_mujoco_env.py`
- `so101_pi05_candidate_processor_smoke.py`
- `so101_pi05_candidate_model_smoke.py`
- `so101_pi05_exact_siglip_reference_export.py`
- `so101_pi05_live_hybrid_rollout_smoke.py`
- `so101_pi05_prefix_cache_runtime.py`
- `so101_pi05_warm_hybrid_gpu_compare.py`
- `so101_pi05_g214_l16_fc2_bridge_runtime.py`
- `so101_pi05_warm_steady_benchmark.py`

## Legacy Compatibility Shims

`scripts/` currently contains `18` Python files. All `18` are compatibility shims for package
modules:

- `scripts/amd_gpu_npu_oneblock_runner.py`
- `scripts/build_pi05_amd_runtime_artifacts.py`
- `scripts/measure_rocm_smi_power.py`
- `scripts/run_amd_gpu_compact_siglip_range_inprocess.py`
- `scripts/run_amd_gpu_fp32_oneblock.py`
- `scripts/run_amd_gpu_mixed_siglip_range.py`
- `scripts/so101_motor_mujoco_adapter.py`
- `scripts/so101_mujoco_env.py`
- `scripts/so101_pi05_candidate_model_smoke.py`
- `scripts/so101_pi05_candidate_processor_smoke.py`
- `scripts/so101_pi05_exact_siglip_reference_export.py`
- `scripts/so101_pi05_g214_l16_fc2_bridge_runtime.py`
- `scripts/so101_pi05_live_hybrid_rollout_smoke.py`
- `scripts/so101_pi05_prefix_cache_runtime.py`
- `scripts/so101_pi05_warm_hybrid_gpu_compare.py`
- `scripts/so101_pi05_warm_multichunk_action_loop.py`
- `scripts/so101_pi05_warm_steady_benchmark.py`
- `scripts/so101_siglip_warm_runtime.py`

These shims are retained for reproducibility of historical commands. They are
not the package source of truth.

## Historical Probe/Report Scripts

The standalone export does not include the historical probe/report scripts from the original
research workspace. Those files remain source-history evidence in the original workspace, but they
are not required by the packaged deploy/runtime path.

This is especially important for the G-series action expert and fc2 investigation
scripts: they remain useful evidence for the migration history, but accepted
runtime code no longer imports those probe modules.

## Dependency Scan

Command used to inspect package/runtime references:

```bash
rg -n "scripts/|scripts\\.|importlib\\.util|SourceFileLoader|ensure_scripts_path\\(|subprocess\\.run\\(\\[.*scripts|python scripts/" \
  src/pi05_amd_runtime pyproject.toml -g '*.py' -g 'pyproject.toml'
```

Relevant result categories:

- `src/pi05_amd_runtime/artifacts.py` records legacy shim paths.
- `src/pi05_amd_runtime/paths.py` still defines `ensure_scripts_path()` for
  historical probes, but packaged runtime modules do not call it.
- `src/pi05_amd_runtime/native_action_slab.py` has a docstring saying it does
  not import historical G342/G372 probe scripts.

No package runtime module imports or subprocesses a non-shim historical file
under `scripts/`.

The same boundary is now enforced by:

```bash
pi05-amd-runtime-audit --pretty --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json
```

Latest verifier result:

- `overall_pass=true`
- package files: `31`
- scanned files: `30` (`migration_audit.py` skips itself to avoid matching its own guard patterns)
- violation count: `0`
- manifest artifacts: `54`
- required artifacts: `35`
- optional artifacts: `19`
- script artifacts required by packaged deploy/runtime: `0`
- expected legacy shims present: `true`
- unexpected legacy shims: `[]`

`optional artifacts=19` because `scripts/build_pi05_amd_runtime_artifacts.py`
is recorded both under the historical `runtime_build_script` key and the clearer
`runtime_build_legacy_shim` alias. Both entries point at the same optional shim
file.

## Current Boundary Decision

The runtime migration boundary is now:

- accepted implementation: `src/pi05_amd_runtime/`
- accepted user-facing commands: package console scripts
- compatibility: `18` legacy shim files under `scripts/`, tracked as optional reproducibility
  artifacts in `ArtifactManifest`
- history/evidence: original probe/report files are intentionally not part of this standalone
  source export

The accepted package surface now also includes:

- `pi05-amd-runtime-summary`, which generates benchmark summary Markdown/JSON from packaged deploy
  JSON reports.
- `pi05-amd-runtime-completion-audit`, which verifies the scoped runtime completion decision,
  package boundary, build smoke, deploy smoke, route-warmup steady benchmarks, generated summaries,
  and scope limits.

`ArtifactManifest` records `runtime_benchmark_summary_module` and
`runtime_completion_audit_module` as required package artifacts, while all tracked `scripts/` paths
remain optional reproducibility shims.

The package deploy path has already been validated by
`reports/pi05_amd_runtime_package_deploy_smoke_20260709.{json,md}` with
`overall_pass=true` and executed route `hybrid_npu`.

The package deploy throughput path now also has warmup-separated steady evidence:

- `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.{json,md}`
- `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.{json,md}`
- generated summaries:
  `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.{json,md}`
  and
  `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.{json,md}`

The 30x10 route-warmup run passed with `overall_pass=true`, executed route `hybrid_npu`,
`10` measured model requests, `30` measured control steps, `0.659719047` model requests/s,
and `1.979157140` actions/control steps/s.

The packaged migration completion audit now passes:

- `reports/pi05_amd_runtime_package_migration_completion_audit_20260709.{json,md}`
- `package_migration_complete=true`
- `thread_goal_can_be_marked_complete=true`
- `remaining_required_work=[]`
- package files: `31`
- manifest artifacts: `54`
- required artifacts: `35`

## Remaining Work

The package migration completion audit claims the scoped package migration is complete. Remaining
useful work is outside that completion scope:

- Repeat longer warmup-separated packaged benchmarks if final throughput claims need confidence
  intervals rather than a single 30x10 sample.
- Continue reducing the action-expert dominated request wall time; packaging/migration evidence now
  has both deploy smoke and longer steady-route throughput coverage.
