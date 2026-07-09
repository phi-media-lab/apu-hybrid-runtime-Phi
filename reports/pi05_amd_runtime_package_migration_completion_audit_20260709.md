# Pi0.5 AMD Runtime Package Migration Completion Audit

- generated_at_utc: `2026-07-09T02:07:15.432056+00:00`
- package_migration_complete: `True`
- thread_goal_can_be_marked_complete: `True`
- selected_next_step: `no_required_package_migration_step_remaining`
- remaining_required_work: `[]`

## Scope

Packaged AMD APU-specialized Pi0.5/SO101 runtime migration, deploy smoke, build smoke, route-warmup steady benchmarks, and report tooling.

## Current Package Boundary

- package files: `31`
- scanned files: `30`
- manifest artifacts: `54`
- required artifacts: `35`
- optional artifacts: `19`
- required script artifacts: `[]`

## Current Throughput Evidence

- 30x10 pass: `True`
- 30x10 route: `hybrid_npu`
- 30x10 model requests/s: `0.6597190466809235`
- 30x10 actions/control steps/s: `1.9791571400427705`
- 30x10 route mean s: `0.5727755135914776`
- 30x10 action mean s: `0.8589141698088497`

## Checks

| Check | Pass | Detail |
|---|---:|---|
| `all_required_paths_exist` | `True` | All source evidence reports and docs must be present. |
| `runtime_goal_g403_complete` | `True` | The scoped runtime goal must already be completion-audited. |
| `package_boundary_audit_passes_live` | `True` | Accepted package code must not depend on historical top-level probe modules. |
| `artifact_manifest_ready` | `True` | Package deploy dry-run readiness depends on required artifacts existing. |
| `console_entrypoints_registered` | `True` | The accepted user-facing tools must be registered in pyproject.toml. |
| `native_build_smoke_passes` | `True` | Native SigLIP, action slab backend, and dispatcher build smoke must pass. |
| `packaged_deploy_smoke_passes` | `True` | The packaged CLI must run a real deploy-mode hybrid/NPU smoke. |
| `packaged_12x4_routewarm_passes` | `True` | The shorter warmup-separated steady benchmark must pass. |
| `packaged_30x10_routewarm_passes` | `True` | The longer warmup-separated steady benchmark must pass. |
| `summary_reports_generated_by_package_tool` | `True` | Benchmark summaries must be generated and internally usable. |
| `docs_record_current_package_migration_state` | `True` | Goal and boundary docs must reflect the current package migration evidence. |
| `scope_limits_preserved` | `True` | The migration completion claim must not become task-success, real-robot, or energy overclaim. |

## Non-Goal Future Work

- Repeat longer benchmarks only if confidence intervals are needed.
- Further action-expert optimization beyond the accepted migration/runtime goal.
- Real SO101 hardware entrypoint and safety validation.
- Energy or whole-system power measurement.

