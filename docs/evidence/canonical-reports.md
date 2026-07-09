# Canonical Evidence Reports

Date: 2026-07-09
Scope: generated reports that substantiate the claims made by the standalone runtime docs.

Generated evidence remains under `../../reports/`. This file explains what each report proves and
what it does not prove.

For the public repository, generated reports are path-sanitized: machine-local prefixes are replaced
with placeholders such as `<repo>`, `<workspace>`, `<rocm-venv>`, and `<ryzenai-venv>`. These
placeholders preserve evidence structure without publishing local home-directory or virtualenv
paths.

## Core Package Evidence

| Report | Use it to prove | Do not use it to prove |
|---|---|---|
| `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.md` | current packaged deploy throughput, route warmup, stage means, copy accounting summary | task success, energy advantage, same-protocol pure-GPU speedup |
| `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.json` | machine-readable 30x10 metrics | broad claims not present in the summary |
| `../../reports/pi05_amd_runtime_package_migration_completion_audit_20260709.md` | package migration completeness and source/package checks | model quality or robot safety |
| `../../reports/pi05_g402_so101_amd_apu_specialized_inference_runtime_success_criteria_audit_20260709.md` | nine success-criteria audit, deploy-vs-verify boundary, pure-GPU baseline boundary, NPU evidence summary | final goal closure by itself |
| `../../reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.md` | scoped goal completion and accepted deploy profile | energy, real-robot success, new NPU routing |
| `../../reports/pi05_amd_runtime_scripts_boundary_audit_20260709.md` | scripts boundary and compatibility-shim audit | runtime performance |
| `../../reports/pi05_amd_runtime_build_smoke_latest.json` | source/native build smoke state | full deploy correctness |

## Accepted Deploy Profile Evidence

The accepted deploy profile is recorded in the G403 completion decision:

| Field | Value |
|---|---|
| route | `hybrid_npu` |
| action runtime candidate | `four_layer_slab_dispatcher_native_op_plus_prefix_compile` |
| command shape | bare deploy command plus loop/output arguments |
| policy | off |
| prewarm requests | `1` |

This supports the claim that the package has a single-path deploy-mode runtime, not just a verify
harness.

## Throughput Evidence

The canonical packaged throughput is the `30x10` route-warmup summary:

| Metric | Value |
|---|---:|
| rollout elapsed | `15.157967699 s` |
| model requests/s | `0.659719047` |
| actions/control steps/s | `1.979157140` |
| request wall mean | `1.512204998 s` |
| chunk total mean | `1.509120371 s` |
| route mean | `0.572775514 s` |
| action mean | `0.858914170 s` |

Allowed claim:

```text
Current packaged steady deploy-loop throughput is about 0.660 model requests/s and
1.979 actions/control steps/s.
```

Disallowed claim:

```text
This proves real SO101 task success or full-deploy speedup over pure-GPU.
```

## Pure-GPU And NPU Evidence

The standalone repo currently carries the G402 success-criteria audit and the final G403 decision.
Together they record:

- accepted deploy route is `hybrid_npu`;
- verify zero-drift is available for hybrid-vs-pure-GPU/raw action comparisons;
- NPU evidence includes DD invocation and root/XRT trace evidence;
- new NPU routing beyond the already proved SigLIP suffix path is future work.

Key G402/G403 facts to preserve in docs:

| Evidence item | Meaning |
|---|---|
| verify max action hybrid-vs-pure-GPU abs `0.0` | correctness parity gate |
| pure-GPU route not executed in deploy measured latency | deploy timing is not contaminated by verify side branches |
| route-level win about `52.911 ms` p50 | NPU suffix has route-level performance value |
| root `xdna_job` trace proof | hybrid path triggers real NPU execution |

## Copy Accounting Evidence

The `30x10` package summary records:

| Item | Value |
|---|---:|
| logical copy entries | `1130` |
| total logical boundary bytes | `11136.300049 MiB` |
| per measured model request | `1113.630005 MiB` |

Use this only as logical boundary accounting. It is not a physical DRAM traffic counter.

## Evidence Gaps

The following evidence is not yet present in the standalone package and should not be implied:

- same-protocol full-deploy pure-GPU benchmark;
- marker-scoped measured-request-only rocprof trace;
- NPU internal counter roofline;
- whole-system power or energy advantage measurement;
- real SO101 task success and safety validation.

## Push Review Checklist

Before push, check:

1. Docs cite only reports that exist in this repo or explicitly say a report remains external and
   non-canonical evidence.
2. Large raw evidence remains out of `docs/`.
3. Any copied JSON is small enough and required for audit.
4. Claim boundaries in docs match this file.
5. No private tokens or machine-local absolute paths are present.
6. Large raw profiler outputs and generated native weight caches remain outside git.
