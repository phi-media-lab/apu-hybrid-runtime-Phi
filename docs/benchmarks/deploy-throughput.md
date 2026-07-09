# Deploy Throughput

Date: 2026-07-09
Scope: canonical interpretation of packaged deploy-loop throughput and pure-GPU comparison policy.

Primary evidence:

- `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.md`
- `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.json`

## Benchmark Contract

| Item | Value |
|---|---|
| measurement mode | `deploy` |
| accepted route | `hybrid_npu` |
| action runtime candidate | `four_layer_slab_dispatcher_native_op_plus_prefix_compile` |
| route warmup | `1` request, excluded from rollout timing |
| measured model requests | `10` |
| measured actions/control steps | `30` |
| actions enqueued/request | `3` |
| side branches in measured latency | none |

The benchmark measures runtime/action-loop throughput. It does not claim real-robot task success,
policy quality, energy advantage, or safety.

## Headline Result

| Metric | Value |
|---|---:|
| rollout elapsed | `15.157967699 s` |
| model requests/s | `0.659719047` |
| actions/control steps/s | `1.979157140` |
| nominal fixed control rate | `29.411764706 Hz` |
| actual wall-clock / nominal | `0.067291343` |
| request wall mean | `1.512204998 s` |
| chunk total mean | `1.509120371 s` |
| chunk total p50 | `1.501104477 s` |
| route mean | `0.572775514 s` |
| action mean | `0.858914170 s` |
| dispatcher slab mean | `119.548086 ms` |

Interpretation:

```text
The current standalone runtime completes about 0.660 model requests/s.
Because the benchmark consumes 3 actions/request, this corresponds to about 1.979 wall-clock
actions/control steps/s.
```

This is much lower than the nominal control target because the policy forward is not fast enough to
serve every nominal control tick as a fresh model request.

## Warmup Handling

The route warmup is explicit:

| Warmup item | Value |
|---|---:|
| requested/completed | `1 / 1` |
| excluded from rollout timing | `true` |
| warmup wall | `2.949470693 s` |
| warmup chunk total | `2.927273980 s` |
| warmup route | `1.858279964 s` |
| warmup action | `0.928113986 s` |

This means the steady rollout no longer needs a post-hoc drop-first correction for the route path.

## Baseline Repeat Stability

The package summary compares the `30x10` run against a shorter `12x4` route-warmup run:

| Metric | `12x4` baseline | `30x10` target | Delta |
|---|---:|---:|---:|
| model requests/s | `0.662902556` | `0.659719047` | `-0.003183509` |
| actions/control steps/s | `1.988707667` | `1.979157140` | `-0.009550527` |
| chunk total mean | `1.502085003 s` | `1.509120371 s` | `0.007035369 s` |
| route mean | `0.567026383 s` | `0.572775514 s` | `0.005749130 s` |
| action mean | `0.858290922 s` | `0.858914170 s` | `0.000623248 s` |

The longer run preserves the same throughput level and is the current packaged steady benchmark.

## Copy Accounting

| Item | Value |
|---|---:|
| logical entry count | `1130` |
| logical copy count | `1130` |
| total logical boundary bytes | `11136.300049 MiB` |
| per measured model request | `1113.630005 MiB` |

This is not a whole-system physical DRAM/UMA traffic counter. It is a software-visible boundary
ledger used to discuss framework/runtime movement honestly.

## Pure-GPU Apple-To-Apple Boundary

Current status:

| Question | Answer |
|---|---|
| Does deploy execute pure-GPU in measured latency? | No |
| Is pure-GPU available as a baseline? | Yes, through verify/control runs |
| Is hybrid-vs-pure-GPU action correctness checked? | Yes, max_abs `0.0` in verify gates |
| Is there route-level NPU latency evidence? | Yes, about `52.911 ms` p50 win |
| Is there same-protocol full-deploy pure-GPU throughput? | Not yet |

Do not use verify-harness wall-clock as pure-GPU deploy latency. Verify runs include correctness side
branches and are not deployment-path measurements.

## Conservative Estimate, Not A Measured Claim

If the historical route-level `52.911 ms` p50 win were added back to each of the 10 measured
requests while all other stages stayed fixed, the rough pure-GPU-like estimate would be:

| Estimate | Value |
|---|---:|
| estimated rollout elapsed | `15.687077699 s` |
| estimated model requests/s | about `0.637` |
| estimated actions/control steps/s | about `1.912` |
| estimated hybrid uplift | about `3.5%` |

This is only a structural estimate. It must not be described as measured full-deploy speedup.

## Required Same-Protocol Full-Deploy Comparison

To measure full-deploy hybrid-vs-pure-GPU throughput, run two single-path deploy benchmarks:

| Dimension | Hybrid run | Pure-GPU run |
|---|---|---|
| checkpoint | same | same |
| observation stream | same captured SO101 stream | same captured SO101 stream |
| action runtime | same `four_layer_slab_dispatcher_native_op_plus_prefix_compile` | same |
| route | `hybrid_npu` | pure-GPU |
| route warmup | same count, excluded | same count, excluded |
| measured requests/actions | same `30x10` | same `30x10` |
| side branches | none | none |
| output check | compare actions/motor actions | compare actions/motor actions |
| trace expectation | DD/XRT/NPU jobs present | no NPU jobs |

Only that benchmark can support a measured full-deploy throughput ratio.
