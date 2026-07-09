# Profiling And Roofline Methodology

Date: 2026-07-09
Scope: how benchmark, roofline, rocprof, and copy-accounting numbers should be interpreted.

## Method Layers

Use three separate layers:

| Layer | Purpose | Example |
|---|---|---|
| Static estimates | approximate FLOP/byte scale from shapes | SigLIP route `404.855 GFLOP`, prefix-LM slab `643.744 GFLOP` |
| Observed software roofline | current local stack ceilings from microbench/profile | SigLIP FP32 shape peak `1.011 TFLOP/s`, action BF16 peak `11.463 TFLOP/s` |
| Runtime measurements | end-to-end deploy behavior | packaged `30x10` throughput `0.659719047` req/s |

Do not mix these with vendor theoretical peaks.

## Static Work Estimates

Current canonical static work:

| Segment | Work |
|---|---:|
| SigLIP optimized route, two cameras | `404.855 GFLOP` |
| SigLIP DD/NPU suffix equivalent, two cameras | `178.136 GFLOP` |
| prefix-LM four-layer native slab | `643.744 GFLOP` |
| prefix-LM slab MLP bucket | `573.378 GFLOP` |

Static work estimates explain scale. They do not prove realized utilization.

## Observed Roofline

Current observed local ceilings:

| Ceiling / point | Value |
|---|---:|
| memory peak, best measured copy/conversion point | `253.469 GB/s` |
| SigLIP FP32 shape peak | `1.011 TFLOP/s` |
| action BF16 shape peak | `11.463 TFLOP/s` |
| SigLIP hybrid route equivalent | `0.707 TFLOP/s` |
| prefix-LM slab runner | `5.644 TFLOP/s` |
| prefix-LM slab MLP bucket | `6.037 TFLOP/s` |

These are observed on the current local software stack. They are not AMD theoretical peak numbers.

## Runtime Benchmark Method

The canonical packaged deploy benchmark is `30x10` with one excluded route warmup:

| Item | Value |
|---|---|
| route warmup | `1`, excluded |
| measured model requests | `10` |
| measured actions/control steps | `30` |
| accepted route | `hybrid_npu` |
| side branches | none |

This benchmark is the source for user-facing deploy throughput.

## Rocprof Interpretation

Deploy full-window rocprof is useful for composition:

| Bucket | Share |
|---|---:|
| kernel dispatch | `86.19%` of domain duration |
| memory copy | `13.81%` of domain duration |
| GEMM | `86.30%` of kernel time |

But the full-window profile can include initialization, compile, warmup, and one measured request.
Do not treat it as an isolated measured-request-only trace.

Required next profiling improvement:

```text
marker-scoped measured request only
  -> exclude initialization
  -> exclude compile
  -> exclude route warmup
  -> exclude action prewarm
  -> separate route / projector / prefix slab / denoise / postprocess
```

## Native Prefix-LM Slab Profiling

Native slab rocprof results:

| Bucket | Share |
|---|---:|
| all GEMM | `90.43%` |
| MLP gate/up/down + GELU | `83.81%` |
| attention path | `14.38%` |

Interpretation:

- the native slab is GEMM-heavy and worth optimizing in HIP/BLAS/kernel space;
- MLP GEMM is the main target inside the slab;
- the slab is not the complete action expert;
- the remaining action path still needs attribution.

## Copy Accounting Method

Current copy accounting is a logical ledger:

| Item | Value |
|---|---:|
| total logical boundary bytes | `11136.300049 MiB` |
| per measured model request | `1113.630005 MiB` |

It is useful for reasoning about framework/runtime boundaries. It is not:

- a physical DRAM traffic counter;
- whole-system memory bandwidth;
- proof that UMA handoff is free or expensive by itself.

For physical memory claims, add marker-scoped profiling, counters, or targeted bandwidth tests.

## Pure-GPU Comparison Method

Current valid comparisons:

- correctness: hybrid vs pure-GPU/raw action zero-drift;
- route-level performance: NPU route p50 win about `52.911 ms`;
- deploy throughput: single-path `hybrid_npu` only.

Invalid comparison:

- verify harness wall-clock vs deploy wall-clock as pure-GPU speedup.

Required future benchmark:

```text
hybrid deploy 30x10, no side branches
pure-GPU deploy 30x10, no side branches
same checkpoint
same observation stream
same action runtime
same warmup policy
same output parity check
NPU trace present in hybrid, absent in pure-GPU
```

## Reporting Rules

When adding a benchmark number, report:

1. command shape;
2. route;
3. action runtime candidate;
4. warmup policy;
5. measured request/action count;
6. whether side branches were executed;
7. wall-clock throughput;
8. substage timing;
9. copy-accounting scope;
10. claim boundary.

If any of these are missing, mark the result as exploratory.

## Current Evidence Files

Primary package evidence:

- `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.md`
- `../../reports/pi05_g402_so101_amd_apu_specialized_inference_runtime_success_criteria_audit_20260709.md`
- `../../reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.md`
