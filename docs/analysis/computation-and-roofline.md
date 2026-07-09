# Computation And Roofline Analysis

Date: 2026-07-09
Scope: canonical compute, hardware mapping, and bottleneck interpretation for the standalone
AMD APU-specialized Pi0.5/SO101 runtime.

## One-Page Result

Current packaged deploy steady `30x10` result:

| Metric | Current result |
|---|---:|
| model requests/s | `0.659719047` |
| actions/control steps/s | `1.979157140` |
| route mean | `0.572775514 s` |
| action mean | `0.858914170 s` |
| chunk total mean | `1.509120371 s` |
| SigLIP two-camera route static work | `404.855 GFLOP` |
| native prefix-LM four-layer slab static work | `643.744 GFLOP` |
| observed SigLIP FP32 shape peak | `1.011 TFLOP/s` |
| observed action BF16 shape peak | `11.463 TFLOP/s` |
| SigLIP hybrid route equivalent | `0.707 TFLOP/s`, about `69.9%` of observed FP32 peak |
| prefix-LM slab runner | `5.644 TFLOP/s`, about `49.2%` of observed BF16 peak |
| prefix-LM slab MLP bucket | `6.037 TFLOP/s`, about `52.7%` of observed BF16 peak |
| deploy rocprof GEMM share | `86.30%` of kernel time |
| native prefix-LM slab GEMM share | `90.43%` of runner kernel time |
| native prefix-LM slab MLP+GELU share | `83.81%` of runner kernel time |

The workload is dense VLM-to-action inference. It is not a small control loop and not a memory-only
microbenchmark.

## Workload Shape

Each measured model request performs:

```text
top + wrist camera observations
  -> SigLIP/G47 visual route
  -> projector / prefix assembly
  -> prefix language model
  -> Gemma denoise expert and action heads
  -> action chunk
  -> SO101 action queue
```

The deploy loop consumes `3` actions per model request. The measured `actions/control steps/s` is
therefore an action-loop throughput metric, not a full policy-quality or real-robot success metric.

## Hardware Mapping

| Hardware | Current responsibility |
|---|---|
| CPU | Python orchestration, processor, MuJoCo/control loop, DD/ORT invocation, synchronization, reporting |
| GPU / ROCm / HIP | PyTorch tensors, SigLIP GPU range, projector/action tensors, prefix-LM native slab, hipBLAS/GEMM |
| NPU / DD / XRT | fixed-shape SigLIP suffix layers `16..26` |
| UMA / shared memory | shared physical memory substrate; does not remove dtype/layout/sync/runtime-boundary costs |

The runtime is APU-specialized because it explicitly maps different subgraphs to GPU, NPU, and CPU
runtime boundaries. It is not merely "PyTorch running on an AMD GPU."

## SigLIP Route Compute

The optimized visual route covers layers `2..26` for two cameras:

| Item | Value |
|---|---:|
| per SigLIP block | `8.097 GFLOP` |
| optimized layers per camera | `25` |
| GPU range | layers `2..15`, `14` layers/camera |
| DD/NPU suffix | layers `16..26`, `11` layers/camera |
| two-camera optimized route | `404.855 GFLOP` |
| two-camera DD/NPU suffix equivalent | `178.136 GFLOP` |

With packaged steady route mean `0.572775514 s`:

```text
404.855 GFLOP / 0.572775514 s = 706.830 GFLOP/s = 0.707 TFLOP/s
```

This is a hybrid route equivalent rate. It is not a pure-GPU counter and not a pure-NPU counter.

## Prefix-LM Native Slab Compute

The native slab covers the first four layers of the prefix language model over the fixed
`[1,712,2048]` prefix:

| Item | Value |
|---|---:|
| layers | `4` |
| hidden width | `2048` |
| sequence length | `712` |
| static compute | `643.744 GFLOP` |
| measured dispatcher/slab mean | about `119.548 ms` |

Rocprof shows this segment is GEMM-heavy:

| Native slab bucket | Share |
|---|---:|
| all GEMM | `90.43%` of runner kernel time |
| MLP gate/up/down + GELU | `83.81%` of runner kernel time |

This validates the C++/HIP direction: the slab is not slow Python glue. It is a dense BF16
GEMM-heavy subgraph with remaining layout/library/kernel headroom.

## Full Deploy Composition

Deploy full-window rocprof shows:

| Domain / bucket | Share |
|---|---:|
| kernel dispatch | `86.19%` of full-window domain duration |
| memory copy | `13.81%` of full-window domain duration |
| GEMM | `86.30%` of kernel time |

This supports two conclusions:

1. The main compute is dense GEMM-heavy.
2. Runtime boundary movement is still visible and should not be hand-waved away by UMA.

The deploy full-window profile includes initialization, compile, warmup, and one measured request.
It is useful for composition, but it should not be treated as an isolated measured-request-only
trace.

## Why The Bottleneck Is Not Just The Visual Route

Packaged steady `30x10` timing:

| Stage | Mean |
|---|---:|
| route | `0.572775514 s` |
| action | `0.858914170 s` |
| chunk total | `1.509120371 s` |

The visual route is heavy and includes the NPU suffix, but full action-side time is larger.

The action-side label includes:

- prefix LM cache build and remaining prefix layers;
- native prefix-LM slab;
- Gemma denoise expert;
- action heads;
- tensor preparation and synchronization;
- PyTorch/`torch.compile` and custom-op boundaries.

So the precise statement is: the full action path dominates current wall-clock, not that the
already-native four-layer slab alone dominates.

## UMA Interpretation

Current logical copy accounting in packaged steady `30x10`:

| Item | Value |
|---|---:|
| total logical boundary bytes | `11136.300049 MiB` |
| per measured model request | `1113.630005 MiB` |

This is a software-visible boundary ledger, not a physical DRAM traffic counter.

Correct interpretation:

- UMA makes lower-copy designs possible.
- UMA does not make all host/GPU/NPU boundaries free.
- dtype conversion, contiguity repair, framework sync, ORT/DD boundaries, and PyTorch custom-op
  boundaries still matter.
- Physical traffic claims require marker-scoped profiling or hardware counters.

## Pure-GPU Comparison Boundary

Current evidence supports:

- hybrid-vs-pure-GPU action zero-drift in verify gates;
- route-level NPU latency win of about `52.911 ms` p50;
- deploy path is single-path `hybrid_npu`.

Current evidence does not support:

- same-protocol full-deploy hybrid-vs-pure-GPU throughput ratio;
- pure-GPU side-branch timing as deploy latency;
- energy advantage claims.

The same-protocol full-deploy comparison should be a future benchmark with identical checkpoint,
captured observation stream, action runtime, warmup, measured request count, and no side branches.

## Optimization Implications

Near-term priorities:

1. Keep the verified SigLIP suffix NPU route stable.
2. Continue prefix-LM slab MLP GEMM layout/library/kernel tuning.
3. Attribute remaining prefix LM vs Gemma denoise expert vs heads vs framework boundary.
4. Add marker-scoped measured-request-only profiling.
5. Reduce dtype/layout conversion and synchronization at SigLIP suffix handoff and action dispatcher.
6. Keep claim boundaries explicit: no full-model NPU, no energy advantage, no real-robot task success.
