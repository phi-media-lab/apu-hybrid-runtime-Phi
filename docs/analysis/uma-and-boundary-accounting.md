# UMA And Boundary Accounting

The local AMD APU has unified memory at the platform level, but this runtime should not describe UMA
as "no-copy" execution. UMA removes the discrete-GPU PCIe topology, but it does not remove layout
conversions, runtime synchronization, library boundaries, cache effects, ORT/DD tensor handoffs, or
device-visible staging costs.

## Practical Meaning

For this runtime, UMA means:

- CPU, GPU, and NPU live on a tighter memory topology than a classic CPU plus discrete GPU system.
- Some handoffs can avoid the worst-case discrete-device transfer model.
- Runtime APIs can still allocate, stage, copy, synchronize, or convert tensors at software
  boundaries.
- Logical copies remain important because they correlate with latency and runtime complexity even
  when they are not direct physical DRAM traffic counters.

The correct wording is:

```text
The runtime records software-visible boundary movement and conversion costs on a UMA APU.
It does not claim that the recorded byte totals are physical DRAM traffic.
```

## Current Boundary Ledger

The canonical packaged `30x10` deploy report records:

| Metric | Value |
|---|---:|
| measured model requests | `10` |
| measured action/control steps | `30` |
| logical copy-accounting entries | `1130` |
| logical copy-accounting total | `11136.300049 MiB` |
| logical MiB per measured model request | `1113.630005 MiB` |

The G402 success-criteria audit also records dispatcher conversion accounting for accepted deploy
children:

| Dispatcher field | Value |
|---|---:|
| measured dispatcher conversion copy bytes | `4374528` |
| prewarm dispatcher conversion copy bytes | `1458176` |

These values are evidence that boundary accounting exists and is large enough to matter. They are
not a direct whole-system bandwidth or DRAM-energy measurement.

## Where Boundaries Occur

| Boundary | Why it exists | Current status |
|---|---|---|
| MuJoCo/image observation to model tensors | simulation frames and processor format differ from model tensors | CPU/Python path |
| SigLIP GPU range to DD/NPU suffix | DD route consumes fixed-shape staged inputs | recorded in SigLIP route summaries |
| DD/NPU suffix output to GPU/PyTorch action path | action path remains GPU/PyTorch dominated | recorded as route output boundary |
| PyTorch tensors to prefix-LM native op | native slab needs dtype/shape/contiguity contract | dispatcher validates tensors and records wrapper timing |
| Action outputs to SO101 adapter | policy action format differs from motor/control interface | CPU adapter path |

## Why UMA Still Matters

UMA matters because it changes the optimization tradeoff:

- avoiding a boundary can reduce synchronization and conversion overhead;
- fusing two stages can help even when both stages share physical memory;
- keeping weights/workspaces resident can matter more than trying to rely on implicit shared
  memory behavior;
- pinned, device, and managed allocations can have different performance and synchronization
  behavior on ROCm/HIP;
- DD/XRT and PyTorch may still have different allocator and ownership rules.

UMA therefore strengthens the case for explicit runtime design. It does not weaken it.

## Current Design Implications

The current runtime follows these rules:

1. Keep hot GPU data in explicit GPU/HIP/PyTorch tensors where the GPU path owns it.
2. Keep native HIP slab weights and workspace resident when possible.
3. Treat DD/NPU execution as a real runtime boundary and record its input/output behavior.
4. Separate route warmup from measured rollout timing.
5. Report logical copy accounting alongside wall-clock throughput.
6. Avoid "zero-copy" claims unless the exact allocation, ownership, synchronization, and profiler
   evidence support them.

## What Would Count As Stronger UMA Evidence

Stronger evidence would require:

- marker-scoped traces around the measured deploy window;
- ROCm API/copy/kernel traces for the GPU/HIP side;
- XRT/DD traces for the NPU side;
- allocation-mode sweeps for device, pinned, and managed staging paths;
- per-boundary latency deltas when a boundary is removed, fused, or made resident;
- a clear distinction between logical bytes, API-reported copies, fabric traffic, and wall power.

Until that exists, the public claim should stay conservative:

```text
UMA is part of the design space and reduces the penalty of CPU/GPU/NPU cooperation, but this package
does not prove that UMA makes boundary movement free.
```
