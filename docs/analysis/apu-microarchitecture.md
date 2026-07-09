# APU Microarchitecture Mapping

Date: 2026-07-09
Scope: how the Pi0.5/SO101 runtime maps onto the local AMD APU hardware and software stack.

## Why This Runtime Is APU-Specialized

The runtime is not just "PyTorch on an AMD GPU." It explicitly maps different parts of the
Pi0.5/SO101 inference path onto the local APU:

```text
CPU control plane
  -> Python orchestration, processor, MuJoCo/control loop, DD/XRT invocation

GPU gfx1150
  -> ROCm PyTorch tensors, HIP kernels, hipBLAS GEMM, prefix-LM slab

NPU aie2p
  -> DD/XRT/RyzenAI-backed fixed-shape SigLIP suffix

Shared DDR5 / UMA substrate
  -> opportunity for low-copy design, but not free cross-runtime memory
```

The current claim is scoped to runtime architecture and measured inference behavior.

## Local Hardware Identity

| Layer | Local enumeration | Runtime meaning |
|---|---|---|
| CPU / SoC | `AMD Ryzen AI 9 HX PRO 370 w/ Radeon 890M`, `12C/24T`, single NUMA | host orchestration, preprocessing, simulator/control loop, DD/XRT invocation, sync |
| GPU | ROCm agent `gfx1150`, Radeon 890M-class iGPU, `16 CU`, wave32 | ROCm PyTorch tensors, SigLIP GPU range, HIP/hipBLAS, prefix-LM slab |
| NPU | HSA agent `aie2p`, `NPU Strix`, `/dev/accel/accel0` | fixed-shape DD/XRT/RyzenAI SigLIP suffix |
| Memory | `2 x 32GB` DDR5-5600, Linux-visible about `58GiB`, single NUMA | shared-memory platform; does not remove layout/dtype/sync boundaries |

Official HX 370-class / Strix Point facts are useful platform context, but they are not current
runtime throughput claims. Official NPU TOPS is not the measured NPU throughput of this workload.

## CPU Role

The CPU is not the dense-math accelerator, but it controls the runtime boundary:

- Python CLI and deploy facade.
- Processor and observation assembly.
- MuJoCo/SO101 control loop.
- ORT/DD/XRT invocation.
- Artifact validation and reporting.
- Synchronization and copy-accounting ledgers.

Single NUMA simplifies placement relative to multi-socket systems, but it does not remove
GPU/NPU runtime synchronization.

## GPU Role

The `gfx1150` GPU is the dense tensor and GEMM workhorse:

| Runtime work | GPU role |
|---|---|
| SigLIP layers `2..15` | GPU/HIP range |
| projector | PyTorch/GPU |
| prefix LM native slab | HIP/hipBLAS BF16 GEMM |
| remaining prefix/action tensors | PyTorch/`torch.compile` GPU path |
| native dispatcher | PyTorch custom op into HIP backend |

Measured evidence:

- observed action BF16 shape peak: `11.463 TFLOP/s`;
- prefix-LM slab runner: `5.644 TFLOP/s`;
- prefix-LM slab MLP bucket: `6.037 TFLOP/s`;
- native slab GEMM share: `90.43%` of runner kernel time;
- deploy GEMM share: `86.30%` of kernel time.

This makes the next GPU optimization work concrete: layout, library choice, kernel choice,
occupancy, stream reuse, and resident workspace matter more than generic "use GPU" statements.

## NPU Role

The NPU is not a general PyTorch backend in this package. It enters through RyzenAI / XRT /
DynamicDispatch / ORT custom-op style routes.

Current NPU scope:

```text
SigLIP suffix layers 16..26
  -> fixed-shape DD/NPU route
```

Evidence boundary:

- accepted deploy route is `hybrid_npu`;
- NPU route has DD invocation evidence;
- root/XRT trace evidence records real NPU jobs;
- route-level latency win is about `52.911 ms` p50;
- verify gates preserve action zero-drift.

Not claimed:

- full model on NPU;
- Gemma denoise expert on NPU;
- NPU reaching official TOPS;
- NPU internal counter roofline.

## UMA And Memory Visibility

The local platform has shared physical memory, but runtime address spaces and buffer ownership are
not automatically identical.

Current logical boundary evidence:

| Item | Value |
|---|---:|
| packaged steady logical boundary total | `11136.300049 MiB` |
| per measured model request | `1113.630005 MiB` |

This is a software-visible boundary ledger, not a physical DRAM traffic counter.

Correct interpretation:

- UMA is an opportunity for lower-copy design.
- UMA does not make host pointers, GPU device pointers, managed memory, NPU DD buffers, and PyTorch
  tensors one cost-free address space.
- dtype conversion, layout repair, synchronization, and runtime staging still matter.
- `pinned` or `managed` staging should be validated as A/B experiments, not assumed.

## Software Stack Split

| Hardware surface | Software surface | Important files | Risk |
|---|---|---|---|
| CPU | Python / host C++ / ORT / XRT calls | `src/pi05_amd_runtime/runtime.py`, `src/pi05_amd_runtime/warm_multichunk_action_loop.py` | orchestration overhead, sync, timing attribution |
| GPU | ROCm/HIP/PyTorch native op | `native/siglip/amd_gpu_siglip_kernels_lib.cpp`, `native/action_slab/g346_full_slab_backend.cpp`, `native/torch_ops/action_slab_dispatcher.cpp` | layout/kernel ceiling, `gfx1150` specificity |
| NPU | RyzenAI / XRT / DD / ORT custom op | `src/pi05_amd_runtime/npu_block_runner.py`, `src/pi05_amd_runtime/siglip_block.py` | fixed-shape rigidity, boundary copies, traceability |

This is why the package cannot be reduced to a pure-Python library without losing the actual
performance and hardware contract.

## Workload Mapping

| Workload segment | Compute pattern | Hardware | Current status |
|---|---|---|---|
| SigLIP GPU range | dense FP32/HIP, layers `2..15` | GPU | stable route component |
| SigLIP suffix | fixed-shape DD/NPU, layers `16..26` | NPU | NPU leverage proof complete |
| projector | dense linear, `[1152 -> 2048]` | GPU/PyTorch | not custom native |
| prefix LM first four layers | BF16 dense GEMM over `[1,712,2048]` | GPU native HIP | native slab present |
| remaining action path | prefix remainder + Gemma denoise expert | GPU + framework | current wall-clock bottleneck |
| control queue | action chunk consumption | CPU/control loop | decouples request cadence from control-step cadence |

## Optimization Implications

GPU:

- continue prefix-LM slab MLP GEMM tuning;
- compare rocBLAS, hipBLASLt, Composable Kernel, and custom `gfx1150` kernels;
- attribute remaining prefix vs Gemma denoise vs framework boundary.

NPU:

- keep the verified SigLIP suffix route stable;
- explore DD/XRT direct BO, resident runners, or external buffers only behind trace and parity gates;
- do not expand NPU coverage without fixed-shape and zero-drift validation.

UMA/boundary:

- distinguish logical copy accounting from physical traffic;
- add marker-scoped profiling for GPU->NPU and NPU->GPU handoff;
- reduce dtype/layout conversion before claiming memory wins.

## Claim Boundaries

Can claim:

- local GPU agent is `gfx1150`;
- local NPU agent is `aie2p`;
- accepted deploy route uses GPU+DD/NPU SigLIP split;
- native HIP coverage exists for prefix-LM layers `[0:4]`;
- UMA/shared memory is a first-class runtime design constraint.

Cannot claim:

- full model or action expert runs on NPU;
- `64GB` UMA means zero-copy everywhere;
- the APU is fully utilized;
- energy advantage;
- real SO101 task success or safety.
