# vla.cpp Design Comparison

Date: 2026-07-09
Reference: `vla.cpp: A Unified Inference Runtime for Vision-Language-Action Models`,
arXiv `2606.08094v1`, https://arxiv.org/html/2606.08094v1

## Why This Comparison Matters

vla.cpp is a useful design reference because it treats VLA inference as its own runtime pattern,
not as ordinary text generation and not as a generic PyTorch forward.

The paper describes a portable C++ runtime built on llama.cpp/ggml. It packages each model as a
self-contained bundle, serves several VLA architectures through one request/response protocol, and
explicitly supports cached vision-language prefixes consumed by flow-matching or diffusion action
heads over solver steps.

Our runtime shares the same VLA-runtime direction, but it specializes for one target:

```text
Pi0.5/SO101 on the local AMD APU:
  gfx1150 GPU + aie2p NPU + UMA + ROCm/HIP/DD/XRT
```

## Shared Design Principles

| Principle | vla.cpp | This runtime |
|---|---|---|
| Move beyond Python/PyTorch research stack | C++/ggml/llama.cpp runtime | Python facade plus C++/HIP, PyTorch native op, DD/XRT |
| Treat VLA as a special inference pattern | prefix stage + cached prefix + action solver | SigLIP route + prefix LM + Gemma denoise + action queue |
| Keep model/runtime bundles reviewable | GGUF bundle carries model data and metadata | source-first repo, external asset manifest, generated evidence |
| Make prefix/action boundary explicit | cross-attention cache reused across solver steps | current docs now separate SigLIP, prefix LM, Gemma denoise |
| Use parity gates | reference fidelity and fail-loud reduced precision | hybrid-vs-pure/raw zero-drift, NPU trace, native slab checks |
| Use roofline to choose optimization levers | utilization vs memory capacity | dense GEMM roofline, boundary accounting, `gfx1150`/NPU split |
| Split server and control client | C++ server, Python client owns control concerns | target direction: runtime library/server plus Python SO101 client/control |

The key shared lesson is that a VLA runtime must expose the prefix cache lifecycle and action
solver loop. Hiding everything behind a normal `forward()` makes it too hard to optimize or audit.

## Main Differences

| Dimension | vla.cpp | This runtime |
|---|---|---|
| Goal | portable multi-architecture VLA runtime | AMD APU-specialized Pi0.5/SO101 runtime |
| Model coverage | seven architectures across multiple backbones and action heads | one policy, deeply analyzed |
| Hardware philosophy | cross-tier portability, CUDA/CPU/Jetson focus | `gfx1150` GPU + `aie2p` NPU + ROCm/RyzenAI/DD/XRT focus |
| Bundle format | self-contained GGUF | source-first repo plus external large weights |
| Backend | ggml/llama.cpp | ROCm PyTorch, HIP/C++, PyTorch native op, DD/XRT |
| NPU stance | backend-agnostic future target | current core claim: verified AMD NPU suffix route |
| Evaluation scope | simulation and robot stress tests | runtime architecture and measured inference behavior only |
| Low precision | reduced-precision fragility is a central finding | parity gates exist, but low-precision ablation is not yet productized |

These are complementary, not contradictory. vla.cpp is the portable blueprint. This package is the
AMD APU-specific specialization.

## Prefix/Action Boundary Lesson

vla.cpp describes a two-stage VLA forward:

```text
prefix stage:
  images + instruction + state -> multimodal prefix hidden states

action stage:
  action head cross-attends cached prefix over solver steps -> action chunk
```

This is cleaner than the historical naming in this repo. Our old `action_slab` name is misleading:
the current native slab covers the prefix language model's first four layers, not the Gemma action
expert denoise body.

Preferred future component split:

| Current rough term | Better runtime term |
|---|---|
| `route` | visual/SigLIP prefix route |
| `action_slab` | `prefix_lm_slab` |
| `action mean` | prefix remainder + Gemma denoise + heads + boundary |
| `action_runtime_candidate` | prefix-LM slab plus denoise action runtime profile |

Longer term, docs and code should converge on:

```text
vision prefix
language prefix
cached prefix
denoise action head
control chunk
```

## What To Borrow

1. Prefix cache contract.

   The runtime should expose prefix hidden states, cache lifetime, solver-step reuse, and action
   chunk output as stable contracts.

2. Bundle discipline.

   The source repo can remain lightweight, but deployment should move toward a manifest/bundle that
   carries weights, route config, normalization stats, hashes, and native build metadata.

3. Fail-loud parity.

   Gate every boundary that can silently shift actions:

   - SigLIP GPU range output;
   - DD/NPU suffix output;
   - projector output;
   - prefix-LM slab output;
   - denoise step output;
   - final action chunk.

4. Client/server boundary.

   Runtime inference should be separable from SO101/simulator control concerns:

   ```text
   Python client/control:
     cameras, simulator, robot adapter, safety, logging

   AMD runtime:
     vision prefix, prefix LM, denoise action head, action chunk, timing/trace/parity
   ```

5. Roofline-driven unit selection.

   Map compute to hardware based on shape and bottleneck:

   - SigLIP suffix: fixed shape, DD/NPU candidate.
   - prefix-LM slab: dense BF16 GEMM, GPU/HIP candidate.
   - Gemma denoise expert: repeated transformer path, future native/compiled candidate.
   - UMA handoff: explicit boundary profiling, not assumed free.

## What Not To Copy Blindly

- Do not drop AMD NPU specialization for portability. The core project goal is APU-specific
  leverage.
- Do not assume GGUF/ggml is the only correct packaging path for `gfx1150` and RyzenAI/DD/XRT.
- Do not import vla.cpp task-success claims into this repo. This runtime has not proven real SO101
  task success or safety.
- Do not map Jetson memory-capacity conclusions directly onto this APU. Our current issues are
  runtime boundaries, action path attribution, and hardware-unit utilization.

## Design Takeaway

The current runtime should not try to "become vla.cpp." It should absorb the runtime-boundary
discipline:

```text
prefix cache + action solver + bundle metadata + parity gates + roofline-guided hardware mapping
```

while keeping the AMD-specific route:

```text
SigLIP GPU range + DD/NPU suffix + prefix-LM HIP slab + PyTorch native op + UMA accounting
```
