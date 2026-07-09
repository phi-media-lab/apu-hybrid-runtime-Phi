# Pi0.5/SO101 Neural Architecture

Date: 2026-07-09
Scope: canonical model-structure note for the standalone AMD APU-specialized Pi0.5/SO101 runtime.

## Summary

The runtime does not execute a single monolithic transformer. The Pi0.5/SO101 policy is a structured
vision-language-action pipeline:

```text
SO101 observation
  -> top camera image [1,3,480,640]
  -> wrist camera image [1,3,480,640]
  -> language tokens [1,200]
  -> proprio/state [1,6]
  -> per-camera SigLIP vision tower
  -> projector into 2048-d hidden space
  -> 712-token multimodal prefix
  -> prefix language model
  -> Gemma action expert denoise path
  -> action heads
  -> internal [1,50,32]
  -> external [1,50,6]
  -> deploy loop consumes 3 actions/request
```

This distinction matters because the current native slab is **not** the full action expert. It covers
the prefix language model's first four layers.

## Runtime Contract

Current deploy benchmark contract:

| Item | Value |
|---|---|
| Task | Pi0.5/SO101 policy inference |
| Inputs | top/wrist images, language tokens, state |
| Output | action chunk |
| Deploy queue consumption | `3` actions/request |
| Accepted route | `hybrid_npu` |
| Native action-path segment | prefix-LM layers `[0:4]` |
| Full Gemma denoise expert | still PyTorch/compiled runtime |

The measured control-step Hz is therefore the runtime/action-loop consumption rate, not a real-robot
task-success rate and not the nominal simulator/control target rate.

## Component Breakdown

| Stage | Shape / structure | Current runtime route |
|---|---|---|
| Images | top/wrist `[1,3,480,640]` | CPU processor then GPU tensors |
| Language | tokens `[1,200]` | CPU processor / PyTorch |
| State | proprio `[1,6]` | CPU processor / PyTorch |
| SigLIP per-camera tower | 27 layers, tokens `[1,256,1152]`, heads `16`, head dim `72`, MLP `1152 -> 4304 -> 1152` | layers `2..15` GPU/HIP, layers `16..26` DD/NPU |
| Projector | per camera `[1,256,1152] -> [1,256,2048]` | PyTorch/GPU |
| Prefix assembly | top `256` + wrist `256` + language `200` = `[1,712,2048]` | PyTorch/GPU |
| Prefix language model | 18 layers, hidden `2048`, attention mask `[1,1,712,712]` | layers `[0:4]` native HIP slab, rest PyTorch/`torch.compile` |
| Gemma action expert | 18 layers, hidden `1024`, MLP `1024 -> 4096 -> 1024` | PyTorch/compiled action path |
| Denoise/action heads | 10 denoise steps over `[1,50,32]`, output `[1,50,6]` | PyTorch/GPU plus CPU postprocess |

## SigLIP Vision Route

The current G47/hybrid route does not replace the whole SigLIP tower:

```text
embedding + layers 0..1
  -> layers 2..15  GPU/HIP range
  -> layers 16..26 DD/NPU suffix
  -> post layernorm / SigLIP output [1,256,1152]
```

Static work estimates:

| SigLIP item | Work |
|---|---:|
| per SigLIP block | `8.097 GFLOP` |
| GPU range, two cameras | `226.719 GFLOP` |
| DD/NPU suffix equivalent, two cameras | `178.136 GFLOP` |
| optimized SigLIP route, two cameras | `404.855 GFLOP` |

The NPU claim is scoped to the suffix layers `16..26`. The runtime does not claim full-model NPU
execution.

## 712-Token Prefix

After two camera streams and language tokens are assembled, the action path is built around a fixed
prefix:

```text
top camera tokens:    256
wrist camera tokens:  256
language tokens:      200
total prefix tokens:  712
hidden width:         2048
```

This `712 x 2048` prefix is the key fixed-size payload for the prefix-LM slab, attention mask,
position IDs, and downstream action path.

## Prefix Language Model vs Gemma Action Expert

The prefix language model and Gemma action expert are separate transformer stacks:

| Module | Layers | Hidden | Current native coverage |
|---|---:|---:|---|
| Prefix language model | `18`, layers `0..17` | `2048` | layers `0..3` through `torch.ops.so101_pi05_g384.four_layer_slab` |
| Gemma action expert / denoise expert | `18`, layers `0..17` | `1024` | not custom native yet |

The native four-layer slab covers:

```text
policy.model.paligemma_with_expert.paligemma.model.language_model.layers[0:4]
```

It does **not** cover:

```text
policy.model.paligemma_with_expert.gemma_expert.model.layers[0:4]
```

This is the most important naming correction for public docs and APIs. Historical file names still
use `action_slab`, but the public-facing concept should be `prefix_lm_slab`.

## Current Native Slab

| Item | Value |
|---|---:|
| Covered layers | prefix LM layers `0..3` |
| Prefix shape | `[1,712,2048]` |
| Static compute | `643.744 GFLOP` |
| Current dispatcher mean | about `119.548 ms` in packaged steady `30x10` |

The slab is a meaningful native HIP optimization, but it is only one part of the full action path.

## Why "Action Path Dominates" Needs Precision

Current full-runtime timing shows action-side work is larger than the visual route:

| Metric | Value |
|---|---:|
| packaged steady route mean | `0.572775514 s` |
| packaged steady action mean | `0.858914170 s` |
| dispatcher slab measured mean | `119.548086 ms` |

The right interpretation is:

- The SigLIP route is already split across GPU and NPU.
- The prefix-LM slab is native HIP, but only covers the first four prefix language-model layers.
- The remaining action path includes prefix LM remainder, Gemma denoise expert, action heads,
  tensor preparation, synchronization, and framework boundaries.
- The Gemma denoise expert remains a key future optimization target.

## Claim Boundaries

Allowed:

- Current GPU/NPU hybrid route applies to SigLIP layers `2..26`.
- NPU leverage is scoped to SigLIP suffix layers `16..26`.
- Native HIP slab coverage applies to prefix language-model layers `0..3`.
- Gemma action expert denoise remains PyTorch/compiled and is not fully native.

Not allowed:

- "The full model runs on the NPU."
- "The full action expert is native."
- "The four-layer slab is the Gemma expert."
- "The `643.744 GFLOP` slab is the complete action expert compute."
- "The current wall-clock control Hz means all 50 generated actions are played in real time."
