# Naming And Claim Boundaries

Date: 2026-07-09
Scope: public wording rules for this repo.

## Naming Rules

Use these names:

| Preferred term | Meaning |
|---|---|
| `hybrid_npu` | accepted deploy route |
| SigLIP/G47 route | project name for the visual route; not AMD hardware |
| GPU range | SigLIP layers `2..15` on GPU/HIP |
| DD/NPU suffix | SigLIP layers `16..26` through DD/XRT/RyzenAI/NPU |
| prefix-LM slab | native HIP slab over prefix language-model layers `[0:4]` |
| Gemma denoise expert | separate 18-layer action expert, hidden `1024` |
| logical copy accounting | software-visible boundary ledger, not physical memory traffic |
| packaged steady `30x10` | current canonical deploy throughput benchmark |

Avoid these terms unless explicitly explained:

| Avoid / legacy term | Why |
|---|---|
| `action_slab` as public concept | historical path name; current semantic target is prefix-LM slab |
| "action expert slab" | implies Gemma denoise expert is covered, which is false |
| "G47 hardware" | `G47` is a project route label, not an AMD device |
| "64GB zero-copy" | UMA does not make all runtime boundaries free |
| "pure-GPU speedup" without qualifier | same-protocol full-deploy pure-GPU throughput is not yet measured |

## Required Precision For Action Path

Correct:

```text
The native slab covers prefix language-model layers [0:4].
The Gemma denoise expert remains PyTorch/compiled and is a future native optimization target.
```

Incorrect:

```text
The action expert is native.
The four-layer slab is the Gemma expert.
The 643.744 GFLOP slab is the full action expert compute.
```

## Allowed Claims

The repo may claim:

- this is a source-first standalone AMD APU-specialized Pi0.5/SO101 inference runtime snapshot;
- accepted deploy route is single-path `hybrid_npu`;
- the package includes C++/HIP native backends and a PyTorch native op;
- NPU leverage is scoped to SigLIP suffix layers `16..26`;
- native HIP coverage exists for prefix-LM layers `[0:4]`;
- current packaged steady throughput is about `0.660` model requests/s and `1.979` action/control
  steps/s;
- pure-GPU remains a verify/control baseline;
- hybrid-vs-pure/raw action correctness is checked through zero-drift gates;
- logical copy accounting is available for boundary discussion.

## Disallowed Claims

The repo must not claim:

- full model runs on NPU;
- full action expert is native;
- UMA makes copies free;
- current runtime fully utilizes the AMD APU;
- same-protocol full-deploy hybrid-vs-pure-GPU speedup has been measured;
- energy advantage;
- whole-system power advantage;
- real SO101 task success;
- real-robot safety.

## Throughput Wording

Correct:

```text
Current packaged steady deploy-loop throughput is 0.659719047 model requests/s and
1.979157140 actions/control steps/s under the 30x10 route-warmup benchmark.
```

Incorrect:

```text
The robot runs Pi0.5 at 29.4 Hz.
The runtime controls the real SO101 at 1.98 Hz.
Hybrid full-deploy is measured faster than pure-GPU.
```

The measured `1.979` actions/control steps/s is a deploy-loop/action-queue metric, not a real-robot
safety or task-success rate.

## UMA Wording

Correct:

```text
UMA makes lower-copy designs possible, but current copy accounting is a logical boundary ledger,
not a physical DRAM traffic counter.
```

Incorrect:

```text
Because the machine has 64GB unified memory, GPU/NPU handoff is free.
```

## NPU Wording

Correct:

```text
The NPU is used for the fixed-shape SigLIP suffix route, with DD invocation and root/XRT trace
evidence.
```

Incorrect:

```text
The full model runs on the NPU.
The NPU reaches official TOPS on this workload.
```

## Evidence Requirements

Before adding a new claim, identify the report that proves it:

| Claim type | Required evidence |
|---|---|
| deploy throughput | packaged steady summary under `reports/` |
| action correctness | verify zero-drift report/audit |
| NPU execution | DD invocation plus root/XRT trace evidence |
| native slab performance | dispatcher/slab timing and rocprof summary |
| copy/UMA discussion | logical copy accounting summary |
| same-protocol pure-GPU speedup | not yet available; requires new benchmark |

If evidence is missing, document it as future work rather than a result.
