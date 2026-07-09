# Standalone Runtime Design Justification

Date: 2026-07-09
Scope: why this standalone package is structured the way it is, and what remains incomplete.

## Bottom Line

The standalone runtime is a source-first snapshot of the validated AMD APU-specialized
Pi0.5/SO101 inference path. It is not a random script dump and not a pure-Python rewrite.

It deliberately preserves:

- the accepted `hybrid_npu` deploy route;
- C++/HIP native source;
- PyTorch native-op dispatcher;
- route warmup and wall-clock timing;
- logical copy accounting;
- package audit and completion evidence;
- pure-GPU verify/control baseline outside measured deploy latency.

It is still an early runtime package, not a fully productized runtime. The API, asset restoration,
profiling, naming, and complete action-path native coverage still need hardening.

## Runtime Structure

| Layer | Path | Role |
|---|---|---|
| Python package | `src/pi05_amd_runtime/` | CLI, facade, config, artifact checks, report summaries |
| Deploy facade | `src/pi05_amd_runtime/runtime.py` | wraps the validated warm deploy loop |
| Build helper | `src/pi05_amd_runtime/build.py` | builds SigLIP GPU kernels, prefix-LM slab backend, dispatcher native op |
| Vision adapter | `src/pi05_amd_runtime/vision.py` | wraps the G47/SigLIP hybrid GPU+NPU route |
| SigLIP native source | `native/siglip/amd_gpu_siglip_kernels_lib.cpp` | GPU/HIP visual route support |
| Prefix-LM slab backend | `native/action_slab/g346_full_slab_backend.cpp` | HIP/hipBLAS backend for prefix LM layers `[0:4]` |
| PyTorch native op | `native/torch_ops/action_slab_dispatcher.cpp` | registers `torch.ops.so101_pi05_g384.four_layer_slab` |
| Compatibility shims | `scripts/` | historical entrypoints retained for reproducibility |
| Evidence | `reports/` | generated benchmark/audit reports and small required artifacts |

Python remains the user-facing and orchestration layer. Performance-sensitive boundaries live in
C++/HIP, PyTorch native ops, and DD/XRT/RyzenAI routes.

## Why Standalone Exists

The runtime is built around one project claim:

```text
Pi0.5/SO101 inference can be split to leverage the local AMD APU's GPU/NPU/UMA,
instead of being treated as generic pure-GPU inference.
```

That requires a package that can:

1. reproduce the accepted deploy profile;
2. preserve correctness and pure-GPU regression gates;
3. expose the native/runtime boundaries that matter for further optimization;
4. avoid mixing verify-only side branches into deploy throughput;
5. keep claim boundaries reviewable.

## Design Choices And Rationale

| Design choice | Rationale | Current boundary |
|---|---|---|
| Thin Python deploy facade | Avoids rewriting the already validated warm loop during package extraction | Still too argv/script-like; should become typed library API |
| C++/HIP native sources | AMD APU optimization naturally crosses ROCm/HIP/hipBLAS/custom-op boundaries | Build profiles still carry local defaults |
| `hybrid_npu` deploy route | Proves NPU leverage for SigLIP suffix layers `16..26` | Does not imply full-model NPU |
| Pure-GPU verify/control baseline | Enables apple-to-apple correctness regression | Not part of measured deploy latency |
| Prefix-LM native slab | Covers dense fixed-shape prefix LM layers `[0:4]` | Not the Gemma action expert denoise body |
| Route warmup exclusion | Measures steady deploy rollout without first-route setup noise | Full profiler still needs marker-scoped measured-request traces |
| Logical copy accounting | Makes UMA/runtime-boundary discussion honest | Not a physical DRAM traffic counter |
| Source-first packaging | Keeps repo pushable without large weights/build outputs | Clone is not fully deploy-runnable until assets/builds are restored |

## Correct Public Naming

Historical names still include `action_slab`. Public docs should use clearer terms:

| Legacy / current path name | Public-facing meaning |
|---|---|
| `native/action_slab/` | historical path for the prefix-LM slab backend |
| `action_slab_dispatcher.cpp` | dispatcher for the prefix-LM four-layer slab |
| `four_layer_slab` | native op over prefix language-model layers `[0:4]` |
| `action_runtime_candidate` | action-path runtime profile that includes prefix-LM slab plus remaining denoise runtime |

The Gemma denoise expert is separate and is not fully native yet.

## What Is Good Today

- The package has a coherent runtime surface: `src/`, `native/`, `scripts/`, `reports/`, `docs/`.
- The accepted deploy profile is explicit: `hybrid_npu` with
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`.
- Route warmup, wall-clock throughput, substages, and logical copy accounting are captured.
- Pure-GPU remains available as a correctness/regression baseline without contaminating deploy timing.
- Native code is present for both SigLIP GPU support and prefix-LM slab execution.
- Scope limits are documented: no energy advantage, no real-robot safety, no task success claim.

## What Is Not Good Enough Yet

| Gap | Impact | Next step |
|---|---|---|
| Script-like deploy facade | Harder to use as a clean library | Replace argv plumbing with typed config/calls |
| `action_slab` naming | Misleads readers into thinking Gemma expert is native | Rename public docs/API to `prefix_lm_slab`; keep old path alias |
| Hard-coded local defaults | Weak portability | Move ROCm root, `gfx1150`, manifests, and build dirs into profiles/config |
| Source-first only | Clone is not fully runnable | Add asset restore and doctor commands |
| Partial native action path | Full action path remains bottleneck | Attribute and optimize prefix remainder + Gemma denoise expert |
| UMA not fully exploited | Boundary movement remains visible | Add marker-scoped profiling and resident-buffer experiments |
| Profiler/CI gaps | Harder to regress safely | Add no-hardware CI and AMD hardware smoke/profiling gates |

## Claim Boundaries

Can claim:

- source-first standalone AMD APU-specialized Pi0.5/SO101 inference runtime snapshot;
- accepted deploy route is `hybrid_npu`;
- C++/HIP native backends and PyTorch native op are part of the package;
- NPU leverage is scoped to SigLIP suffix layers `16..26`;
- native HIP coverage exists for prefix language-model layers `[0:4]`;
- current packaged steady throughput is about `0.660` model requests/s and `1.979` actions/control steps/s.

Cannot claim:

- full model is NPU-native;
- complete action expert is native;
- UMA makes copies free;
- same-protocol full-deploy hybrid-vs-pure-GPU speedup has already been measured;
- energy advantage;
- real SO101 task success or safety.

## Hardening Roadmap

1. Rename public-facing `action_slab` concepts to `prefix_lm_slab`.
2. Replace script-style facade with typed runtime config and direct library calls.
3. Add asset restore and `doctor` checks.
4. Split runtime modules around `VisionPrefixRuntime`, `PrefixLmSlabRuntime`,
   `ActionDenoiseRuntime`, and `ControlLoopRuntime`.
5. Add marker-scoped rocprof/DD trace commands.
6. Add no-hardware source CI plus AMD hardware smoke instructions.
7. Add same-protocol full-deploy pure-GPU comparison benchmark.
8. Continue action-path native coverage work.
