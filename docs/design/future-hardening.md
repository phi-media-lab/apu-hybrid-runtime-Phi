# Future Hardening

The current runtime is push-review ready as a source-first AMD APU-specialized runtime snapshot. It
is not yet a mature reusable product. This document lists the hardening work that should happen next
without weakening the current claim boundaries.

## Current Baseline

The package already has:

- Python CLI entry points for deploy, build, audit, summary, and completion audit;
- C++/HIP native sources for SigLIP GPU support and the prefix-LM slab;
- a PyTorch native op dispatcher for `torch.ops.so101_pi05_g384.four_layer_slab`;
- source-tree checks that do not require large model weights;
- generated deploy benchmark and completion-audit evidence under `reports/`;
- curated docs under `docs/`.

## Priority 1: Stabilize The Public Runtime Surface

The public API should become smaller and more typed:

- keep `pi05-amd-runtime-deploy` as the primary user entry point;
- keep low-level warm-loop arguments available through passthrough, but do not make them the public
  default surface;
- move route/profile selection into named runtime profiles rather than long historical candidate
  strings;
- make deploy and verify modes explicit in output reports;
- fail loudly when required assets or native build outputs are missing.

Current issue:

- historical names such as `action_slab` and `four_layer_slab_dispatcher_native_op_plus_prefix_compile`
  are accurate as file/profile identifiers, but too implementation-shaped for a stable public API.

## Priority 2: Harden Asset And Environment Restore

The current package excludes multi-GB weights and generated build products. That is correct for git,
but restore should become more deterministic:

- provide a single restore script after the manual instructions settle;
- verify `docs/runtime_assets.sha256` before any full deploy benchmark;
- report missing assets with exact paths and sizes;
- separate source-only checks from full runtime checks in CI;
- document ROCm/PyTorch/XRT/RyzenAI compatibility as a versioned matrix.

## Priority 3: Make Native Build Outputs Reproducible

Native build currently targets the local APU with `--offload-arch=gfx1150`.

Hardening work:

- keep `gfx1150` as the default for this package;
- allow explicit `--offload-arch` for experiments without changing docs claims;
- record compiler, ROCm, PyTorch, and HIP versions in build reports;
- keep generated `.so` outputs out of git unless a release process explicitly packages binaries;
- add smoke tests that validate symbol presence, not only file existence.

## Priority 4: Improve Action-Path Attribution

The largest remaining performance question is the action path. Current native coverage is only the
prefix-LM slab over language-model layers `[0:4]`; it is not the complete Gemma denoise action
expert.

Hardening work:

- split action timing into prefix-LM slab, remaining Gemma denoise layers, heads, and postprocess;
- measure the remaining action expert with marker-scoped traces;
- decide whether more layers should move to HIP/C++ based on measured bottlenecks;
- avoid claiming a full native action expert until the implementation actually covers it.

## Priority 5: Add Marker-Scoped Profiling

Current benchmark reports are enough for wall-clock runtime claims. They are not enough for deep
kernel-level attribution.

Hardening work:

- add a measured-window marker around route execution;
- add a measured-window marker around action execution;
- keep route warmup and action prewarm outside the measured markers;
- collect rocprof traces for the accepted deploy path;
- collect XRT/DD traces for NPU execution where permissions allow it;
- summarize trace evidence into small Markdown/JSON reports instead of committing large profiler
  databases.

## Priority 6: Complete Pure-GPU Deploy Comparison

Pure-GPU is available as a verify/regression baseline, but same-protocol full-deploy hybrid-vs-pure
GPU throughput has not yet been measured.

Hardening work:

- define a deploy-only pure-GPU route that disables exact-reference and drift side branches;
- use the same action runtime candidate, control-step count, action-step count, restored assets,
  warmup policy, and reporting format;
- compare wall-clock throughput and per-stage timings;
- keep correctness verification as a separate gate, not part of the measured deploy window.

## Priority 7: Consider A More Native Runtime Core

The current package uses Python as the CLI/orchestration layer and C++/HIP/DD where performance
requires it. A deeper AMD-specialized runtime may eventually need more C++:

- C++ ownership for stable tensor contracts and resident buffers;
- HIP/hipBLASLt/rocBLAS/Composable Kernel experiments for fixed-shape GEMM-heavy regions;
- DD/XRT integration with explicit buffer ownership where the vendor stack supports it;
- a Python client facade over a narrower native runtime core.

This should be driven by profiling evidence, not by replacing Python for its own sake.

## Release Checklist Before A Public Push

Before pushing broadly, check:

1. `python -m compileall -q src`
2. `pi05-amd-runtime-audit --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json`
3. `pi05-amd-runtime-build --smoke --json-out reports/pi05_amd_runtime_build_smoke_latest.json`
4. `rg -n 'hf_[A-Za-z0-9]+' .`
5. `rg -n '/(home|Users)/' . --glob '!build/**' --glob '!**/__pycache__/**' --glob '!.git/**'`
6. `sha256sum -c docs/runtime_assets.sha256` after restoring large assets
7. full deploy smoke after restoring assets and building native outputs

The release should not include generated build outputs, profiler databases, virtual environments,
private tokens, or large model weights.
