# Runtime Components

Date: 2026-07-09
Scope: source layout and component boundaries for the standalone runtime.

## Component Map

| Component | Path | Role |
|---|---|---|
| Package entrypoints | `pyproject.toml` | exposes `pi05-amd-runtime-*` CLIs |
| CLI | `src/pi05_amd_runtime/cli.py` | deploy command surface |
| Runtime facade | `src/pi05_amd_runtime/runtime.py` | high-level `Pi05So101Runtime` wrapper over warm loop |
| Runtime config | `src/pi05_amd_runtime/config.py` | deploy defaults and warm-loop arguments |
| Artifact manifest | `src/pi05_amd_runtime/artifacts.py` | required/optional runtime artifact checks |
| Build helper | `src/pi05_amd_runtime/build.py` | native HIP and dispatcher build orchestration |
| Vision adapter | `src/pi05_amd_runtime/vision.py` | creates the current SigLIP warm runtime |
| Warm deploy loop | `src/pi05_amd_runtime/warm_multichunk_action_loop.py` | accepted rollout/deploy implementation |
| SigLIP runtime | `src/pi05_amd_runtime/vision_runtime.py` | hybrid/pure-GPU visual route implementation |
| NPU block runner | `src/pi05_amd_runtime/npu_block_runner.py` | DD/NPU block execution support |
| Prefix-LM native helper | `src/pi05_amd_runtime/native_action_slab.py` | legacy-named native slab helper |
| Benchmark summary | `src/pi05_amd_runtime/benchmark_summary.py` | report summarization |
| Migration audit | `src/pi05_amd_runtime/migration_audit.py` | package/scripts boundary audit |
| Completion audit | `src/pi05_amd_runtime/completion_audit.py` | completion evidence audit |

## CLI Surface

Current entrypoints:

| CLI | Python target | Purpose |
|---|---|---|
| `pi05-amd-runtime-deploy` | `pi05_amd_runtime.cli:main` | run deploy/dry-run flow |
| `pi05-amd-runtime-build` | `pi05_amd_runtime.build:main` | build native artifacts or smoke build |
| `pi05-amd-runtime-audit` | `pi05_amd_runtime.migration_audit:main` | audit package/script boundary |
| `pi05-amd-runtime-summary` | `pi05_amd_runtime.benchmark_summary:main` | summarize benchmark reports |
| `pi05-amd-runtime-completion-audit` | `pi05_amd_runtime.completion_audit:main` | verify package completion evidence |

## Deploy Facade

`Pi05So101Runtime` is intentionally thin:

```text
RuntimeConfig.deploy_default()
  -> ArtifactManifest.assert_ready()
  -> warm_loop.parse_args()
  -> warm_loop.run_rollout(args)
```

Reason:

- the warm deploy loop is the validated behavior source of truth;
- package extraction should not silently rewrite runtime behavior;
- deploy defaults are preserved while docs and APIs mature.

Known weakness:

- the facade still depends on script-style argv plumbing;
- the next API should call typed library functions directly.

## Native Sources

| Native path | Current meaning |
|---|---|
| `native/siglip/amd_gpu_siglip_kernels_lib.cpp` | HIP/hipBLAS support for SigLIP GPU route |
| `native/action_slab/g346_full_slab_backend.cpp` | historical path name for the prefix-LM four-layer HIP slab |
| `native/torch_ops/action_slab_dispatcher.cpp` | PyTorch native op dispatcher for `torch.ops.so101_pi05_g384.four_layer_slab` |

Public docs should call the second component `prefix-LM slab`. The file path remains
`action_slab/` for compatibility with historical build outputs.

## Build Components

`NativeBuildConfig` currently defaults to:

| Field | Value |
|---|---|
| ROCm home | `/opt/rocm-7.2.1` |
| offload arch | `gfx1150` |
| SigLIP source | `native/siglip/amd_gpu_siglip_kernels_lib.cpp` |
| prefix slab source | `native/action_slab/g346_full_slab_backend.cpp` |
| dispatcher source | `native/torch_ops/action_slab_dispatcher.cpp` |
| dispatcher manifest | `reports/pi05_g267.../four_layer_slab_native_weight_export_manifest.json` |

This is correct for the validated local APU profile, but should become configurable through named
profiles before broader push/use.

## Artifact Manifest

`ArtifactManifest` separates required and optional artifacts.

Required examples:

- runtime source modules;
- native source files;
- required small reference artifacts;
- action slab weight manifest;
- restored runner checkpoint;
- generated native `.so` outputs for full deploy.

Optional examples:

- legacy script shims;
- helper scripts retained for historical command compatibility.

This distinction lets source-only checks run before large weights and build outputs are restored.

## Runtime Flow

```text
CLI / API
  -> RuntimeConfig
  -> ArtifactManifest
  -> warm deploy loop
  -> SigLIP/G47 vision route
     -> GPU range layers 2..15
     -> DD/NPU suffix layers 16..26
  -> projector and prefix assembly
  -> prefix-LM slab native op for layers 0..3
  -> remaining prefix/action path in PyTorch/compiled runtime
  -> action chunk
  -> SO101 control/action queue
```

## Compatibility Shims

`scripts/` contains retained command shims. They exist for reproducibility and old command
compatibility. New runtime code should import from `src/pi05_amd_runtime/`.

## Current Weak Points

| Weak point | Practical impact |
|---|---|
| argv-style warm-loop facade | harder to embed as a library |
| `action_slab` historical names | easy to misread as full Gemma action expert |
| local ROCm/build defaults | weak portability |
| large external assets excluded | clone is source-ready, not deploy-ready |
| full action path not decomposed into typed units | harder to profile and optimize |

## Desired Next Component Split

Target component names:

- `VisionPrefixRuntime`
- `PrefixLmSlabRuntime`
- `ActionDenoiseRuntime`
- `ControlLoopRuntime`
- `AmdRuntimeProfiler`
- `AssetRestoreDoctor`

This split would align the package with the actual VLA inference pattern and reduce dependence on
historical probe/script naming.
