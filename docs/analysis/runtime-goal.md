# Runtime Goal

This repo exists to package and review a local AMD APU-specialized Pi0.5/SO101 inference runtime.
The goal is not to create a generic robotics runtime, a generic VLA runtime, or a pure-PyTorch demo.
The goal is to prove that the Pi0.5/SO101 inference stack can be split and scheduled in a way that
uses the local AMD APU architecture deliberately.

## Goal Statement

Build, package, and validate a deployment-style Pi0.5/SO101 inference stack for the local AMD APU:

- `gfx1150` ROCm GPU executes dense tensor work that is naturally GPU-shaped.
- `aie2p`/RyzenAI NPU executes the validated fixed-shape SigLIP suffix route.
- CPU owns orchestration, MuJoCo/SO101 simulation glue, Python control flow, and runtime decisions.
- UMA is treated as a design constraint for data placement and boundary accounting, not as "free"
  memory movement.
- Verify mode remains available so route and action changes can be checked against zero-drift gates.

The core claim is architectural and runtime-oriented:

```text
Pi0.5/SO101 can be deployed as an AMD APU-specialized hybrid GPU+NPU runtime with explicit
boundary accounting and reproducible throughput evidence.
```

## Current Accepted Runtime

The accepted deploy route is `hybrid_npu`.

The packaged command surface is:

```bash
pi05-amd-runtime-deploy --mode deploy
```

The production-style loop underneath the wrapper resolves to:

```text
measurement_mode = deploy
route = hybrid_npu
action_runtime_candidate = four_layer_slab_dispatcher_native_op_plus_prefix_compile
route_warmup_requests = user-configurable, 1 in the canonical 30x10 benchmark
```

The currently documented steady benchmark uses:

```bash
pi05-amd-runtime-deploy \
  --mode deploy \
  --control-steps 30 \
  --n-action-steps 3 \
  --min-model-requests 10 \
  --route-warmup-requests 1
```

## Hardware Mapping

| Runtime region | Current mapping | Reason |
|---|---|---|
| SO101 observation, MuJoCo, action queue | CPU | control flow, environment state, Python object logic |
| SigLIP early/middle range | GPU/HIP/PyTorch | dense fixed-shape tensor work with existing ROCm execution |
| SigLIP suffix layers `16..26` | DD/NPU route | validated fixed-shape NPU execution boundary |
| Projector and remaining action path | GPU/PyTorch | dense tensor path still dominated by GPU/PyTorch action runtime |
| Prefix-LM layers `[0:4]` | HIP/hipBLAS prefix-LM slab through PyTorch native op | native coverage for a fixed four-layer prefix segment |
| UMA and boundary transfers | explicit accounting | required to avoid claiming zero-copy behavior without proof |

## What Is Already Proven

The current package can claim:

- source-first standalone runtime package exists;
- accepted deploy route is single-path `hybrid_npu`;
- route warmup can be separated from measured rollout timing;
- measured steady deploy throughput is about `0.660` model requests/s and `1.979` action/control
  steps/s in the packaged `30x10` benchmark;
- verify mode remains available as a correctness harness;
- pure-GPU remains available as a regression baseline;
- NPU leverage is proven for the SigLIP suffix route, not for the whole model;
- native HIP coverage exists for the prefix-LM slab over `paligemma.model.language_model.layers[0:4]`.

## Non-Goals

This repo must not claim:

- the full Pi0.5 model runs on NPU;
- the full Gemma denoise action expert is native HIP/C++;
- same-protocol full-deploy hybrid-vs-pure-GPU throughput speedup has already been measured;
- UMA makes memory movement free;
- energy advantage has been proven;
- real SO101 task success or real-robot safety has been proven.

## Why SO101

The local target is Pi0.5/SO101 because this is the available policy/runtime path with a local
checkpoint and local simulation assets. The goal is AMD APU-specialized inference runtime design,
not DROID/Franka task coverage. SO101 is the practical local policy surface for exercising the
vision-action runtime and control-loop throughput.

## Completion Criteria For This Runtime Package

For the current package to be considered push-review ready, the repo should provide:

1. Source-level runtime entry points under `src/pi05_amd_runtime/`.
2. Native C++/HIP sources under `native/`.
3. Clear separation between deploy timing and verify/correctness side branches.
4. Asset restore instructions for excluded model weights.
5. Build and smoke commands that can run without committing generated build outputs.
6. Curated docs under `docs/` that explain model decomposition, hardware mapping, throughput,
   pure-GPU comparison boundaries, UMA/copy accounting, and remaining hardening work.
7. Generated evidence under `reports/` for the benchmark and audit claims used by docs.

## Next Technical Direction

The immediate runtime direction is not to broaden model/task scope. It is to make the existing
APU-specialized split more stable and more native:

- harden the deploy CLI and artifact restore path;
- keep pure-GPU comparison as a controlled benchmark mode;
- improve action-path attribution, especially the Gemma denoise expert;
- move more stable runtime boundaries toward typed C++/HIP/DD interfaces where that reduces Python
  overhead or makes profiling more deterministic;
- add marker-scoped profiling around the accepted deploy path.
