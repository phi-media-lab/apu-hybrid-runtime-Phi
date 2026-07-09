# Pure-GPU Comparison Policy

Pure-GPU remains important, but it has two different roles:

1. correctness/regression baseline;
2. deploy-throughput baseline.

The first role is already present through verify mode. The second role has not yet been measured
with the same full-deploy protocol as the accepted `hybrid_npu` route, so this repo must not claim a
same-protocol full-deploy hybrid-vs-pure-GPU speedup yet.

## Current Evidence

| Question | Current answer |
|---|---|
| Is pure-GPU available? | Yes, as a verify/regression route. |
| Does verify mode check action drift? | Yes, historical verify evidence includes zero-drift gates. |
| Does deploy mode execute pure-GPU side branches? | No, accepted deploy mode is single-path `hybrid_npu`. |
| Is there route-level NPU latency evidence? | Yes, prior NPU route evidence supports SigLIP suffix leverage. |
| Is there same-protocol full-deploy pure-GPU throughput in this package? | No. |

The current packaged steady deploy benchmark is therefore a `hybrid_npu` deploy result:

| Metric | Value |
|---|---:|
| measured model requests | `10` |
| measured control/action steps | `30` |
| model requests/s | `0.659719047` |
| action/control steps/s | `1.979157140` |
| route | `hybrid_npu` |
| side branches | `[]` |

## What Can Be Claimed Today

Allowed:

- pure-GPU remains available for verification and regression;
- accepted deploy timing excludes pure-GPU, exact-reference, and action-drift side branches;
- hybrid route has NPU execution evidence for the SigLIP suffix;
- the packaged `30x10` benchmark measures the deploy `hybrid_npu` route.

Not allowed:

- "hybrid is X times faster than pure-GPU" for full deploy;
- "pure-GPU deploy throughput is worse by Y%" without same-protocol measurement;
- "NPU accelerates the full Pi0.5 model";
- "verify-mode timing is deploy timing."

## Required Apple-To-Apple Protocol

A valid pure-GPU deploy comparison must keep everything except the vision route as equal as
possible.

Required constants:

- same repo commit;
- same restored model assets and checksums;
- same ROCm/PyTorch/XRT/RyzenAI environment;
- same SO101 scene, camera settings, prompt, seed policy, control-step count, and action-step count;
- same action runtime candidate;
- same route warmup policy;
- same action prewarm policy;
- same JSON/Markdown summary format;
- same exclusion of exact-reference, raw-action, pure-GPU verify side branches, and drift checks from
  measured deploy timing.

Required outputs:

- model requests/s;
- actions/control steps/s;
- route mean/p50/p95;
- action mean/p50/p95;
- chunk total mean/p50/p95;
- request wall timing;
- starvation count;
- final queue length;
- copy accounting summary;
- route warmup timing and proof that warmup was excluded from measured rollout.

## Proposed Commands

Current accepted hybrid deploy command shape:

```bash
pi05-amd-runtime-deploy \
  --mode deploy \
  --control-steps 30 \
  --n-action-steps 3 \
  --min-model-requests 10 \
  --route-warmup-requests 1 \
  --json-out reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.json \
  --md-out reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.md
```

A future pure-GPU deploy baseline should use the same wrapper once a deploy-only pure-GPU route flag
is promoted. Until then, pure-GPU should stay in verify mode or low-level experimental passthrough
runs and must not be described as a packaged deploy baseline.

## Pass/Fail Interpretation

The comparison should be interpreted in three layers:

1. Correctness gate: verify mode must show route/action agreement within the accepted tolerances.
2. Route timing: the SigLIP route can be compared once both routes run without verify side branches.
3. Full deploy timing: only the full deploy protocol can support user-facing throughput claims.

If the hybrid route wins only at the route level but the action expert dominates end-to-end timing,
the conclusion should say that. The project goal is to prove useful APU specialization, not to force
every benchmark to show a large full-loop speedup.
