# Profiling

The current package has enough evidence for deploy wall-clock throughput claims. It does not yet
have a complete marker-scoped kernel-level profile for every stage. This runbook defines what is
safe to use now and what profiling should be added next.

## Current Benchmark Layer

Use the packaged deploy benchmark for user-facing throughput:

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

Required interpretation:

- route warmup is excluded from measured rollout timing;
- action prewarm is separate from measured action calls;
- deploy mode must not execute pure-GPU, exact-reference, or action-drift side branches;
- wall-clock control rate is the relevant control-loop metric;
- nominal fixed control rate is only the intended simulator/control cadence.

## Current Headline Metrics

Canonical packaged `30x10` deploy result:

| Metric | Value |
|---|---:|
| rollout elapsed | `15.157967699 s` |
| model requests/s | `0.659719047` |
| actions/control steps/s | `1.979157140` |
| nominal fixed control rate | `29.411764706 Hz` |
| actual wall-clock / nominal | `0.067291343` |
| route mean | `0.572775514 s` |
| action mean | `0.858914170 s` |
| chunk total mean | `1.509120371 s` |

The gap between nominal and actual control rate is expected: inference is synchronous and much
slower than the simulator's fixed control cadence.

## Copy Accounting

The deploy reports include logical boundary copy accounting. Treat it as a software ledger:

- useful for identifying runtime boundaries;
- useful for comparing code paths under the same instrumentation;
- not a direct physical DRAM traffic counter;
- not a whole-system energy measurement.

## Power Scope

The current report may include `rocm-smi --showpower --json` samples. This is a GPU package proxy,
not full-system power:

- it does not directly include NPU power;
- it does not include CPU package, DRAM, display, or wall power;
- it should not be used to claim energy advantage.

## ROCm Profiling

For GPU/HIP attribution, profile a short deploy run after assets and native outputs are restored.
Keep profiler outputs out of git unless reduced to small summaries.

Example command shape:

```bash
rocprofv3 --output-format json --output-file reports/profiles/pi05_deploy_rocprof \
  pi05-amd-runtime-deploy \
    --mode deploy \
    --control-steps 9 \
    --n-action-steps 3 \
    --min-model-requests 3 \
    --route-warmup-requests 1 \
    --json-out reports/pi05_amd_runtime_profile_smoke.json \
    --md-out reports/pi05_amd_runtime_profile_smoke.md
```

Do not commit large trace databases. Commit only curated Markdown/JSON summaries that support a
specific claim.

## NPU/DD Profiling

NPU evidence should be scoped to DD/XRT execution:

- DD invocation evidence proves the software route called the NPU path;
- XRT/amdxdna trace evidence is stronger when permissions and tooling allow it;
- route-level timing alone is not a hardware-counter proof.

For future work, collect:

- DD session creation timing;
- per-layer suffix timing;
- XRT job counts for the measured window;
- NPU trace event counts where possible.

## Marker-Scoped Future Work

The next profiling improvement is to add explicit markers for:

1. measured route execution;
2. measured action execution;
3. prefix-LM slab dispatcher call;
4. DD/NPU suffix call;
5. end-to-end measured chunk.

Markers should exclude:

- model loading;
- route warmup;
- action prewarm;
- exact-reference checks;
- pure-GPU verify side branches;
- action-drift side branches.

Until marker-scoped traces exist, use wall-clock deploy reports for throughput and use roofline
analysis only as an explanatory model, not as a substitute for measured profiles.
