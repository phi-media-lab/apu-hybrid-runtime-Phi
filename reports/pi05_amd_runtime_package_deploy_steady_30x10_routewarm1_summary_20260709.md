# Pi0.5/SO101 Packaged Deploy Steady 30x10 Benchmark With Route Warmup

Generated from:

- target JSON: `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.json`
- baseline JSON: `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.json`

## Result

- `overall_pass=true`
- host: `amd`
- device: `AMD Radeon Graphics`
- PyTorch: `2.9.1+rocm7.2.1.gitff65f5bc`
- HIP: `7.2.53211-e1a6bc5663`
- MuJoCo: `3.7.0`
- measurement mode: `deploy`
- executed route: `hybrid_npu`
- side branches executed: `[]`
- measured model requests: `10`
- measured actions/control steps: `30`
- starvation count: `0`
- queue final length: `0`

## Route Warmup

- requested/completed: `1 / 1`
- excluded from rollout timing: `true`
- warmup wall: `2.949470693 s`
- warmup chunk total: `2.927273980 s`
- warmup route: `1.858279964 s`
- warmup action: `0.928113986 s`

## Measured Rollout

- rollout elapsed: `15.157967699 s`
- model requests/s: `0.659719047`
- actions/control steps/s: `1.979157140`
- nominal fixed control rate: `29.411764706 Hz`
- actual wall-clock control rate / nominal: `0.067291343`
- request wall mean: `1.512204998 s`
- chunk total mean: `1.509120371 s`
- chunk total p50: `1.501104477 s`
- route mean: `0.572775514 s`
- action mean: `0.858914170 s`

Per-request measured route timings:

- `0.580441, 0.558510, 0.557915, 0.561696, 0.557171, 0.565161, 0.563232, 0.586396, 0.598153, 0.599080 s`

Per-request measured chunk totals:

- `1.521698, 1.495484, 1.491974, 1.497467, 1.496430, 1.502525, 1.499684, 1.523894, 1.529221, 1.532828 s`

## Dispatcher

- measured slab calls: `10`
- measured mean: `119.548086 ms`
- prewarm mean: `299.861424 ms`

## Baseline Comparison

| Metric | baseline | target | delta |
|---|---:|---:|---:|
| rollout elapsed s | `6.034069361` | `15.157967699` | `9.123898338` |
| model requests/s | `0.662902556` | `0.659719047` | `-0.003183509` |
| actions/control steps/s | `1.988707667` | `1.979157140` | `-0.009550527` |
| chunk total mean s | `1.502085003` | `1.509120371` | `0.007035369` |
| route mean s | `0.567026383` | `0.572775514` | `0.005749130` |
| action mean s | `0.858290922` | `0.858914170` | `0.000623248` |

Baseline route timings:

- `0.581653, 0.552999, 0.561761, 0.571693 s`

Target route timings:

- `0.580441, 0.558510, 0.557915, 0.561696, 0.557171, 0.565161, 0.563232, 0.586396, 0.598153, 0.599080 s`

## Copy Accounting

- entry count: `1130`
- copy count: `1130`
- total: `11136.300049 MiB`
- per measured model request: `1113.630005 MiB`

This is instrumented logical boundary accounting, not a whole-system memory traffic counter.

## Power Scope

- valid samples: `26`
- GPU package proxy mean: `43.539808 W`
- min / p50 / p95 / max: `37.029000 / 45.042500 / 46.016000 / 46.034000 W`
- source: `rocm-smi --showpower --json`

This does not directly measure NPU, CPU package, DRAM, wall, or whole-system power.

## Interpretation

- First-route warmup is explicit and excluded from measured rollout.
- The measured rollout no longer needs a post-hoc drop-first correction for the route path.
- Current measured packaged deploy-loop throughput: `0.660` model requests/s, or `1.979` actions/control steps/s.
- This is a runtime/action-loop benchmark only; it does not claim task success or policy-quality convergence.

