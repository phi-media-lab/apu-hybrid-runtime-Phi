# Pi0.5/SO101 Packaged Deploy Steady Benchmark With Route Warmup

Generated from:

- target JSON: `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.json`
- baseline JSON: `reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.json`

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
- measured model requests: `4`
- measured actions/control steps: `12`
- starvation count: `0`
- queue final length: `0`

## Route Warmup

- requested/completed: `1 / 1`
- excluded from rollout timing: `true`
- warmup wall: `2.915636088 s`
- warmup chunk total: `2.892010364 s`
- warmup route: `1.815808197 s`
- warmup action: `0.932256593 s`

## Measured Rollout

- rollout elapsed: `6.034069361 s`
- model requests/s: `0.662902556`
- actions/control steps/s: `1.988707667`
- nominal fixed control rate: `29.411764706 Hz`
- actual wall-clock control rate / nominal: `0.067616061`
- request wall mean: `1.505061636 s`
- chunk total mean: `1.502085003 s`
- chunk total p50: `1.503783283 s`
- route mean: `0.567026383 s`
- action mean: `0.858290922 s`

Per-request measured route timings:

- `0.581653, 0.552999, 0.561761, 0.571693 s`

Per-request measured chunk totals:

- `1.519083, 1.481690, 1.501319, 1.506247 s`

## Dispatcher

- measured slab calls: `4`
- measured mean: `120.071985 ms`
- prewarm mean: `302.037683 ms`

## Baseline Comparison

| Metric | baseline | target | delta |
|---|---:|---:|---:|
| rollout elapsed s | `7.415400434` | `6.034069361` | `-1.381331073` |
| model requests/s | `0.539417936` | `0.662902556` | `0.123484619` |
| actions/control steps/s | `1.618253809` | `1.988707667` | `0.370453857` |
| chunk total mean s | `1.842540765` | `1.502085003` | `-0.340455762` |
| route mean s | `0.862344358` | `0.567026383` | `-0.295317974` |
| action mean s | `0.882039430` | `0.858290922` | `-0.023748508` |

Baseline route timings:

- `1.750824, 0.578055, 0.559420, 0.561078 s`

Target route timings:

- `0.581653, 0.552999, 0.561761, 0.571693 s`

## Copy Accounting

- entry count: `452`
- copy count: `452`
- total: `4454.520020 MiB`
- per measured model request: `1113.630005 MiB`

This is instrumented logical boundary accounting, not a whole-system memory traffic counter.

## Power Scope

- valid samples: `11`
- GPU package proxy mean: `45.407273 W`
- min / p50 / p95 / max: `45.024000 / 45.093000 / 46.028000 / 46.045000 W`
- source: `rocm-smi --showpower --json`

This does not directly measure NPU, CPU package, DRAM, wall, or whole-system power.

## Interpretation

- First-route warmup is explicit and excluded from measured rollout.
- The measured rollout no longer needs a post-hoc drop-first correction for the route path.
- Current measured packaged deploy-loop throughput: `0.663` model requests/s, or `1.989` actions/control steps/s.
- This is a runtime/action-loop benchmark only; it does not claim task success or policy-quality convergence.

