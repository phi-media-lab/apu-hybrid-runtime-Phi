# Docs Organization Plan

Date: 2026-07-09
Scope: organize the detailed AMD APU-specialized Pi0.5/SO101 runtime analysis under this standalone
runtime repo so the repo can be pushed and reviewed without the full historical reports tree.

## 1. Design Goal

The standalone runtime should not push as a code dump plus scattered benchmark reports. It should
push with a coherent documentation surface that answers:

- What problem does this runtime solve?
- What exactly runs on CPU, GPU, NPU, and shared memory?
- What part of Pi0.5/SO101 is optimized?
- What throughput has been measured?
- What can be compared to pure-GPU, and what cannot yet be claimed?
- Why does the runtime still need C++/HIP/DD/XRT instead of being pure Python?
- What remains incomplete or intentionally out of scope?

The documentation should make the runtime understandable without requiring the reader to inspect
hundreds of historical G-series probe reports.

## 2. Directory Layout

Target layout:

```text
docs/
  README.md
  DOCS_ORGANIZATION_PLAN.md
  PACKAGE_LAYOUT.md
  ASSETS.md
  runtime_assets.sha256
  analysis/
    README.md
    runtime-goal.md
    neural-architecture.md
    apu-microarchitecture.md
    computation-and-roofline.md
    uma-and-boundary-accounting.md
    vla-cpp-design-comparison.md
  design/
    README.md
    standalone-runtime-justification.md
    runtime-components.md
    naming-and-claim-boundaries.md
    future-hardening.md
  benchmarks/
    README.md
    deploy-throughput.md
    pure-gpu-comparison-policy.md
    profiling-and-roofline-methodology.md
  operations/
    README.md
    build-and-smoke.md
    asset-restore.md
    amd-runtime-environment.md
    profiling.md
  evidence/
    README.md
    canonical-reports.md
```

This plan creates the directory scaffold first. The detailed documents should then be populated by
curating the pre-package source reports listed below.

## 3. What Belongs In `docs/`

`docs/` should contain human-authored or curated material:

- architecture explanations;
- design justification;
- benchmark interpretation;
- claim boundaries;
- reproducibility instructions;
- diagrams or small SVG assets when they are directly referenced by docs;
- links to canonical generated evidence in `reports/`.

`docs/` should not contain:

- large raw benchmark JSON;
- `.npz` activation dumps;
- profiler SQLite databases;
- generated logs;
- model weights;
- machine-local secrets or tokens;
- every historical probe report.

## 4. What Stays In `reports/`

`reports/` should stay as the machine evidence layer:

- package deploy smoke and steady benchmark reports;
- package migration/completion audit reports;
- scripts boundary audit reports;
- small required manifests and reference artifacts;
- selected summary Markdown generated from JSON.

For push, the repo should prefer small summary `.md` files and only keep raw `.json` when it is
needed to reproduce or audit a documented claim.

## 5. Source Material Mapping

The pre-package source tree contains detailed analysis under its top-level `reports/` directory.
Before final push, curate these into `docs/`:

| Pre-package source | Target doc | Treatment |
|---|---|---|
| `reports/pi05_amd_runtime_computation_roofline_full_report_zh_20260709.md` | `docs/analysis/computation-and-roofline.md` | Rewrite as canonical English/Chinese narrative; keep key tables, trim command-history noise |
| `reports/pi05_amd_runtime_neural_architecture_deep_dive_20260709.md` | `docs/analysis/neural-architecture.md` | Preserve detailed network decomposition and correct prefix-LM vs Gemma expert distinction |
| `reports/pi05_amd_apu_microarchitecture_section_plan_20260709.md` | `docs/analysis/apu-microarchitecture.md` | Convert from section plan into stable hardware role note |
| `reports/pi05_amd_runtime_standalone_design_justification_review_20260709.md` | `docs/design/standalone-runtime-justification.md` | Keep as design review; update paths to standalone repo-relative paths |
| `reports/pi05_amd_runtime_reference_materials_review_20260709.md` | `docs/design/future-hardening.md` | Extract reference lessons, especially C++/HIP/runtime packaging guidance |
| `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.md` | `docs/benchmarks/deploy-throughput.md` | Use as canonical throughput table and interpretation |
| `reports/pi05_g402_so101_amd_apu_specialized_inference_runtime_success_criteria_audit_20260709.md` | `docs/evidence/canonical-reports.md` | Cite as success criteria evidence, not prose source |
| `reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.md` | `docs/evidence/canonical-reports.md` | Cite as scoped goal completion evidence |

## 6. Canonical Narrative Order

The final push-ready docs should tell the story in this order:

1. Goal and scope: Pi0.5/SO101 AMD APU-specialized inference runtime.
2. Model decomposition: SigLIP vision tower, projector, prefix LM, Gemma denoise expert, action heads.
3. Hardware mapping: CPU orchestration, `gfx1150` GPU, `aie2p` NPU, UMA.
4. Runtime design: Python facade, C++/HIP native backends, PyTorch native op, DD/XRT route.
5. Throughput: measured deploy `30x10`, nominal vs wall-clock control rate.
6. Pure-GPU comparison: correctness gate and route-level win; no measured same-protocol full-deploy ratio yet.
7. Roofline: dense GEMM-heavy behavior and action path bottleneck.
8. Standalone packaging: source-first repo, excluded assets, build/audit commands.
9. Gaps: naming cleanup, typed API, asset restore, marker-scoped profiling, complete action path attribution.

## 7. Naming Rules

Use these names consistently:

- `hybrid_npu`: accepted deploy route.
- `SigLIP/G47 route`: project name for the current visual route; not a hardware name.
- `GPU range`: SigLIP layers `2..15`.
- `DD/NPU suffix`: SigLIP layers `16..26`.
- `prefix-LM slab`: native HIP slab over `paligemma.model.language_model.layers[0:4]`.
- `Gemma denoise expert`: separate 18-layer action expert, not covered by the four-layer slab.
- `logical copy accounting`: software-visible boundary ledger, not physical DRAM traffic.

Avoid using `action_slab` as a public-facing concept except when referring to legacy file paths.
If used, explain that it is historical naming for the current prefix-LM slab backend.

## 8. Claim Boundaries

Allowed claims:

- The package is a source-first standalone runtime snapshot.
- Accepted deploy profile is single-path `hybrid_npu`.
- Current packaged steady throughput is about `0.660` model requests/s and `1.979` action/control steps/s.
- Hybrid vs pure-GPU correctness is checked through verify gates.
- NPU leverage is proven for SigLIP suffix layers `16..26`.
- Native HIP coverage exists for prefix-LM layers `[0:4]`.

Disallowed claims:

- Full model runs on NPU.
- Full action expert is native.
- UMA makes copies free.
- Same-protocol full-deploy hybrid-vs-pure-GPU speedup has already been measured.
- Energy advantage has been proven.
- Real SO101 task success or safety has been proven.

## 9. Push Readiness Rules

Before push:

1. `docs/README.md` must be the documentation entrypoint.
2. Every `docs/*/README.md` must describe what belongs in that section.
3. Any imported generated report must be path-normalized to this standalone repo.
4. Large raw files must stay out of `docs/`.
5. Run token scan:

```bash
rg -n 'hf_[A-Za-z0-9]+' .
```

6. Run source checks:

```bash
python -m compileall -q src
pi05-amd-runtime-audit --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json
pi05-amd-runtime-build --smoke --json-out reports/pi05_amd_runtime_build_smoke_latest.json
```

7. If docs cite benchmark numbers, the cited generated report must remain under `reports/` or be
listed in `docs/evidence/canonical-reports.md`.

## 10. Current Population Status

The planned push-review documentation set has been populated:

1. `docs/analysis/runtime-goal.md`
2. `docs/analysis/neural-architecture.md`
3. `docs/analysis/apu-microarchitecture.md`
4. `docs/analysis/computation-and-roofline.md`
5. `docs/analysis/uma-and-boundary-accounting.md`
6. `docs/analysis/vla-cpp-design-comparison.md`
7. `docs/design/standalone-runtime-justification.md`
8. `docs/design/runtime-components.md`
9. `docs/design/naming-and-claim-boundaries.md`
10. `docs/design/future-hardening.md`
11. `docs/benchmarks/deploy-throughput.md`
12. `docs/benchmarks/pure-gpu-comparison-policy.md`
13. `docs/benchmarks/profiling-and-roofline-methodology.md`
14. `docs/operations/build-and-smoke.md`
15. `docs/operations/asset-restore.md`
16. `docs/operations/amd-runtime-environment.md`
17. `docs/operations/profiling.md`
18. `docs/evidence/canonical-reports.md`

Future docs should be added only when new evidence, APIs, profiling traces, release packaging, or
runtime behavior changes require them.
