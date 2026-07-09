# Pi0.5 AMD Runtime Documentation

This directory is the human-readable documentation surface for the standalone AMD APU-specialized
Pi0.5/SO101 inference runtime.

The repo intentionally separates narrative documentation from machine evidence:

- `docs/`: curated design notes, architecture analysis, benchmark interpretation, and operator docs.
- `reports/`: generated audit outputs, benchmark JSON/Markdown, and small required runtime artifacts.
- `native/`: C++/HIP source-level implementation notes live next to the native source.

## Reader Path

For a push-ready public or collaborator review, read in this order:

1. `../README.md` for package scope, quick start, and validated environment.
2. `PACKAGE_LAYOUT.md` for what is source of truth inside the repo.
3. `DOCS_ORGANIZATION_PLAN.md` for how detailed analysis should be curated here before push.
4. `design/README.md` for runtime design principles and claim boundaries.
5. `analysis/README.md` for model, APU, UMA, roofline, and VLA runtime discussion.
6. `benchmarks/README.md` for throughput interpretation and apple-to-apple comparison rules.
7. `operations/README.md` for build, asset restore, smoke checks, and profiling expectations.
8. `evidence/README.md` for how to treat generated reports and which files are canonical.

## Current Canonical Docs

- `analysis/runtime-goal.md`
- `analysis/neural-architecture.md`
- `analysis/apu-microarchitecture.md`
- `analysis/computation-and-roofline.md`
- `analysis/uma-and-boundary-accounting.md`
- `analysis/vla-cpp-design-comparison.md`
- `design/standalone-runtime-justification.md`
- `design/runtime-components.md`
- `design/naming-and-claim-boundaries.md`
- `design/future-hardening.md`
- `benchmarks/deploy-throughput.md`
- `benchmarks/pure-gpu-comparison-policy.md`
- `benchmarks/profiling-and-roofline-methodology.md`
- `operations/build-and-smoke.md`
- `operations/asset-restore.md`
- `operations/amd-runtime-environment.md`
- `operations/profiling.md`
- `evidence/canonical-reports.md`

## Push Policy

Keep `docs/` lightweight and reviewable:

- Prefer curated Markdown over raw historical logs.
- Prefer summary tables over multi-megabyte JSON dumps.
- Keep generated raw evidence in `reports/`, not in `docs/`.
- Do not commit large model weights, build outputs, profiler databases, virtual environments, or private tokens.
- Do not over-claim full-model NPU execution, energy advantage, real-robot safety, or task success.

## Current Status

The planned push-review documentation set is populated. Future documentation work should be tied to
new runtime evidence, API changes, profiling traces, or release-packaging decisions.
