# Evidence Docs

This section should explain which generated reports are canonical and how to cite them.

Generated reports remain under `../../reports/`. Do not duplicate large raw evidence into `docs/`.

Canonical packaged evidence currently includes:

- `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.md`
- `../../reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.json`
- `../../reports/pi05_amd_runtime_package_migration_completion_audit_20260709.md`
- `../../reports/pi05_g402_so101_amd_apu_specialized_inference_runtime_success_criteria_audit_20260709.md`
- `../../reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.md`
- `../../reports/pi05_amd_runtime_scripts_boundary_audit_20260709.md`
- `../../reports/pi05_amd_runtime_build_smoke_latest.json`

The curated evidence index is `canonical-reports.md`.

Evidence handling rules:

- Cite summary Markdown for human explanation.
- Keep raw JSON only when needed for audit/reproducibility.
- Do not cite machine-local or pre-package source-tree paths in final push docs.
- Any externally required asset must be listed in `../ASSETS.md` or `../runtime_assets.sha256`.
