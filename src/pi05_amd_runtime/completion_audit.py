"""Completion audit for the packaged Pi0.5/SO101 AMD runtime migration."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib
from typing import Any, Sequence

from .artifacts import ArtifactManifest
from .benchmark_summary import derived_metrics
from .migration_audit import build_report as build_migration_report
from .paths import default_repo_root


DEFAULT_PATHS = {
    "goal_doc": "reports/pi05_so101_amd_apu_specialized_inference_goal_20260706.md",
    "boundary_audit_md": "reports/pi05_amd_runtime_scripts_boundary_audit_20260709.md",
    "g403_completion_json": "reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.json",
    "build_smoke_json": "reports/pi05_amd_runtime_build_smoke_latest.json",
    "deploy_smoke_json": "reports/pi05_amd_runtime_package_deploy_smoke_20260709.json",
    "steady_12x4_json": "reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.json",
    "steady_12x4_summary_json": "reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.json",
    "steady_30x10_json": "reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.json",
    "steady_30x10_summary_json": "reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.json",
}

EXPECTED_ENTRYPOINTS = {
    "pi05-amd-runtime-build": "pi05_amd_runtime.build:main",
    "pi05-amd-runtime-deploy": "pi05_amd_runtime.cli:main",
    "pi05-amd-runtime-audit": "pi05_amd_runtime.migration_audit:main",
    "pi05-amd-runtime-summary": "pi05_amd_runtime.benchmark_summary:main",
    "pi05-amd-runtime-completion-audit": "pi05_amd_runtime.completion_audit:main",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args(argv)


def repo_root(args: argparse.Namespace) -> Path:
    return (args.repo_root or default_repo_root()).resolve()


def get_path(data: Any, path: Sequence[str], default: Any = None) -> Any:
    current = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def rel(repo: Path, path: Path) -> str:
    try:
        return str(path.relative_to(repo))
    except ValueError:
        return str(path)


def check(pass_value: bool, *, evidence: Any = None, detail: str = "") -> dict[str, Any]:
    return {"pass": bool(pass_value), "detail": detail, "evidence": evidence}


def all_build_components_pass(report: dict[str, Any]) -> bool:
    results = report.get("results", {})
    if isinstance(results, dict):
        return all(bool(item.get("build_pass")) for item in results.values() if isinstance(item, dict))
    if isinstance(results, list):
        return all(bool(item.get("build_pass")) for item in results if isinstance(item, dict))
    return False


def deploy_metrics(report: dict[str, Any]) -> dict[str, Any]:
    metrics = derived_metrics(report)
    return {
        "overall_pass": metrics["overall_pass"],
        "executed_route": metrics["executed_route"],
        "measurement_mode": metrics["measurement_mode"],
        "model_request_count": metrics["model_request_count"],
        "control_steps": metrics["control_steps"],
        "starvation_count": metrics["starvation_count"],
        "queue_len_final": metrics["queue_len_final"],
        "model_requests_per_s": metrics["model_requests_per_s"],
        "actions_per_s": metrics["actions_per_s"],
        "route_mean_s": metrics["route_mean_s"],
        "action_mean_s": metrics["action_mean_s"],
        "route_warmup": metrics["route_warmup"],
        "copy_total_mib": get_path(metrics, ["copy_accounting", "total_mib"]),
        "copy_mib_per_model_request": get_path(metrics, ["copy_accounting", "mib_per_model_request"]),
    }


def deploy_checks(report: dict[str, Any], *, min_requests: int, min_steps: int, require_route_warmup: bool) -> bool:
    checks = report.get("checks", {})
    metrics = deploy_metrics(report)
    warmup = metrics["route_warmup"]
    base = (
        bool(checks.get("overall_pass"))
        and metrics["executed_route"] == "hybrid_npu"
        and metrics["measurement_mode"] == "deploy"
        and int(metrics["model_request_count"]) >= min_requests
        and int(metrics["control_steps"]) >= min_steps
        and int(metrics["starvation_count"]) == 0
        and bool(checks.get("deploy_no_pure_gpu_route_if_deploy"))
        and bool(checks.get("deploy_no_exact_reference_if_deploy"))
        and bool(checks.get("deploy_no_action_drift_side_branches_if_deploy"))
        and bool(checks.get("quality_not_claimed"))
    )
    if not require_route_warmup:
        return base
    return (
        base
        and bool(checks.get("route_warmup_recorded"))
        and bool(checks.get("route_warmup_completed_if_requested"))
        and bool(checks.get("route_warmup_excluded_from_rollout_timing"))
        and int(warmup.get("requested") or 0) >= 1
        and int(warmup.get("completed") or 0) >= 1
        and bool(warmup.get("excluded_from_rollout_timing"))
    )


def summary_checks(summary: dict[str, Any], *, min_requests: int, min_steps: int) -> bool:
    target = summary.get("target", {})
    return (
        bool(target.get("overall_pass"))
        and int(target.get("model_request_count") or 0) >= min_requests
        and int(target.get("control_steps") or 0) >= min_steps
        and float(target.get("model_requests_per_s") or 0.0) > 0
        and float(target.get("actions_per_s") or 0.0) > 0
    )


def load_inputs(repo: Path) -> dict[str, Any]:
    paths = {name: repo / rel_path for name, rel_path in DEFAULT_PATHS.items()}
    return {
        "paths": {name: str(path) for name, path in paths.items()},
        "path_exists": {name: path.exists() for name, path in paths.items()},
        "goal_doc_text": read_text(paths["goal_doc"]) if paths["goal_doc"].exists() else "",
        "boundary_audit_text": read_text(paths["boundary_audit_md"]) if paths["boundary_audit_md"].exists() else "",
        "g403": read_json(paths["g403_completion_json"]) if paths["g403_completion_json"].exists() else {},
        "build_smoke": read_json(paths["build_smoke_json"]) if paths["build_smoke_json"].exists() else {},
        "deploy_smoke": read_json(paths["deploy_smoke_json"]) if paths["deploy_smoke_json"].exists() else {},
        "steady_12x4": read_json(paths["steady_12x4_json"]) if paths["steady_12x4_json"].exists() else {},
        "steady_12x4_summary": read_json(paths["steady_12x4_summary_json"])
        if paths["steady_12x4_summary_json"].exists()
        else {},
        "steady_30x10": read_json(paths["steady_30x10_json"]) if paths["steady_30x10_json"].exists() else {},
        "steady_30x10_summary": read_json(paths["steady_30x10_summary_json"])
        if paths["steady_30x10_summary_json"].exists()
        else {},
    }


def pyproject_scripts(repo: Path) -> dict[str, str]:
    data = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = get_path(data, ["project", "scripts"], {}) or {}
    return {str(key): str(value) for key, value in scripts.items()}


def build_completion_report(repo: Path) -> dict[str, Any]:
    inputs = load_inputs(repo)
    manifest = ArtifactManifest(repo)
    migration = build_migration_report(repo)
    scripts = pyproject_scripts(repo)
    missing_required = manifest.missing_required()
    path_exists = inputs["path_exists"]

    g403 = inputs["g403"]
    build_smoke = inputs["build_smoke"]
    deploy_smoke = inputs["deploy_smoke"]
    steady_12x4 = inputs["steady_12x4"]
    steady_30x10 = inputs["steady_30x10"]
    steady_12x4_summary = inputs["steady_12x4_summary"]
    steady_30x10_summary = inputs["steady_30x10_summary"]
    goal_doc_text = inputs["goal_doc_text"]
    boundary_audit_text = inputs["boundary_audit_text"]

    entrypoint_mismatches = {
        name: {"expected": value, "actual": scripts.get(name)}
        for name, value in EXPECTED_ENTRYPOINTS.items()
        if scripts.get(name) != value
    }

    checks = {
        "all_required_paths_exist": check(
            all(path_exists.values()),
            evidence={name: exists for name, exists in path_exists.items() if not exists},
            detail="All source evidence reports and docs must be present.",
        ),
        "runtime_goal_g403_complete": check(
            bool(get_path(g403, ["checks", "overall_pass"]))
            and bool(get_path(g403, ["decision", "project_goal_complete"]))
            and bool(get_path(g403, ["decision", "thread_goal_can_be_marked_complete"]))
            and not get_path(g403, ["decision", "remaining_required_work"], ["missing"]),
            evidence={
                "overall_pass": get_path(g403, ["checks", "overall_pass"]),
                "project_goal_complete": get_path(g403, ["decision", "project_goal_complete"]),
                "remaining_required_work": get_path(g403, ["decision", "remaining_required_work"]),
            },
            detail="The scoped runtime goal must already be completion-audited.",
        ),
        "package_boundary_audit_passes_live": check(
            bool(get_path(migration, ["checks", "overall_pass"]))
            and int(get_path(migration, ["package_scan", "violation_count"], -1)) == 0
            and not get_path(migration, ["manifest_scan", "required_script_artifacts"], ["missing"]),
            evidence={
                "checks": migration.get("checks"),
                "package_file_count": get_path(migration, ["package_scan", "package_file_count"]),
                "manifest_artifact_count": get_path(migration, ["manifest_scan", "artifact_count"]),
                "required_script_artifacts": get_path(migration, ["manifest_scan", "required_script_artifacts"]),
            },
            detail="Accepted package code must not depend on historical top-level probe modules.",
        ),
        "artifact_manifest_ready": check(
            not missing_required,
            evidence=[{"name": status.name, "path": str(status.path)} for status in missing_required],
            detail="Package deploy dry-run readiness depends on required artifacts existing.",
        ),
        "console_entrypoints_registered": check(
            not entrypoint_mismatches,
            evidence=entrypoint_mismatches,
            detail="The accepted user-facing tools must be registered in pyproject.toml.",
        ),
        "native_build_smoke_passes": check(
            bool(build_smoke.get("overall_pass")) and all_build_components_pass(build_smoke),
            evidence={
                "overall_pass": build_smoke.get("overall_pass"),
                "components": {
                    key: value.get("build_pass")
                    for key, value in (build_smoke.get("results") or {}).items()
                    if isinstance(value, dict)
                },
            },
            detail="Native SigLIP, action slab backend, and dispatcher build smoke must pass.",
        ),
        "packaged_deploy_smoke_passes": check(
            deploy_checks(deploy_smoke, min_requests=1, min_steps=1, require_route_warmup=False),
            evidence=deploy_metrics(deploy_smoke) if deploy_smoke else {},
            detail="The packaged CLI must run a real deploy-mode hybrid/NPU smoke.",
        ),
        "packaged_12x4_routewarm_passes": check(
            deploy_checks(steady_12x4, min_requests=4, min_steps=12, require_route_warmup=True),
            evidence=deploy_metrics(steady_12x4) if steady_12x4 else {},
            detail="The shorter warmup-separated steady benchmark must pass.",
        ),
        "packaged_30x10_routewarm_passes": check(
            deploy_checks(steady_30x10, min_requests=10, min_steps=30, require_route_warmup=True),
            evidence=deploy_metrics(steady_30x10) if steady_30x10 else {},
            detail="The longer warmup-separated steady benchmark must pass.",
        ),
        "summary_reports_generated_by_package_tool": check(
            summary_checks(steady_12x4_summary, min_requests=4, min_steps=12)
            and summary_checks(steady_30x10_summary, min_requests=10, min_steps=30),
            evidence={
                "steady_12x4_summary": get_path(steady_12x4_summary, ["target"], {}),
                "steady_30x10_summary": get_path(steady_30x10_summary, ["target"], {}),
            },
            detail="Benchmark summaries must be generated and internally usable.",
        ),
        "docs_record_current_package_migration_state": check(
            "Packaged Benchmark Summary Tool" in goal_doc_text
            and "Packaged Deploy Steady 30x10 Route-Warmup Benchmark" in goal_doc_text
            and "pi05-amd-runtime-completion-audit" in scripts
            and "30x10 route-warmup run passed" in boundary_audit_text,
            evidence={
                "goal_doc_has_summary_tool": "Packaged Benchmark Summary Tool" in goal_doc_text,
                "goal_doc_has_30x10": "Packaged Deploy Steady 30x10 Route-Warmup Benchmark" in goal_doc_text,
                "boundary_audit_has_30x10": "30x10 route-warmup run passed" in boundary_audit_text,
            },
            detail="Goal and boundary docs must reflect the current package migration evidence.",
        ),
        "scope_limits_preserved": check(
            bool(get_path(steady_30x10, ["checks", "quality_not_claimed"]))
            and "runtime/action-loop benchmark" in goal_doc_text.lower()
            and "does not claim task success" in goal_doc_text.lower()
            and "energy" in " ".join(get_path(g403, ["decision", "non_goal_future_work"], [])).lower(),
            evidence={
                "quality_not_claimed": get_path(steady_30x10, ["checks", "quality_not_claimed"]),
                "g403_non_goal_future_work": get_path(g403, ["decision", "non_goal_future_work"], []),
            },
            detail="The migration completion claim must not become task-success, real-robot, or energy overclaim.",
        ),
    }

    failed = [name for name, result in checks.items() if not result["pass"]]
    decision = {
        "package_migration_complete": not failed,
        "thread_goal_can_be_marked_complete": not failed,
        "remaining_required_work": failed,
        "selected_next_step": "no_required_package_migration_step_remaining" if not failed else "fix_failed_completion_checks",
        "non_goal_future_work": [
            "Repeat longer benchmarks only if confidence intervals are needed.",
            "Further action-expert optimization beyond the accepted migration/runtime goal.",
            "Real SO101 hardware entrypoint and safety validation.",
            "Energy or whole-system power measurement.",
        ],
        "claim_scope": (
            "Packaged AMD APU-specialized Pi0.5/SO101 runtime migration, deploy smoke, "
            "build smoke, route-warmup steady benchmarks, and report tooling."
        ),
    }
    return {
        "label": "pi05_amd_runtime_package_migration_completion_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo),
        "paths": inputs["paths"],
        "checks": checks,
        "decision": decision,
        "migration_audit": {
            "package_file_count": get_path(migration, ["package_scan", "package_file_count"]),
            "scanned_file_count": get_path(migration, ["package_scan", "scanned_file_count"]),
            "manifest_artifact_count": get_path(migration, ["manifest_scan", "artifact_count"]),
            "required_artifact_count": get_path(migration, ["manifest_scan", "required_artifact_count"]),
            "optional_artifact_count": get_path(migration, ["manifest_scan", "optional_artifact_count"]),
            "required_script_artifacts": get_path(migration, ["manifest_scan", "required_script_artifacts"]),
        },
        "throughput": {
            "steady_12x4": deploy_metrics(steady_12x4) if steady_12x4 else {},
            "steady_30x10": deploy_metrics(steady_30x10) if steady_30x10 else {},
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["decision"]
    checks = report["checks"]
    migration = report["migration_audit"]
    throughput = report["throughput"]
    t30 = throughput.get("steady_30x10", {})
    failed = decision["remaining_required_work"]

    lines = [
        "# Pi0.5 AMD Runtime Package Migration Completion Audit",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- package_migration_complete: `{decision['package_migration_complete']}`",
        f"- thread_goal_can_be_marked_complete: `{decision['thread_goal_can_be_marked_complete']}`",
        f"- selected_next_step: `{decision['selected_next_step']}`",
        f"- remaining_required_work: `{failed}`",
        "",
        "## Scope",
        "",
        decision["claim_scope"],
        "",
        "## Current Package Boundary",
        "",
        f"- package files: `{migration['package_file_count']}`",
        f"- scanned files: `{migration['scanned_file_count']}`",
        f"- manifest artifacts: `{migration['manifest_artifact_count']}`",
        f"- required artifacts: `{migration['required_artifact_count']}`",
        f"- optional artifacts: `{migration['optional_artifact_count']}`",
        f"- required script artifacts: `{migration['required_script_artifacts']}`",
        "",
        "## Current Throughput Evidence",
        "",
        f"- 30x10 pass: `{t30.get('overall_pass')}`",
        f"- 30x10 route: `{t30.get('executed_route')}`",
        f"- 30x10 model requests/s: `{t30.get('model_requests_per_s')}`",
        f"- 30x10 actions/control steps/s: `{t30.get('actions_per_s')}`",
        f"- 30x10 route mean s: `{t30.get('route_mean_s')}`",
        f"- 30x10 action mean s: `{t30.get('action_mean_s')}`",
        "",
        "## Checks",
        "",
        "| Check | Pass | Detail |",
        "|---|---:|---|",
    ]
    for name, result in checks.items():
        detail = result.get("detail", "")
        lines.append(f"| `{name}` | `{result['pass']}` | {detail} |")
    lines += [
        "",
        "## Non-Goal Future Work",
        "",
    ]
    for item in decision["non_goal_future_work"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root(args)
    report = build_completion_report(root)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = render_markdown(report)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown + "\n", encoding="utf-8")
    if args.pretty:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(markdown)
    return 0 if report["decision"]["package_migration_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
