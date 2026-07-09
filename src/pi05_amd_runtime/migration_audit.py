"""Fast migration-boundary audit for the packaged runtime."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any, Sequence

from .artifacts import ArtifactManifest
from .paths import default_repo_root


EXPECTED_LEGACY_SHIMS = {
    "amd_gpu_npu_oneblock_runner.py",
    "build_pi05_amd_runtime_artifacts.py",
    "measure_rocm_smi_power.py",
    "run_amd_gpu_compact_siglip_range_inprocess.py",
    "run_amd_gpu_fp32_oneblock.py",
    "run_amd_gpu_mixed_siglip_range.py",
    "so101_motor_mujoco_adapter.py",
    "so101_mujoco_env.py",
    "so101_pi05_candidate_model_smoke.py",
    "so101_pi05_candidate_processor_smoke.py",
    "so101_pi05_exact_siglip_reference_export.py",
    "so101_pi05_g214_l16_fc2_bridge_runtime.py",
    "so101_pi05_live_hybrid_rollout_smoke.py",
    "so101_pi05_prefix_cache_runtime.py",
    "so101_pi05_warm_hybrid_gpu_compare.py",
    "so101_pi05_warm_multichunk_action_loop.py",
    "so101_pi05_warm_steady_benchmark.py",
    "so101_siglip_warm_runtime.py",
}

ALLOWED_SCRIPT_REFERENCE_FILES = {
    "artifacts.py",
}

ALLOWED_SCRIPT_PATH_HELPER_FILES = {
    "paths.py",
}

FORBIDDEN_TEXT_PATTERNS = [
    re.compile(r"scripts/"),
    re.compile(r"scripts\\."),
    re.compile(r"python\s+scripts/"),
    re.compile(r"subprocess\.(?:run|Popen)\(\s*\[[^\]]*scripts/", re.DOTALL),
]

LEGACY_TOP_LEVEL_PREFIXES = (
    "so101_",
    "run_amd_gpu",
    "so101_siglip",
    "amd_gpu_npu_oneblock_runner",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON to stdout.")
    return parser.parse_args(argv)


def root(args: argparse.Namespace) -> Path:
    return (args.repo_root or default_repo_root()).resolve()


def script_inventory(repo_root: Path) -> dict[str, Any]:
    scripts_dir = repo_root / "scripts"
    scripts = sorted(scripts_dir.glob("*.py"))
    shims = []
    for path in scripts:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "Compatibility shim" in text[:800]:
            shims.append(path.name)
    shim_set = set(shims)
    return {
        "scripts_py_count": len(scripts),
        "legacy_shim_count": len(shims),
        "legacy_shims": shims,
        "historical_probe_script_count": len(scripts) - len(shims),
        "missing_expected_shims": sorted(EXPECTED_LEGACY_SHIMS - shim_set),
        "unexpected_shims": sorted(shim_set - EXPECTED_LEGACY_SHIMS),
    }


def import_violations(path: Path, tree: ast.AST) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name.startswith(LEGACY_TOP_LEVEL_PREFIXES):
                    violations.append(
                        {
                            "path": str(path),
                            "line": node.lineno,
                            "type": "legacy_top_level_import",
                            "detail": name,
                        }
                    )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and module.startswith(LEGACY_TOP_LEVEL_PREFIXES):
                violations.append(
                    {
                        "path": str(path),
                        "line": node.lineno,
                        "type": "legacy_top_level_from_import",
                        "detail": module,
                    }
                )
    return violations


def text_violations(path: Path, text: str) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    name = path.name
    if name not in ALLOWED_SCRIPT_REFERENCE_FILES:
        for pattern in FORBIDDEN_TEXT_PATTERNS:
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                violations.append(
                    {
                        "path": str(path),
                        "line": line,
                        "type": "script_reference",
                        "detail": pattern.pattern,
                    }
                )
    if name not in ALLOWED_SCRIPT_PATH_HELPER_FILES and "ensure_scripts_path(" in text:
        line = text.index("ensure_scripts_path(")
        violations.append(
            {
                "path": str(path),
                "line": text.count("\n", 0, line) + 1,
                "type": "ensure_scripts_path_call",
                "detail": "packaged runtime modules must not inject scripts/ into sys.path",
            }
        )
    return violations


def package_scan(repo_root: Path) -> dict[str, Any]:
    package_dir = repo_root / "src/pi05_amd_runtime"
    files = sorted(package_dir.glob("*.py"))
    violations: list[dict[str, Any]] = []
    for path in files:
        if path.name == "migration_audit.py":
            continue
        text = path.read_text(encoding="utf-8")
        violations.extend(text_violations(path, text))
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            violations.append(
                {
                    "path": str(path),
                    "line": exc.lineno,
                    "type": "syntax_error",
                    "detail": exc.msg,
                }
            )
            continue
        violations.extend(import_violations(path, tree))
    return {
        "package_file_count": len(files),
        "scanned_file_count": len(files) - 1,
        "violations": violations,
        "violation_count": len(violations),
    }


def manifest_scan(repo_root: Path) -> dict[str, Any]:
    manifest = ArtifactManifest(repo_root)
    artifacts = manifest.as_dict()
    script_artifacts = {
        name: status
        for name, status in artifacts.items()
        if "scripts" in Path(str(status["path"])).parts
    }
    required_script_artifacts = sorted(
        name for name, status in script_artifacts.items() if bool(status["required"])
    )
    script_artifact_files = {Path(str(status["path"])).name for status in script_artifacts.values()}
    missing_expected_shim_artifacts = sorted(EXPECTED_LEGACY_SHIMS - script_artifact_files)
    unexpected_script_artifacts = sorted(script_artifact_files - EXPECTED_LEGACY_SHIMS)
    return {
        "artifact_count": len(artifacts),
        "required_artifact_count": sum(1 for status in artifacts.values() if bool(status["required"])),
        "optional_artifact_count": sum(1 for status in artifacts.values() if not bool(status["required"])),
        "script_artifact_count": len(script_artifacts),
        "required_script_artifacts": required_script_artifacts,
        "missing_expected_shim_artifacts": missing_expected_shim_artifacts,
        "unexpected_script_artifacts": unexpected_script_artifacts,
    }


def build_report(repo_root: Path) -> dict[str, Any]:
    inventory = script_inventory(repo_root)
    scan = package_scan(repo_root)
    manifest = manifest_scan(repo_root)
    checks = {
        "expected_legacy_shims_present": not inventory["missing_expected_shims"],
        "expected_legacy_shims_in_manifest": not manifest["missing_expected_shim_artifacts"],
        "no_unexpected_legacy_shims": not inventory["unexpected_shims"],
        "no_unexpected_script_artifacts": not manifest["unexpected_script_artifacts"],
        "no_package_history_script_dependency": scan["violation_count"] == 0,
        "no_required_script_artifacts": not manifest["required_script_artifacts"],
    }
    checks["overall_pass"] = all(checks.values())
    return {
        "repo_root": str(repo_root),
        "scripts": inventory,
        "package_scan": scan,
        "manifest_scan": manifest,
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(root(args))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2 if args.pretty else None, sort_keys=True))
    return 0 if report["checks"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
