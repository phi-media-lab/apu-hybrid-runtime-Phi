"""Summarize packaged Pi0.5/SO101 deploy benchmark reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_json", type=Path)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--title", default="Pi0.5/SO101 Packaged Deploy Benchmark Summary")
    parser.add_argument("--print-json", action="store_true")
    return parser.parse_args(argv)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def get_path(data: Any, path: Sequence[str], default: Any = None) -> Any:
    current = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def stat_mean(report: dict[str, Any], key: str) -> float | None:
    return get_path(report, ["rollout_result", "rollout", "chunk_timing_summary", key, "mean"])


def stat_p50(report: dict[str, Any], key: str) -> float | None:
    return get_path(report, ["rollout_result", "rollout", "chunk_timing_summary", key, "p50"])


def fmt(value: Any, digits: int = 9) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def chunk_values(report: dict[str, Any], timing_key: str) -> list[float]:
    chunks = get_path(report, ["rollout_result", "rollout", "chunks"], []) or []
    out = []
    for chunk in chunks:
        value = get_path(chunk, ["timing", timing_key])
        if value is not None:
            out.append(float(value))
    return out


def side_branch_summary(report: dict[str, Any]) -> dict[str, bool]:
    summary = get_path(report, ["rollout_result", "rollout", "side_branch_summary"], {}) or {}
    return {key: bool(value.get("any_true")) for key, value in summary.items() if isinstance(value, dict)}


def derived_metrics(report: dict[str, Any]) -> dict[str, Any]:
    rollout = get_path(report, ["rollout_result", "rollout"], {}) or {}
    runtime = report.get("runtime", {})
    checks = report.get("checks", {})
    route_warmup = get_path(report, ["rollout_result", "route_warmup"], {}) or {}
    dispatcher = get_path(report, ["rollout_result", "action_runtime_candidate", "dispatcher_wrapper"], {}) or {}
    power = rollout.get("power", {}) or {}
    copy_summary = rollout.get("copy_accounting_summary", {}) or {}

    model_requests = int(rollout.get("model_request_count") or 0)
    control_steps = int(rollout.get("control_steps") or 0)
    n_action_steps = int(rollout.get("n_action_steps_enqueued_per_request") or 0)
    elapsed = float(rollout.get("rollout_elapsed_s") or 0.0)
    nominal_hz = float(rollout.get("fixed_control_hz") or 0.0)
    actions = model_requests * n_action_steps
    control_hz_wall = control_steps / elapsed if elapsed > 0 else None
    model_requests_per_s = model_requests / elapsed if elapsed > 0 else None
    actions_per_s = actions / elapsed if elapsed > 0 else None
    nominal_ratio = (control_hz_wall / nominal_hz) if control_hz_wall is not None and nominal_hz > 0 else None
    total_mib = copy_summary.get("total_mib")
    copy_mib_per_request = (float(total_mib) / model_requests) if total_mib is not None and model_requests > 0 else None

    return {
        "generated_at_utc": report.get("generated_at_utc"),
        "host": report.get("host"),
        "overall_pass": bool(checks.get("overall_pass")),
        "route_warmup_recorded": checks.get("route_warmup_recorded"),
        "route_warmup_completed_if_requested": checks.get("route_warmup_completed_if_requested"),
        "route_warmup_excluded_from_rollout_timing": checks.get("route_warmup_excluded_from_rollout_timing"),
        "device": runtime.get("torch_device_0"),
        "torch_version": runtime.get("torch_version"),
        "torch_version_hip": runtime.get("torch_version_hip"),
        "mujoco_version": runtime.get("mujoco_version"),
        "measurement_mode": rollout.get("measurement_mode"),
        "executed_route": rollout.get("executed_route"),
        "side_branches_any": side_branch_summary(report),
        "control_steps": control_steps,
        "model_request_count": model_requests,
        "n_action_steps_enqueued_per_request": n_action_steps,
        "actions_enqueued": actions,
        "starvation_count": int(rollout.get("starvation_count") or 0),
        "queue_len_final": int(rollout.get("queue_len_final") or 0),
        "rollout_elapsed_s": elapsed,
        "model_requests_per_s": model_requests_per_s,
        "actions_per_s": actions_per_s,
        "control_steps_per_s": control_hz_wall,
        "nominal_fixed_control_hz": nominal_hz,
        "wall_vs_nominal_ratio": nominal_ratio,
        "request_wall_mean_s": get_path(rollout, ["request_wall_s", "mean"]),
        "chunk_total_mean_s": stat_mean(report, "chunk_total_s"),
        "chunk_total_p50_s": stat_p50(report, "chunk_total_s"),
        "route_mean_s": stat_mean(report, "route_s"),
        "action_mean_s": stat_mean(report, "action_s"),
        "route_values_s": chunk_values(report, "route_s"),
        "chunk_total_values_s": chunk_values(report, "chunk_total_s"),
        "route_warmup": {
            "requested": int(route_warmup.get("requested") or 0),
            "completed": int(route_warmup.get("completed") or 0),
            "excluded_from_rollout_timing": bool(route_warmup.get("excluded_from_rollout_timing")),
            "wall_s": route_warmup.get("wall_s"),
            "request_wall_mean_s": get_path(route_warmup, ["request_wall_s", "mean"]),
            "chunk_total_mean_s": get_path(route_warmup, ["chunk_timing_summary", "chunk_total_s", "mean"]),
            "route_mean_s": get_path(route_warmup, ["chunk_timing_summary", "route_s", "mean"]),
            "action_mean_s": get_path(route_warmup, ["chunk_timing_summary", "action_s", "mean"]),
        },
        "dispatcher": {
            "measured_slab_calls": dispatcher.get("measured_dispatcher_slab_call_count"),
            "measured_mean_ms": get_path(dispatcher, ["timing_ms", "measured", "mean"]),
            "prewarm_mean_ms": get_path(dispatcher, ["timing_ms", "prewarm", "mean"]),
        },
        "copy_accounting": {
            "entry_count": copy_summary.get("entry_count"),
            "copy_count": copy_summary.get("copy_count"),
            "total_mib": total_mib,
            "mib_per_model_request": copy_mib_per_request,
        },
        "power": {
            "valid_samples": power.get("valid_samples"),
            "mean_w": get_path(power, ["power_w", "mean"]),
            "min_w": get_path(power, ["power_w", "min"]),
            "p50_w": get_path(power, ["power_w", "p50"]),
            "p95_w": get_path(power, ["power_w", "p95"]),
            "max_w": get_path(power, ["power_w", "max"]),
            "power_source": get_path(power, ["scope", "power_source"]),
        },
    }


def build_summary(report: dict[str, Any], *, baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    target_metrics = derived_metrics(report)
    baseline_metrics = derived_metrics(baseline) if baseline is not None else None
    comparison = None
    if baseline_metrics is not None:
        comparison = {}
        for key in [
            "rollout_elapsed_s",
            "model_requests_per_s",
            "actions_per_s",
            "chunk_total_mean_s",
            "route_mean_s",
            "action_mean_s",
        ]:
            before = baseline_metrics.get(key)
            after = target_metrics.get(key)
            delta = (after - before) if isinstance(before, (int, float)) and isinstance(after, (int, float)) else None
            comparison[key] = {"baseline": before, "target": after, "delta": delta}
    return {
        "target": target_metrics,
        "baseline": baseline_metrics,
        "comparison": comparison,
    }


def bool_phrase(value: Any) -> str:
    return "true" if bool(value) else "false"


def format_values(values: list[float]) -> str:
    return ", ".join(f"{value:.6f}" for value in values)


def render_markdown(
    summary: dict[str, Any],
    *,
    title: str,
    report_json: Path,
    baseline_json: Path | None = None,
) -> str:
    target = summary["target"]
    baseline = summary.get("baseline")
    comparison = summary.get("comparison")
    route_warmup = target["route_warmup"]
    dispatcher = target["dispatcher"]
    copy_summary = target["copy_accounting"]
    power = target["power"]
    side_any = target["side_branches_any"]
    side_executed = [key for key, value in side_any.items() if value]

    lines = [
        f"# {title}",
        "",
        "Generated from:",
        "",
        f"- target JSON: `{report_json}`",
    ]
    if baseline_json is not None:
        lines.append(f"- baseline JSON: `{baseline_json}`")
    lines += [
        "",
        "## Result",
        "",
        f"- `overall_pass={bool_phrase(target['overall_pass'])}`",
        f"- host: `{target['host']}`",
        f"- device: `{target['device']}`",
        f"- PyTorch: `{target['torch_version']}`",
        f"- HIP: `{target['torch_version_hip']}`",
        f"- MuJoCo: `{target['mujoco_version']}`",
        f"- measurement mode: `{target['measurement_mode']}`",
        f"- executed route: `{target['executed_route']}`",
        f"- side branches executed: `{side_executed}`",
        f"- measured model requests: `{target['model_request_count']}`",
        f"- measured actions/control steps: `{target['actions_enqueued']}`",
        f"- starvation count: `{target['starvation_count']}`",
        f"- queue final length: `{target['queue_len_final']}`",
        "",
        "## Route Warmup",
        "",
        f"- requested/completed: `{route_warmup['requested']} / {route_warmup['completed']}`",
        f"- excluded from rollout timing: `{bool_phrase(route_warmup['excluded_from_rollout_timing'])}`",
        f"- warmup wall: `{fmt(route_warmup['wall_s'])} s`",
        f"- warmup chunk total: `{fmt(route_warmup['chunk_total_mean_s'])} s`",
        f"- warmup route: `{fmt(route_warmup['route_mean_s'])} s`",
        f"- warmup action: `{fmt(route_warmup['action_mean_s'])} s`",
        "",
        "## Measured Rollout",
        "",
        f"- rollout elapsed: `{fmt(target['rollout_elapsed_s'])} s`",
        f"- model requests/s: `{fmt(target['model_requests_per_s'])}`",
        f"- actions/control steps/s: `{fmt(target['actions_per_s'])}`",
        f"- nominal fixed control rate: `{fmt(target['nominal_fixed_control_hz'])} Hz`",
        f"- actual wall-clock control rate / nominal: `{fmt(target['wall_vs_nominal_ratio'])}`",
        f"- request wall mean: `{fmt(target['request_wall_mean_s'])} s`",
        f"- chunk total mean: `{fmt(target['chunk_total_mean_s'])} s`",
        f"- chunk total p50: `{fmt(target['chunk_total_p50_s'])} s`",
        f"- route mean: `{fmt(target['route_mean_s'])} s`",
        f"- action mean: `{fmt(target['action_mean_s'])} s`",
        "",
        "Per-request measured route timings:",
        "",
        f"- `{format_values(target['route_values_s'])} s`",
        "",
        "Per-request measured chunk totals:",
        "",
        f"- `{format_values(target['chunk_total_values_s'])} s`",
        "",
        "## Dispatcher",
        "",
        f"- measured slab calls: `{dispatcher['measured_slab_calls']}`",
        f"- measured mean: `{fmt(dispatcher['measured_mean_ms'], digits=6)} ms`",
        f"- prewarm mean: `{fmt(dispatcher['prewarm_mean_ms'], digits=6)} ms`",
    ]
    if baseline is not None and comparison is not None:
        lines += [
            "",
            "## Baseline Comparison",
            "",
            "| Metric | baseline | target | delta |",
            "|---|---:|---:|---:|",
        ]
        labels = {
            "rollout_elapsed_s": "rollout elapsed s",
            "model_requests_per_s": "model requests/s",
            "actions_per_s": "actions/control steps/s",
            "chunk_total_mean_s": "chunk total mean s",
            "route_mean_s": "route mean s",
            "action_mean_s": "action mean s",
        }
        for key, label in labels.items():
            row = comparison[key]
            lines.append(
                f"| {label} | `{fmt(row['baseline'])}` | `{fmt(row['target'])}` | `{fmt(row['delta'])}` |"
            )
        lines += [
            "",
            "Baseline route timings:",
            "",
            f"- `{format_values(baseline['route_values_s'])} s`",
            "",
            "Target route timings:",
            "",
            f"- `{format_values(target['route_values_s'])} s`",
        ]
    lines += [
        "",
        "## Copy Accounting",
        "",
        f"- entry count: `{copy_summary['entry_count']}`",
        f"- copy count: `{copy_summary['copy_count']}`",
        f"- total: `{fmt(copy_summary['total_mib'], digits=6)} MiB`",
        f"- per measured model request: `{fmt(copy_summary['mib_per_model_request'], digits=6)} MiB`",
        "",
        "This is instrumented logical boundary accounting, not a whole-system memory traffic counter.",
        "",
        "## Power Scope",
        "",
        f"- valid samples: `{power['valid_samples']}`",
        f"- GPU package proxy mean: `{fmt(power['mean_w'], digits=6)} W`",
        (
            "- min / p50 / p95 / max: "
            f"`{fmt(power['min_w'], digits=6)} / {fmt(power['p50_w'], digits=6)} / "
            f"{fmt(power['p95_w'], digits=6)} / {fmt(power['max_w'], digits=6)} W`"
        ),
        f"- source: `{power['power_source']}`",
        "",
        "This does not directly measure NPU, CPU package, DRAM, wall, or whole-system power.",
        "",
        "## Interpretation",
        "",
    ]
    if route_warmup["requested"] > 0:
        lines += [
            "- First-route warmup is explicit and excluded from measured rollout.",
            "- The measured rollout no longer needs a post-hoc drop-first correction for the route path.",
        ]
    lines += [
        f"- Current measured packaged deploy-loop throughput: `{fmt(target['model_requests_per_s'], digits=3)}` model requests/s, or `{fmt(target['actions_per_s'], digits=3)}` actions/control steps/s.",
        "- This is a runtime/action-loop benchmark only; it does not claim task success or policy-quality convergence.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = read_json(args.report_json)
    baseline = read_json(args.baseline_json) if args.baseline_json is not None else None
    summary = build_summary(report, baseline=baseline)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = render_markdown(
        summary,
        title=args.title,
        report_json=args.report_json,
        baseline_json=args.baseline_json,
    )
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown + "\n", encoding="utf-8")
    if args.print_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(markdown)
    return 0 if summary["target"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
