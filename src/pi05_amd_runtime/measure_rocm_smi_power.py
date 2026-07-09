#!/usr/bin/env python3
"""Measure rocm-smi GPU package power while running a command."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--stdout-log", default="")
    parser.add_argument("--idle-seconds", type=float, default=3.0)
    parser.add_argument("--sample-interval", type=float, default=0.25)
    parser.add_argument("--rocm-smi", default="rocm-smi")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": len(values),
        "min": float(min(values)),
        "mean": float(statistics.fmean(values)),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": float(max(values)),
    }


def read_rocm_power_w(rocm_smi: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [rocm_smi, "--showpower", "--json"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sample: dict[str, Any] = {
        "timestamp_monotonic_s": time.monotonic(),
        "elapsed_ms": elapsed_ms,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "power_w": None,
        "card": None,
        "field": None,
    }
    if proc.returncode != 0:
        return sample
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        sample["parse_error"] = str(exc)
        return sample
    for card, fields in payload.items():
        if not isinstance(fields, dict):
            continue
        for field, raw in fields.items():
            if "Power" not in field and "power" not in field:
                continue
            try:
                value = float(str(raw).split()[0])
            except (ValueError, IndexError):
                continue
            sample["power_w"] = value
            sample["card"] = card
            sample["field"] = field
            return sample
    sample["payload"] = payload
    return sample


def collect_for_duration(rocm_smi: str, seconds: float, interval: float) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        samples.append(read_rocm_power_w(rocm_smi))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(interval, remaining))
    return samples


def collect_while_process(
    rocm_smi: str,
    cmd: list[str],
    interval: float,
    stdout_log: Path | None,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]], float]:
    stdout_file = None
    try:
        if stdout_log is not None:
            stdout_log.parent.mkdir(parents=True, exist_ok=True)
            stdout_file = stdout_log.open("w", encoding="utf-8")
            stdout_target: Any = stdout_file
        else:
            stdout_target = subprocess.PIPE
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=stdout_target,
            stderr=subprocess.STDOUT,
            text=True,
        )
        samples: list[dict[str, Any]] = []
        while proc.poll() is None:
            samples.append(read_rocm_power_w(rocm_smi))
            time.sleep(interval)
        samples.append(read_rocm_power_w(rocm_smi))
        stdout_text = "" if stdout_log is not None else (proc.stdout.read() if proc.stdout else "")
        completed = subprocess.CompletedProcess(cmd, proc.returncode, stdout_text, None)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return completed, samples, wall_ms
    finally:
        if stdout_file is not None:
            stdout_file.close()


def power_values(samples: list[dict[str, Any]]) -> list[float]:
    return [float(sample["power_w"]) for sample in samples if sample.get("power_w") is not None]


def main() -> None:
    args = parse_args()
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("command is required after --")
    if args.sample_interval <= 0:
        raise SystemExit("--sample-interval must be positive")

    summary_path = Path(args.summary_json)
    stdout_log = Path(args.stdout_log) if args.stdout_log else None
    idle_samples = collect_for_duration(args.rocm_smi, args.idle_seconds, args.sample_interval)
    completed, load_samples, command_wall_ms = collect_while_process(
        args.rocm_smi,
        cmd,
        args.sample_interval,
        stdout_log,
    )
    idle_values = power_values(idle_samples)
    load_values = power_values(load_samples)
    idle_summary = stats(idle_values)
    load_summary = stats(load_values)
    idle_mean = idle_summary["mean"]
    load_mean = load_summary["mean"]
    delta_mean = None if idle_mean is None or load_mean is None else float(load_mean - idle_mean)
    load_energy_j = None
    if load_mean is not None:
        load_energy_j = float(load_mean * (command_wall_ms / 1000.0))
    delta_energy_j = None
    if delta_mean is not None:
        delta_energy_j = float(delta_mean * (command_wall_ms / 1000.0))

    summary = {
        "purpose": "rocm-smi GPU package power sampling around an AMD SigLIP runtime command.",
        "scope": {
            "power_source": "rocm-smi --showpower --json",
            "metric": "Average Graphics Package Power (W) when available",
            "limitations": [
                "This is GPU package power only, not whole-system power.",
                "It does not directly measure NPU, CPU package, DRAM, display, fan, or wall power.",
                "Short single-command runs include setup unless the command itself excludes setup from timing.",
            ],
        },
        "command": cmd,
        "stdout_log": str(stdout_log) if stdout_log is not None else None,
        "returncode": completed.returncode,
        "command_wall_ms": command_wall_ms,
        "sampling": {
            "idle_seconds": args.idle_seconds,
            "sample_interval": args.sample_interval,
            "idle_valid_samples": len(idle_values),
            "load_valid_samples": len(load_values),
            "idle_total_samples": len(idle_samples),
            "load_total_samples": len(load_samples),
        },
        "power_w": {
            "idle": idle_summary,
            "load": load_summary,
            "load_minus_idle_mean": delta_mean,
        },
        "energy_j": {
            "load_mean_times_command_wall": load_energy_j,
            "load_minus_idle_mean_times_command_wall": delta_energy_j,
        },
        "samples": {
            "idle": idle_samples,
            "load": load_samples,
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["returncode", "command_wall_ms", "power_w", "energy_j"]}, indent=2, sort_keys=True))
    print(f"wrote {summary_path}")
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
