"""CLI entrypoint for the packaged runtime wrapper."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from .artifacts import ArtifactManifest
from .config import RuntimeConfig
from .runtime import Pi05So101Runtime


RUNTIME_REEXEC_MARKER = "PI05_AMD_RUNTIME_DEPLOY_REEXEC"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--mode", choices=["deploy", "verify"], default="deploy")
    parser.add_argument("--control-steps", type=int, default=9)
    parser.add_argument("--sim-steps-per-control", type=int, default=17)
    parser.add_argument("--n-action-steps", type=int, default=3)
    parser.add_argument("--min-model-requests", type=int, default=3)
    parser.add_argument(
        "--route-warmup-requests",
        type=int,
        default=0,
        help="Run this many hybrid/NPU action requests before measured rollout timing.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--rocm-home", type=Path, default=Path("/opt/rocm-7.2.1"))
    parser.add_argument("--ryzenai-home", type=Path, default=Path.home() / "ryzen_ai-1.7.1/venv-official")
    parser.add_argument("--xrt-home", type=Path, default=Path("/opt/xilinx/xrt"))
    parser.add_argument("--dry-run", action="store_true", help="Print resolved argv and artifact status without running inference.")
    parser.add_argument(
        "passthrough",
        nargs=argparse.REMAINDER,
        help="Additional arguments passed to the packaged warm-loop runtime after '--'.",
    )
    return parser.parse_args(argv)


def runtime_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    entries = [
        args.rocm_home / "lib",
        args.rocm_home / "lib64",
        args.xrt_home / "lib",
        args.ryzenai_home / "deployment/lib",
        args.ryzenai_home / "lib/python3.12/site-packages/onnxruntime/capi",
        args.ryzenai_home / "lib/python3.12/site-packages/voe/lib",
    ]
    existing = [Path(part) for part in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if part]
    merged: list[str] = []
    for entry in [*entries, *existing]:
        if entry.exists():
            entry_str = str(entry)
            if entry_str not in merged:
                merged.append(entry_str)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
    env.setdefault("XILINX_XRT", str(args.xrt_home))
    return env


def maybe_reexec_with_runtime_env(args: argparse.Namespace) -> None:
    env = runtime_env(args)
    required = [
        args.rocm_home / "lib",
        args.xrt_home / "lib",
        args.ryzenai_home / "deployment/lib",
    ]
    current_entries = set(os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep))
    missing = [str(entry) for entry in required if entry.exists() and str(entry) not in current_entries]
    if os.environ.get(RUNTIME_REEXEC_MARKER) == "1" or not missing:
        os.environ.update(env)
        return
    env[RUNTIME_REEXEC_MARKER] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def build_config(args: argparse.Namespace) -> RuntimeConfig:
    passthrough = tuple(token for token in args.passthrough if token != "--")
    root = args.repo_root.resolve() if args.repo_root is not None else RuntimeConfig.deploy_default().repo_root
    factory = RuntimeConfig.deploy_default if args.mode == "deploy" else RuntimeConfig.verify_default
    return factory(
        repo_root=root,
        control_steps=args.control_steps,
        sim_steps_per_control=args.sim_steps_per_control,
        n_action_steps=args.n_action_steps,
        min_model_requests=args.min_model_requests,
        route_warmup_requests=args.route_warmup_requests,
        json_out=args.json_out,
        md_out=args.md_out,
        extra_args=passthrough,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config(args)
    runtime = Pi05So101Runtime(config)
    if args.dry_run:
        manifest = ArtifactManifest(config.repo_root)
        print(
            json.dumps(
                {
                    "repo_root": str(config.repo_root),
                    "warm_loop_argv": config.warm_loop_argv(),
                    "artifacts": manifest.as_dict(),
                    "missing_required": [status.name for status in manifest.missing_required()],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if not manifest.missing_required() else 1
    maybe_reexec_with_runtime_env(args)
    runtime.run_report()
    return 0
