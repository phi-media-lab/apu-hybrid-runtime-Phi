"""Build helpers for packaged Pi0.5 AMD runtime artifacts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Sequence

from .paths import default_repo_root


REEXEC_MARKER = "PI05_AMD_RUNTIME_BUILD_REEXECED"


@dataclass(frozen=True)
class NativeBuildConfig:
    repo_root: Path = field(default_factory=default_repo_root)
    rocm_home: Path = Path("/opt/rocm-7.2.1")
    offload_arch: str = "gfx1150"
    smoke: bool = False
    max_jobs: int = 1
    allow_reexec: bool = True

    siglip_source: Path = Path("native/siglip/amd_gpu_siglip_kernels_lib.cpp")
    action_slab_source: Path = Path("native/action_slab/g346_full_slab_backend.cpp")
    dispatcher_source: Path = Path("native/torch_ops/action_slab_dispatcher.cpp")

    siglip_output: Path = Path("build/libamd_siglip_kernels.so")
    action_slab_output: Path = Path(
        "build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/"
        "libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so"
    )
    dispatcher_build_dir: Path = Path("build/g389_dispatcher_native_op_prefix_compile_deploy_integration_preflight")
    dispatcher_extension_name: str = "so101_pi05_g389_dispatcher_full_slab_reuse_g384_ext"
    dispatcher_runner_lib: Path = Path(
        "build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/"
        "libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so"
    )
    dispatcher_weight_manifest: Path = Path(
        "reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/"
        "four_layer_slab_native_weight_export_manifest.json"
    )

    def root_path(self, path: Path) -> Path:
        return path if path.is_absolute() else self.repo_root / path

    @property
    def hipcc(self) -> Path:
        return self.rocm_home / "bin/hipcc"

    @property
    def rocm_lib(self) -> Path:
        return self.rocm_home / "lib"

    def effective_siglip_output(self) -> Path:
        if not self.smoke:
            return self.root_path(self.siglip_output)
        return self.repo_root / "build/runtime_artifact_smoke/siglip/libamd_siglip_kernels_smoke.so"

    def effective_action_slab_output(self) -> Path:
        if not self.smoke:
            return self.root_path(self.action_slab_output)
        return self.repo_root / "build/runtime_artifact_smoke/action_slab/libg346_full_slab_backend_smoke.so"

    def effective_dispatcher_build_dir(self) -> Path:
        if not self.smoke:
            return self.root_path(self.dispatcher_build_dir)
        return self.repo_root / "build/runtime_artifact_smoke/dispatcher"

    def effective_dispatcher_source(self) -> Path:
        if not self.smoke:
            return self.root_path(self.dispatcher_source)
        return self.effective_dispatcher_build_dir() / "action_slab_dispatcher.cpp"

    def effective_dispatcher_extension_name(self) -> str:
        if not self.smoke:
            return self.dispatcher_extension_name
        return "so101_pi05_runtime_builder_dispatcher_smoke_ext"

    def effective_dispatcher_runner_lib(self) -> Path:
        if not self.smoke:
            return self.root_path(self.dispatcher_runner_lib)
        return self.effective_action_slab_output()


def _tail(lines: str, limit: int = 40) -> list[str]:
    return lines.splitlines()[-limit:]


def _run_command(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout_s: float = 900.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
        check=False,
    )
    return {
        "cmd": cmd,
        "cwd": str(cwd),
        "elapsed_s": time.perf_counter() - t0,
        "returncode": proc.returncode,
        "stdout_tail": _tail(proc.stdout),
        "stderr_tail": _tail(proc.stderr),
    }


def rocm_build_env(config: NativeBuildConfig) -> dict[str, str]:
    env = dict(os.environ)
    lib_entries = [str(config.rocm_lib), str(config.rocm_home / "lib64")]
    existing = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
    merged = []
    for entry in [*lib_entries, *existing]:
        if entry and entry not in merged and Path(entry).exists():
            merged.append(entry)
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    env.setdefault("MAX_JOBS", str(config.max_jobs))
    return env


def maybe_reexec_with_rocm_ld_path(config: NativeBuildConfig) -> None:
    env = rocm_build_env(config)
    current = os.environ.get("LD_LIBRARY_PATH", "")
    required = str(config.rocm_lib)
    if os.environ.get(REEXEC_MARKER) == "1" or required in current or not config.rocm_lib.exists():
        os.environ.update(env)
        return
    env[REEXEC_MARKER] = "1"
    module_name = __spec__.name if __spec__ is not None else None
    if module_name:
        argv = [sys.executable, "-m", module_name, *sys.argv[1:]]
    else:
        argv = [sys.executable, *sys.argv]
    os.execve(sys.executable, argv, env)


def _hipcc_shared_cmd(config: NativeBuildConfig, source: Path, output: Path) -> list[str]:
    return [
        str(config.hipcc),
        "-O3",
        "-shared",
        "-fPIC",
        f"--offload-arch={config.offload_arch}",
        str(source),
        "-L" + str(config.rocm_lib),
        "-lhipblas",
        "-o",
        str(output),
    ]


def build_siglip_gpu_kernels(config: NativeBuildConfig) -> dict[str, Any]:
    source = config.root_path(config.siglip_source)
    output = config.effective_siglip_output()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = _run_command(
        _hipcc_shared_cmd(config, source, output),
        cwd=config.repo_root,
        env=rocm_build_env(config),
    )
    result.update(
        {
            "component": "siglip_gpu_kernels",
            "source": str(source),
            "output": str(output),
            "output_exists": output.exists(),
            "output_bytes": output.stat().st_size if output.exists() else None,
            "build_pass": result["returncode"] == 0 and output.exists(),
        }
    )
    return result


def build_action_slab_backend(config: NativeBuildConfig) -> dict[str, Any]:
    source = config.root_path(config.action_slab_source)
    output = config.effective_action_slab_output()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = _run_command(
        _hipcc_shared_cmd(config, source, output),
        cwd=config.repo_root,
        env=rocm_build_env(config),
    )
    result.update(
        {
            "component": "action_slab_backend",
            "source": str(source),
            "output": str(output),
            "output_exists": output.exists(),
            "output_bytes": output.stat().st_size if output.exists() else None,
            "build_pass": result["returncode"] == 0 and output.exists(),
        }
    )
    return result


def rewrite_dispatcher_source(config: NativeBuildConfig) -> dict[str, Any]:
    template = config.root_path(config.dispatcher_source)
    source = config.effective_dispatcher_source()
    source.parent.mkdir(parents=True, exist_ok=True)
    text = template.read_text(encoding="utf-8")
    runner_literal = json.dumps(str(config.effective_dispatcher_runner_lib().resolve()))
    manifest_literal = json.dumps(str(config.root_path(config.dispatcher_weight_manifest).resolve()))
    text = re.sub(
        r'constexpr const char\* kRunnerLibPath = ".*?";',
        f"constexpr const char* kRunnerLibPath = {runner_literal};",
        text,
    )
    text = re.sub(
        r'constexpr const char\* kWeightManifestPath = ".*?";',
        f"constexpr const char* kWeightManifestPath = {manifest_literal};",
        text,
    )
    source.write_text(text, encoding="utf-8")
    return {
        "path": str(source),
        "template": str(template),
        "exists": source.exists(),
        "bytes": source.stat().st_size if source.exists() else None,
        "runner_lib": str(config.effective_dispatcher_runner_lib().resolve()),
        "weight_manifest": str(config.root_path(config.dispatcher_weight_manifest).resolve()),
        "contains_torch_library": "TORCH_LIBRARY(so101_pi05_g384" in text,
        "contains_cuda_impl": "TORCH_LIBRARY_IMPL(so101_pi05_g384, CUDA" in text,
        "contains_meta_impl": "TORCH_LIBRARY_IMPL(so101_pi05_g384, Meta" in text,
        "contains_dlopen": "dlopen(" in text,
    }


def build_action_slab_dispatcher(config: NativeBuildConfig) -> dict[str, Any]:
    if config.allow_reexec:
        maybe_reexec_with_rocm_ld_path(config)
    else:
        os.environ.update(rocm_build_env(config))
    import torch as torch_module  # type: ignore
    from torch.utils.cpp_extension import load  # type: ignore

    source_summary = rewrite_dispatcher_source(config)
    source = Path(str(source_summary["path"]))
    build_dir = config.effective_dispatcher_build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    torch_lib = Path(torch_module.__file__).resolve().parent / "lib"
    os.environ.setdefault("MAX_JOBS", str(config.max_jobs))
    t0 = time.perf_counter()
    try:
        loaded = load(
            name=config.effective_dispatcher_extension_name(),
            sources=[str(source)],
            build_directory=str(build_dir),
            is_python_module=False,
            verbose=False,
            extra_cflags=["-O2"],
            extra_include_paths=[str(config.rocm_home / "include")],
            extra_ldflags=[
                f"-L{torch_lib}",
                f"-Wl,-rpath,{torch_lib}",
                "-lc10_hip",
                "-ltorch_hip",
                "-ldl",
            ],
        )
        build_pass = True
        error = None
    except Exception as exc:  # noqa: BLE001
        loaded = None
        build_pass = False
        error = repr(exc)
    return {
        "component": "action_slab_dispatcher",
        "source": str(source),
        "source_summary": source_summary,
        "build_dir": str(build_dir),
        "extension_name": config.effective_dispatcher_extension_name(),
        "elapsed_s": time.perf_counter() - t0,
        "loaded": str(loaded) if loaded is not None else None,
        "error": error,
        "build_pass": build_pass,
    }


def build_components(config: NativeBuildConfig, components: Sequence[str]) -> dict[str, Any]:
    selected = list(components)
    if "all" in selected:
        selected = ["siglip", "action_slab", "dispatcher"]
    results: dict[str, Any] = {
        "repo_root": str(config.repo_root),
        "smoke": config.smoke,
        "offload_arch": config.offload_arch,
        "components": selected,
        "results": {},
    }
    if "siglip" in selected:
        results["results"]["siglip"] = build_siglip_gpu_kernels(config)
    if "action_slab" in selected:
        results["results"]["action_slab"] = build_action_slab_backend(config)
    if "dispatcher" in selected:
        results["results"]["dispatcher"] = build_action_slab_dispatcher(config)
    results["overall_pass"] = all(bool(item.get("build_pass")) for item in results["results"].values())
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument("--rocm-home", type=Path, default=Path("/opt/rocm-7.2.1"))
    parser.add_argument("--offload-arch", default="gfx1150")
    parser.add_argument("--component", action="append", choices=["all", "siglip", "action_slab", "dispatcher"], default=None)
    parser.add_argument("--smoke", action="store_true", help="Build into build/runtime_artifact_smoke instead of accepted artifact paths.")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = NativeBuildConfig(
        repo_root=args.repo_root.resolve(),
        rocm_home=args.rocm_home,
        offload_arch=args.offload_arch,
        smoke=bool(args.smoke),
    )
    report = build_components(config, args.component or ["all"])
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
