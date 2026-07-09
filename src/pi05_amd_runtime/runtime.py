"""Packaged Python facade over the validated Pi0.5/SO101 warm runtime."""

from __future__ import annotations

from contextlib import contextmanager
import sys
from types import ModuleType
from typing import Any, Iterator

from .artifacts import ArtifactManifest
from .config import RuntimeConfig


def _load_warm_loop(config: RuntimeConfig) -> ModuleType:
    try:
        from . import warm_multichunk_action_loop as warm_loop
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "failed to import the packaged warm-loop runtime. Run from the project runtime environment "
            "(for example .venv-rocm721-gfx1150) or install the missing runtime dependency."
        ) from exc

    return warm_loop


@contextmanager
def _temporary_argv(program: str, argv: list[str]) -> Iterator[None]:
    old_argv = sys.argv[:]
    sys.argv = [program, *argv]
    try:
        yield
    finally:
        sys.argv = old_argv


class Pi05So101Runtime:
    """High-level facade for the accepted AMD APU-specialized runtime.

    This class is deliberately thin: it keeps the already-validated warm-loop
    implementation as the source of truth while giving callers a stable
    importable API.
    """

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig.deploy_default()
        self.artifacts = ArtifactManifest(self.config.repo_root)

    def validate_artifacts(self) -> dict[str, dict[str, object]]:
        self.artifacts.assert_ready()
        return self.artifacts.as_dict()

    def parse_warm_loop_args(self) -> Any:
        warm_loop = _load_warm_loop(self.config)
        argv = self.config.warm_loop_argv()
        with _temporary_argv("pi05-amd-runtime", argv):
            return warm_loop.parse_args()

    def run_rollout(self) -> dict[str, Any]:
        self.validate_artifacts()
        warm_loop = _load_warm_loop(self.config)
        args = self.parse_warm_loop_args()
        return warm_loop.run_rollout(args)

    def run_report(self) -> None:
        self.validate_artifacts()
        warm_loop = _load_warm_loop(self.config)
        argv = self.config.warm_loop_argv()
        with _temporary_argv("pi05-amd-runtime", argv):
            warm_loop.main()


def run_deploy_rollout(config: RuntimeConfig | None = None) -> dict[str, Any]:
    return Pi05So101Runtime(config or RuntimeConfig.deploy_default()).run_rollout()
