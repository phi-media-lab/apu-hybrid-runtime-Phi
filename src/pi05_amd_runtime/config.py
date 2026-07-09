"""Configuration for the packaged runtime wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

from .paths import default_repo_root


MeasurementMode = Literal["deploy", "verify"]


@dataclass(frozen=True)
class RuntimeConfig:
    """CLI-compatible configuration for the accepted warm-loop runtime.

    By default this intentionally emits a bare deploy command shape:
    ``--measurement-mode deploy`` plus loop/output options. The underlying
    validated script resolves that to the accepted dispatcher native-op plus
    prefix-compile profile.
    """

    repo_root: Path = field(default_factory=default_repo_root)
    measurement_mode: MeasurementMode = "deploy"
    device: str = "cuda"
    control_steps: int = 9
    sim_steps_per_control: int = 17
    n_action_steps: int = 3
    min_model_requests: int = 3
    route_warmup_requests: int = 0
    render_width: int = 640
    render_height: int = 480
    seed: int = 125
    noise: Literal["zeros", "random"] = "zeros"
    noise_seed: int = 116000
    json_out: Path | None = None
    md_out: Path | None = None
    extra_args: tuple[str, ...] = ()

    @classmethod
    def deploy_default(cls, **overrides: object) -> "RuntimeConfig":
        return cls(measurement_mode="deploy", **overrides)

    @classmethod
    def verify_default(cls, **overrides: object) -> "RuntimeConfig":
        return cls(measurement_mode="verify", **overrides)

    def warm_loop_argv(self) -> list[str]:
        argv = [
            "--measurement-mode",
            self.measurement_mode,
            "--device",
            self.device,
            "--control-steps",
            str(self.control_steps),
            "--sim-steps-per-control",
            str(self.sim_steps_per_control),
            "--n-action-steps",
            str(self.n_action_steps),
            "--min-model-requests",
            str(self.min_model_requests),
            "--route-warmup-requests",
            str(self.route_warmup_requests),
            "--render-width",
            str(self.render_width),
            "--render-height",
            str(self.render_height),
            "--seed",
            str(self.seed),
            "--noise",
            self.noise,
            "--noise-seed",
            str(self.noise_seed),
        ]
        if self.json_out is not None:
            argv.extend(["--json-out", str(self.json_out)])
        if self.md_out is not None:
            argv.extend(["--md-out", str(self.md_out)])
        argv.extend(self.extra_args)
        return argv

    def with_extra_args(self, args: Sequence[str]) -> "RuntimeConfig":
        return RuntimeConfig(
            repo_root=self.repo_root,
            measurement_mode=self.measurement_mode,
            device=self.device,
            control_steps=self.control_steps,
            sim_steps_per_control=self.sim_steps_per_control,
            n_action_steps=self.n_action_steps,
            min_model_requests=self.min_model_requests,
            route_warmup_requests=self.route_warmup_requests,
            render_width=self.render_width,
            render_height=self.render_height,
            seed=self.seed,
            noise=self.noise,
            noise_seed=self.noise_seed,
            json_out=self.json_out,
            md_out=self.md_out,
            extra_args=tuple(self.extra_args) + tuple(args),
        )
