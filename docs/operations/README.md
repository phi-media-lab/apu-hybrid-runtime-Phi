# Operations Docs

This section should describe how to restore, build, validate, and profile the runtime.

Planned canonical docs:

- `asset-restore.md`: how excluded large model weights are restored and verified. Current status: populated.
- `amd-runtime-environment.md`: validated ROCm/PyTorch/XRT/RyzenAI environment. Current status: populated.
- `build-and-smoke.md`: source-tree checks and native build smoke. Current status: populated.
- `profiling.md`: marker-scoped profiling expectations and future profiler commands. Current status: populated.

Operational split:

- Source-only checks should run without large weights.
- Full deploy checks require restored model weights, native build outputs, ROCm PyTorch, and
  RyzenAI/XRT/DD dependencies.
- Profiler artifacts should not be committed unless they are small curated summaries.

Current local-path policy:

- Use `LEROBOT_SRC` when testing against an external LeRobot checkout.
- Use `PI05_AMD_RUNTIME_RUNNER_PYTHON` for the RyzenAI/DD runner Python used by live hybrid smoke.
- Use `PI05_AMD_RUNTIME_RYZENAI_DEPLOYMENT_LIB` when the runner needs a non-system deployment lib.
- Use `PI05_AMD_RUNTIME_XCLBIN` and `PI05_AMD_RUNTIME_DD_BASE_DIR` for DD/XRT bridge runtime assets.
- Keep machine-local absolute paths out of committed source and docs.
