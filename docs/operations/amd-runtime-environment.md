# AMD Runtime Environment

The package targets the local AMD APU environment used to produce the included benchmark reports.
Other machines may work, but they should be treated as new ports until their own build and deploy
evidence exists.

## Validated Local Stack

The canonical packaged benchmark records:

| Component | Value |
|---|---|
| host | `amd` |
| GPU device string | `AMD Radeon Graphics` |
| ROCm agent target | `gfx1150` |
| PyTorch | `2.9.1+rocm7.2.1.gitff65f5bc` |
| HIP | `7.2.53211-e1a6bc5663` |
| MuJoCo | `3.7.0` |
| accepted route | `hybrid_npu` |

The native build default is:

```bash
--offload-arch gfx1150
```

## Required Runtime Families

Full deploy requires:

- ROCm/HIP with `hipcc` and runtime libraries;
- ROCm-enabled PyTorch, not CPU-only PyTorch;
- XRT runtime libraries;
- RyzenAI/DD deployment libraries;
- MuJoCo with EGL rendering;
- restored model weights from `docs/operations/asset-restore.md`;
- native build outputs from `docs/operations/build-and-smoke.md`.

## Wrapper Environment Handling

`pi05-amd-runtime-deploy` accepts:

```bash
--rocm-home /opt/rocm-7.2.1
--xrt-home /opt/xilinx/xrt
--ryzenai-home <ryzenai-venv-root>
```

The wrapper merges existing `LD_LIBRARY_PATH` with discovered ROCm, XRT, and RyzenAI libraries. It
may re-exec itself once so the dynamic linker sees the required libraries before importing runtime
components.

## Optional Environment Variables

Some lower-level modules use environment variables to avoid hardcoded machine-local paths:

| Variable | Meaning |
|---|---|
| `LEROBOT_SRC` | external LeRobot checkout for processor/model experiments |
| `PI05_AMD_RUNTIME_RUNNER_PYTHON` | Python executable for the RyzenAI/DD runner used by live hybrid smoke |
| `PI05_AMD_RUNTIME_RYZENAI_DEPLOYMENT_LIB` | non-system RyzenAI deployment library path for live hybrid smoke |
| `PI05_AMD_RUNTIME_XCLBIN` | XCLBIN path for DD/XRT bridge runtime experiments |
| `PI05_AMD_RUNTIME_DD_BASE_DIR` | RyzenAI dynamic-dispatch base directory for bridge runtime experiments |
| `XILINX_XRT` | XRT installation root |
| `MUJOCO_GL` | rendering backend; package defaults to `egl` where set by runtime modules |

Do not commit machine-local absolute paths into source or docs. Use CLI flags or environment
variables instead.

## Quick Diagnostics

Useful diagnostics before full deploy:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.hip)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda/hip device")
PY
```

```bash
python -m compileall -q src
pi05-amd-runtime-build --smoke --json-out reports/pi05_amd_runtime_build_smoke_latest.json
pi05-amd-runtime-deploy --mode deploy --dry-run
```

## Porting Notes

For a different AMD target:

- keep `gfx1150` claims scoped to this local APU;
- use explicit `--offload-arch` for other GPUs;
- generate new build smoke and deploy evidence;
- do not reuse throughput claims from this repo for a different ROCm/PyTorch/XRT/RyzenAI stack;
- keep NPU claims tied to the DD/XRT evidence produced on that target.
