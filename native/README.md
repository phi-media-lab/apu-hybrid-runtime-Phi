# Native Runtime Sources

This directory holds source files that are part of the packaged Pi0.5/SO101 AMD runtime.
Historical probes and reports remain in `scripts/` and `reports/`, but deploy defaults should point here.

- `action_slab/`: historically named HIP/hipBLAS prefix-LM slab backend for
  `paligemma.model.language_model.layers[0:4]`.
- `siglip/`: HIP/hipBLAS SigLIP GPU kernel backend.
- `torch_ops/`: PyTorch native-op dispatchers that bridge Python/Torch to native backends.
