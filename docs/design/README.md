# Design Docs

This section should explain why the standalone runtime is designed the way it is.

Planned canonical docs:

- `standalone-runtime-justification.md`: how the package design echoes the completed analysis. Current status: populated.
- `runtime-components.md`: source modules, native backends, and runtime boundaries. Current status: populated.
- `naming-and-claim-boundaries.md`: public naming rules and claims that must not be made. Current status: populated.
- `future-hardening.md`: what remains incomplete before this becomes a mature runtime product. Current status: populated.

Important design stance:

- Python is the API/CLI and orchestration layer.
- C++/HIP, PyTorch native ops, and DD/XRT carry performance-critical boundaries.
- The current native slab is a prefix-LM slab, not the complete Gemma action expert.
- The accepted deploy route is `hybrid_npu`; pure-GPU remains a correctness/regression baseline.
