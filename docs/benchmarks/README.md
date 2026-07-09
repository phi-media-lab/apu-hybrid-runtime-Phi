# Benchmark Docs

This section should explain measured runtime behavior and comparison rules.

Planned canonical docs:

- `deploy-throughput.md`: packaged deploy `30x10` route-warmup throughput. Current status: populated.
- `pure-gpu-comparison-policy.md`: what can and cannot be compared apple-to-apple today. Current status: populated.
- `profiling-and-roofline-methodology.md`: how to interpret roofline, rocprof, and copy accounting. Current status: populated.

Current headline result:

- Packaged steady `30x10` throughput: `0.659719047` model requests/s.
- Packaged steady `30x10` control/action throughput: `1.979157140` actions/control steps/s.
- Accepted deploy route: `hybrid_npu`.

Comparison boundary:

- Hybrid vs pure-GPU correctness is verified through zero-drift gates.
- Hybrid route has route-level NPU latency evidence.
- Same-protocol full-deploy hybrid-vs-pure-GPU throughput has not yet been measured and should not
  be claimed.
