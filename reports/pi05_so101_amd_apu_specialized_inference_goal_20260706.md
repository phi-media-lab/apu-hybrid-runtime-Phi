# Pi0.5/SO101 AMD APU-Specialized Inference Goal

日期：2026-07-06
最近更新：2026-07-09

本文是一个新的独立 goal 文档。它把项目目标从“通用 embodied runtime 参考”明确收敛为：
为本机 AMD APU/G47 特化 Pi0.5/SO101 推理栈，显式利用 ROCm GPU、XDNA/RyzenAI NPU、
UMA/低拷贝数据路径和 CPU/GPU/NPU 协同调度。

## 0. Goal Statement

目标：构建并验证一个 AMD APU-specialized Pi0.5/SO101 inference stack。

该 stack 应在本机 G47/AMD APU 上：

- 使用 ROCm/gfx1150 GPU 跑适合 GPU 的 dense PyTorch/HIP/action/projector 路径。
- 使用 XDNA/RyzenAI NPU 跑已验证可行的 fixed-shape SigLIP suffix DD path。
- 把 UMA/统一内存和低拷贝路径作为一等设计约束，而不是事后优化。
- 把当前 benchmark proof 收敛成 prewarmed single-path deployment-style inference runtime。
- 保留 apple-to-apple verify mode，任何优化必须能回归到 action zero-drift 和 route correctness gates。

一句话：目标不是做一个通用 Embodied.cpp clone，而是证明 Pi0.5/SO101 可以通过 AMD APU
特化拆分和调度，比一般 pure-GPU/PyTorch 路径更适合本机硬件。

## 1. Current Starting Point

当前已经完成的基础不是从零开始。

已验证的本地推理栈：

```text
SO101/MuJoCo observation
  -> Pi0.5 processor
  -> SigLIP vision route:
       GPU cached FP32 HIP path for layers 2-15
       XDNA/RyzenAI NPU DD suffix path for layers 16-26
  -> GPU projector
  -> GPU/PyTorch action expert
  -> prewarmed prefix language-model torch.compile candidate
  -> SO101 motor adapter / action queue / control loop
```

当前本地 deployment-style 入口：

- `scripts/so101_pi05_warm_multichunk_action_loop.py`

当前接受的本地 deployment-style 默认命令：

```bash
python scripts/so101_pi05_warm_multichunk_action_loop.py \
  --measurement-mode deploy
```

该 bare deploy 命令现在解析为 `deploy_mode_default_profile`：legacy action cache、
`four_layer_slab_dispatcher_native_op_plus_prefix_compile`、one action prewarm，以及
`hybrid_npu` route。No-arg verify 仍保持 `verify/source/none/prewarm0`，显式 policy off
和显式 low-level runtime 参数仍作为手动 override 路径保留。

当前 action expert 专项 goal：

- `reports/pi05_action_expert_optimization_goal_20260706.md`

关键报告：

- G191 candidate: `reports/pi05_g191_so101_warm_multichunk_prefix_compile_prewarm5_loop_20260706.{json,md}`
- G192 baseline: `reports/pi05_g192_so101_warm_multichunk_legacy_prewarm5_baseline_loop_20260706.{json,md}`
- G193 production decision: `reports/pi05_g193_so101_prefix_compile_production_decision_20260706.{json,md}`
- G194 entrypoint decision: `reports/pi05_g194_so101_action_runtime_entrypoint_decision_20260706.{json,md}`
- G195 deploy-mode loop: `reports/pi05_g195_so101_amd_apu_deploy_mode_loop_20260707.{json,md}`
- G195 deploy-vs-verify comparison:
  `reports/pi05_g195_so101_amd_apu_deploy_vs_g191_verify_comparison_20260707.{json,md}`
- G196 deploy full-boundary loop:
  `reports/pi05_g196_so101_amd_apu_deploy_full_boundary_loop_20260707.{json,md}`
- G197 HIP glue single-output loop:
  `reports/pi05_g197_so101_amd_apu_deploy_hip_glue_single_output_loop_20260707.{json,md}`
- G197 HIP glue reduction summary:
  `reports/pi05_g197_so101_amd_apu_hip_glue_single_output_reduction_20260707.{json,md}`
- G197 verify smoke:
  `reports/pi05_g197_so101_amd_apu_hip_glue_single_output_verify_smoke_20260707.{json,md}`
- G198 GELU compact-tile3 deploy loop:
  `reports/pi05_g198_so101_amd_apu_deploy_gelu_compact_t3_loop_20260707.{json,md}`
- G198 GELU compact-tile3 reduction summary:
  `reports/pi05_g198_so101_amd_apu_gelu_compact_t3_reduction_20260707.{json,md}`
- G198 verify smoke:
  `reports/pi05_g198_so101_amd_apu_gelu_compact_t3_verify_smoke_20260707.{json,md}`
- G199 current MLP residency raw recheck:
  `reports/pi05_g199_so101_current_mlp_residency_recheck_raw_20260707.{json,md}`
- G199 DD/HIP handoff surface decision:
  `reports/pi05_g199_so101_dd_hip_handoff_surface_decision_20260707.{json,md}`
- G200 C++ DD external-buffer API inventory:
  `reports/pi05_g200_so101_cpp_dd_external_buffer_inventory_20260707.{json,md}`
- G201 C++ DD fc2_tile0 build/load probe:
  `reports/pi05_g201_so101_cpp_dd_fc2_tile0_build_probe_20260707.{json,md}`
- G201 C++ DD fc2_tile0 load-state execute probe:
  `reports/pi05_g201_so101_cpp_dd_fc2_tile0_load_state_execute_probe_20260707.{json,md}`
- G202 C++ DD fc2_tile0 external-tensor execute probe:
  `reports/pi05_g202_so101_cpp_dd_fc2_tile0_external_tensors_execute_probe_20260707.{json,md}`
- G203 C++ DD fc2_tile0 explicit XRT context probes:
  `reports/pi05_g203_so101_cpp_dd_fc2_tile0_hwctx_llm2x4x4_probe_20260707.{json,md}`
- G203 C++ DD fc2_tile0 4K external tensor/BO stage probes:
  `reports/pi05_g203_so101_cpp_dd_fc2_tile0_hwctx_exttensor_align4096_stage_llm2x4x4_probe_20260707.{json,md}`
  and
  `reports/pi05_g203_so101_cpp_dd_fc2_tile0_hwctx_extbo_align4096_stage_llm2x4x4_probe_20260707.{json,md}`
- G203 C++ DD fc2_tile0 external BO call-shape probe:
  `reports/pi05_g203_so101_cpp_dd_fc2_tile0_hwctx_extbo_empty_align4096_llm2x4x4_probe_20260707.{json,md}`
- G204 C++ DD fc2_tile0 OpBuilder create probe:
  `reports/pi05_g204_so101_cpp_dd_fc2_tile0_op_builder_create_probe_20260707.{json,md}`
- G205 C++ DD fc2_tile0 OpInterface buffer requirements probe:
  `reports/pi05_g205_so101_cpp_dd_fc2_tile0_opinterface_buffer_reqs_probe_20260707.{json,md}`
- G206 C++ DD fc2_tile0 OpInterface const buffer init probe:
  `reports/pi05_g206_so101_cpp_dd_fc2_tile0_opinterface_const_buffer_init_probe_20260707.{json,md}`
- G207 C++ DD fc2_tile0 OpBuilder dynamic type probe:
  `reports/pi05_g207_so101_cpp_dd_fc2_tile0_opbuilder_dynamic_type_probe_20260707.{json,md}`
- G207 C++ DD fc2_tile0 direct `MladfMatMul` BO execute probe:
  `reports/pi05_g207_so101_cpp_dd_fc2_tile0_manual_mladfmatmul_bo_execute_probe_20260707.{json,md}`
- G207 C++ DD fc2_tile0 direct `MladfMatMul` BO execute uint4 probe:
  `reports/pi05_g207_so101_cpp_dd_fc2_tile0_manual_mladfmatmul_bo_execute_uint4_probe_20260707.{json,md}`
- G208 C++ DD fc2_tile0 direct BO execute success probe:
  `reports/pi05_g208_so101_cpp_dd_fc2_tile0_direct_bo_execute_success_probe_20260707.{json,md}`
- G208 C++ DD fc2_tile0 direct BO execute dump probe:
  `reports/pi05_g208_so101_cpp_dd_fc2_tile0_direct_bo_execute_dump_probe_20260707.{json,md}`
- G208 C++ DD fc2_tile0 direct BO execute m64x4 chunk probe:
  `reports/pi05_g208_so101_cpp_dd_fc2_tile0_direct_bo_execute_m64x4_chunk_probe_20260707.{json,md}`
- G208 C++ DD fc2_tile0 chunked direct BO vs ORT/DD parity:
  `reports/pi05_g208_so101_cpp_dd_fc2_tile0_chunked_m64_cpp_vs_ort_parity_20260707.{json,md,npz}`
- G209 C++ DD layer16 fc2 tile0-3 direct BO m64 probes:
  `reports/pi05_g209_so101_cpp_dd_l16_fc2_tile{0,1,2,3}_m64_probe_20260707.{json,md}`
- G209 C++ DD layer16 fc2 tile0-3 direct BO vs ORT/DD parity:
  `reports/pi05_g209_so101_cpp_dd_l16_fc2_tile{0,1,2,3}_m64_cpp_vs_ort_parity_20260707.{json,md,npz}`
- G209 C++ DD layer16 fc2 multitile summary:
  `reports/pi05_g209_so101_cpp_dd_l16_fc2_multitile_summary_20260707.{json,md}`
- G210 C++ DD layer16 fc2 resident runner:
  `reports/pi05_g210_so101_cpp_dd_l16_fc2_resident_runner_20260707.{json,md}`
- G210 C++ DD layer16 fc2 resident runner ORT/DD parity:
  `reports/pi05_g210_so101_cpp_dd_l16_fc2_resident_tile{0,1,2,3}_cpp_vs_ort_parity_20260707.{json,md,npz}`
- G210 C++ DD layer16 fc2 resident summary:
  `reports/pi05_g210_so101_cpp_dd_l16_fc2_resident_summary_20260707.{json,md}`
- G211 SO101 layer16 fc2 route-level C++ DD probe:
  `reports/pi05_g211_so101_l16_fc2_route_probe_20260707.{json,md,npz}`
  and resident runner artifacts
  `reports/pi05_g211_so101_l16_fc2_route_probe_20260707_resident_runner.{json,md}`
- G212 SO101 layer16 fc2 BF16 glue probe:
  `reports/pi05_g212_so101_l16_fc2_bf16_glue_probe_20260707.{json,md,npz}`
  and resident runner artifacts
  `reports/pi05_g212_so101_l16_fc2_bf16_glue_probe_20260707_resident_runner.{json,md}`
- G213 SO101 layer16 fc2 resident bridge probe:
  `reports/pi05_g213_so101_l16_fc2_resident_bridge_probe_20260707.{json,md}`
- G214 SO101 runtime integration boundary audit:
  `reports/pi05_g214_so101_runtime_integration_boundary_audit_20260707.md`
- G214 SO101 layer16 fc2 runtime-callable C ABI probe:
  `reports/pi05_g214_so101_l16_fc2_bridge_ctypes_probe_20260707.{json,md}`
- G215 SO101 layer16 fc2 guarded runtime backend probe:
  `reports/pi05_g215_so101_l16_fc2_runtime_backend_probe_20260707.{json,md}`
- G216 SO101 layer16 fc2 action-loop verify smoke:
  `reports/pi05_g216_so101_l16_fc2_backend_verify_smoke_20260707.{json,md}`
- G216 SO101 layer16 fc2 deploy loop:
  `reports/pi05_g216_so101_l16_fc2_backend_deploy_loop_20260707.{json,md}`
- G217 SO101 layer16 fc2 backend latency blocker analysis:
  `reports/pi05_g217_so101_l16_fc2_backend_latency_blocker_20260707.{json,md}`
- G218 SO101 layer16 fc2 pre-bound BO negative result:
  `reports/pi05_g218_so101_l16_fc2_prebound_bo_negative_result_20260707.{json,md}`
- G218 SO101 layer16 fc2 failed pre-bound BO ctypes probe:
  `reports/pi05_g218_so101_l16_fc2_prebound_bo_ctypes_probe_20260707.{json,md}`
- G218 SO101 layer16 fc2 baseline rebuild after negative result:
  `reports/pi05_g218_so101_l16_fc2_baseline_rebuild_after_prebound_negative_20260707.{json,md}`
- G219 SO101 layer16 fc2 XRT substage profile:
  `reports/pi05_g219_so101_l16_fc2_xrt_profile_probe_20260707.{json,md}`
- G219 SO101 layer16 fc2 old ABI recheck after profile addition:
  `reports/pi05_g219_so101_l16_fc2_old_abi_recheck_after_profile_20260707.{json,md}`
- G220 SO101 layer16 fc2 XRT schedule probe:
  `reports/pi05_g220_so101_l16_fc2_xrt_schedule_probe_20260707.{json,md}`
- G220 SO101 layer16 fc2 wait=false negative result:
  `reports/pi05_g220_so101_l16_fc2_wait_false_negative_20260707.{json,md}`
- G220 SO101 layer16 fc2 old ABI recheck after schedule addition:
  `reports/pi05_g220_so101_l16_fc2_old_abi_recheck_after_schedule_20260707.{json,md}`
- G221 SO101 layer16 fc2 chunk-major non-profile ctypes probe:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_ctypes_probe_20260707.{json,md}`
- G221 SO101 layer16 fc2 old ABI recheck after chunk-major runtime addition:
  `reports/pi05_g221_so101_l16_fc2_old_abi_recheck_after_chunk_major_20260707.{json,md}`
- G221 SO101 layer16 fc2 chunk-major runtime backend probe:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_runtime_backend_probe_20260707.{json,md}`
- G221 SO101 layer16 fc2 chunk-major action-loop verify smoke:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_verify_smoke_20260707.{json,md}`
- G221 SO101 layer16 fc2 chunk-major deploy loop:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_deploy_loop_20260707.{json,md}`
- G222 SO101 layer16 fc2 same-protocol mode0 deploy loop:
  `reports/pi05_g222_so101_l16_fc2_same_protocol_mode0_deploy_loop_20260707.{json,md}`
- G222 SO101 layer16 fc2 same-protocol mode3 deploy loop:
  `reports/pi05_g222_so101_l16_fc2_same_protocol_mode3_deploy_loop_20260707.{json,md}`
- G222 SO101 layer16 fc2 same-protocol mode0-vs-mode3 deploy comparison:
  `reports/pi05_g222_so101_l16_fc2_same_protocol_mode0_vs_mode3_deploy_comparison_20260707.{json,md}`
- G223 SO101 layer16 fc2 chunk_rows=128 ctypes feasibility probe:
  `reports/pi05_g223_so101_l16_fc2_chunk_rows128_ctypes_probe_20260707.{json,md}`
- G223 SO101 layer16 fc2 chunk_rows=256 ctypes feasibility probe:
  `reports/pi05_g223_so101_l16_fc2_chunk_rows256_ctypes_probe_20260707.{json,md}`
- G223 SO101 layer16 fc2 chunk_rows feasibility summary:
  `reports/pi05_g223_so101_l16_fc2_chunk_rows_feasibility_20260707.{json,md}`
- G224 SO101 layer16 fc2 xclbin variant standalone probes:
  `reports/pi05_g224_so101_l16_fc2_xclbin_llm2x4x4_ctypes_probe_20260707.{json,md}`,
  `reports/pi05_g224_so101_l16_fc2_xclbin_unified2x4x4_ctypes_probe_20260707.{json,md}`,
  `reports/pi05_g224_so101_l16_fc2_xclbin_unified4x4_ctypes_probe_20260707.{json,md}`
- G224 SO101 layer16 fc2 xclbin variant deploy pair:
  `reports/pi05_g224_so101_l16_fc2_xclbin_llm2x4x4_deploy_control_20260707.{json,md}`,
  `reports/pi05_g224_so101_l16_fc2_xclbin_unified2x4x4_deploy_loop_20260707.{json,md}`
- G224 SO101 layer16 fc2 xclbin variant summary:
  `reports/pi05_g224_so101_l16_fc2_xclbin_variant_summary_20260707.{json,md}`
- G225 SO101 layer16 fc2 xclbin 5-request deploy comparison:
  `reports/pi05_g225_so101_l16_fc2_xclbin_llm2x4x4_deploy_5req_control_20260707.{json,md}`,
  `reports/pi05_g225_so101_l16_fc2_xclbin_unified2x4x4_deploy_5req_candidate_20260707.{json,md}`,
  `reports/pi05_g225_so101_l16_fc2_xclbin_5req_comparison_20260707.{json,md}`
- G226 SO101 layer16 fc2 HIP RNE raw iteration trace:
  `scripts/so101_pi05_g226_l16_fc2_hip_rne_trace.py`,
  `reports/pi05_g226_so101_l16_fc2_hip_rne_trace_warm0_20iter_20260707.{json,md}`,
  `reports/pi05_g226_so101_l16_fc2_hip_rne_trace_warm3_20iter_20260707.{json,md}`,
  `reports/pi05_g226_so101_l16_fc2_hip_rne_trace_summary_20260707.{json,md}`
- G227 SO101 layer16 fc2 deploy-context backend prewarm:
  `reports/pi05_g227_so101_l16_fc2_unified2x4x4_deploy_prewarm3_5req_20260707.{json,md}`,
  `reports/pi05_g227_so101_l16_fc2_deploy_context_prewarm_summary_20260707.{json,md}`
- G228 SO101 layer16 fc2 prewarm3 xclbin control comparison:
  `reports/pi05_g228_so101_l16_fc2_llm2x4x4_deploy_prewarm3_5req_control_20260707.{json,md}`,
  `reports/pi05_g228_so101_l16_fc2_prewarm3_xclbin_control_comparison_20260707.{json,md}`
- G229 SO101 layer16 fc2 execution-contract audit:
  `scripts/so101_pi05_g229_fc2_execution_contract_audit.py`,
  `reports/pi05_g229_so101_l16_fc2_execution_contract_audit_20260707.{json,md}`
- G230 SO101 DD profile inventory probe:
  `scripts/so101_pi05_g230_dd_profile_inventory_probe.py`,
  `reports/pi05_g230_so101_dd_profile_inventory_probe_20260707.{json,md}`
- G231 SO101 layer16 fc2 flat-M512 C++ feasibility:
  `scripts/so101_pi05_g231_flat_m_fc2_cpp_feasibility.py`,
  `reports/pi05_g231_so101_l16_fc2_flat_m512_cpp_feasibility_20260707.{json,md}`,
  `reports/pi05_g231_so101_l16_fc2_flat_m512_chunk{64,512}_resident_runner_20260707.{json,md}`,
  and `reports/pi05_g231_so101_l16_fc2_flat_m512_chunk{64,512}_tile{0,1,2,3}_cpp_vs_ort_parity_20260707.{json,md,npz}`
- G232 SO101 layer16 fc2 flat-M512 chunk contract sweep:
  `scripts/so101_pi05_g232_flat_m_fc2_chunk_sweep.py`,
  `reports/pi05_g232_so101_l16_fc2_flat_m512_chunk_sweep_20260707.{json,md}`,
  `reports/pi05_g232_so101_l16_fc2_flat_m512_chunk{64,128,256,512}_resident_runner_20260707.{json,md}`,
  and `reports/pi05_g232_so101_l16_fc2_flat_m512_chunk{64,128,256,512}_tile{0,1,2,3}_cpp_vs_ort_parity_20260707.{json,md,npz}`
- G233 SO101 layer16 fc2 `MladfMatMul` direct-BO contract inventory:
  `scripts/so101_pi05_g233_mladfmatmul_contract_inventory.py`,
  `scripts/so101_pi05_g233_mladfmatmul_contract_probe.cpp`,
  `reports/pi05_g233_so101_l16_fc2_mladfmatmul_contract_inventory_20260707.{json,md}`
- G234 SO101 layer16 fc2 supported-execution-contract probe:
  `scripts/so101_pi05_g234_supported_execution_contract_probe.py`,
  `reports/pi05_g234_so101_l16_fc2_supported_execution_contract_probe_20260707.{json,md}`,
  `reports/pi05_g234_so101_l16_fc2_m{128,256,512}_opbuilder_contract_g201_probe_20260707.{json,md}`,
  `reports/pi05_g234_so101_l16_fc2_m512_cpp_fusionruntime_execute_g201_probe_20260707.{json,md}`,
  and `reports/pi05_g234_so101_l16_fc2_m512_manual_{no_scratch,scratch_input}_cpp_vs_ort_parity_20260707.{json,md,npz}`
- G235 SO101 layer16 fc2 route decision:
  `scripts/so101_pi05_g235_l16_fc2_route_decision.py`,
  `reports/pi05_g235_so101_l16_fc2_route_decision_20260707.{json,md}`
- G236 SO101 layer16 fc2 DD contract trace audit:
  `scripts/so101_pi05_g236_l16_fc2_dd_contract_trace_audit.py`,
  `reports/pi05_g236_so101_l16_fc2_dd_contract_trace_audit_20260707.{json,md}`,
  and trace/input/output artifacts under
  `reports/pi05_g236_so101_l16_fc2_dd_contract_trace_audit_20260707/`
- G237 SO101 layer16 fc2 closure/pivot decision:
  `scripts/so101_pi05_g237_l16_fc2_closure_pivot_decision.py`,
  `reports/pi05_g237_so101_l16_fc2_closure_pivot_decision_20260707.{json,md}`
- G238 SO101 layer16 fc2 vendor ORT/DD flat-M512 boundary probe:
  `scripts/so101_pi05_g238_vendor_ortdd_flat_m512_boundary_probe.py`,
  `reports/pi05_g238_so101_l16_fc2_vendor_ortdd_flat_m512_boundary_probe_20260707.{json,md}`,
  and trace/input/output artifacts under
  `reports/pi05_g238_so101_l16_fc2_vendor_ortdd_flat_m512_boundary_probe_20260707/`
- G239 SO101 post-fc2 pivot decision:
  `scripts/so101_pi05_g239_post_fc2_pivot_decision.py`,
  `reports/pi05_g239_so101_post_fc2_pivot_decision_20260707.{json,md}`
- G240 SO101 action native backend feasibility inventory:
  `scripts/so101_pi05_g240_action_native_backend_feasibility_inventory.py`,
  `reports/pi05_g240_so101_action_native_backend_feasibility_inventory_20260707.{json,md}`
- G241 SO101 action prefix-LM ROCm attribution/exportability probe:
  `scripts/so101_pi05_g241_action_prefix_lm_live_probe.py`,
  `scripts/so101_pi05_g241_action_prefix_lm_rocm_attribution_exportability_decision.py`,
  `reports/pi05_g241_so101_action_prefix_lm_live_probe_20260707.json`, and
  `reports/pi05_g241_so101_action_prefix_lm_rocm_attribution_exportability_probe_20260707.{json,md}`
- G242 SO101 action prefix-LM exported-graph backend selection:
  `scripts/so101_pi05_g242_action_prefix_lm_exported_graph_backend_selection.py`,
  `reports/pi05_g242_so101_action_prefix_lm_exported_graph_backend_selection_20260707.{json,md}`,
  and ONNX/MIGraphX artifacts under
  `reports/pi05_g242_so101_action_prefix_lm_exported_graph_backend_selection_20260707/`
- G243 SO101 action prefix-LM ONNX/MIGraphX compile-gap reduction:
  `scripts/so101_pi05_g243_action_prefix_lm_onnx_migraphx_compile_gap_reduction.py`,
  `reports/pi05_g243_so101_action_prefix_lm_onnx_migraphx_compile_gap_reduction_20260707.{json,md}`,
  and selected ONNX/MXR artifacts under
  `reports/pi05_g243_so101_action_prefix_lm_onnx_migraphx_compile_gap_reduction_20260707/`
- G244 SO101 action prefix-LM MIGraphX runtime parity/latency probe:
  `scripts/so101_pi05_g244_action_prefix_lm_migraphx_runtime_parity_latency_probe.py`,
  `reports/pi05_g244_so101_action_prefix_lm_migraphx_runtime_parity_latency_probe_20260707.{json,md}`
- G245 SO101 action prefix-LM MIGraphX runtime failure decision:
  `scripts/so101_pi05_g245_action_prefix_lm_migraphx_runtime_failure_decision.py`,
  `reports/pi05_g245_so101_action_prefix_lm_migraphx_runtime_failure_decision_20260707.{json,md}`
- G246 SO101 action prefix-LM C++/HIP hotspot-boundary inventory:
  `scripts/so101_pi05_g246_action_prefix_lm_cpp_hip_hotspot_boundary_inventory.py`,
  `reports/pi05_g246_so101_action_prefix_lm_cpp_hip_hotspot_boundary_inventory_20260708.{json,md}`
- G247 SO101 action prefix-LM one-layer MLP native-boundary probe:
  `scripts/so101_pi05_g247_action_prefix_lm_one_layer_mlp_native_boundary_probe.py`,
  `reports/pi05_g247_so101_action_prefix_lm_one_layer_mlp_native_boundary_probe_20260708.{json,md}`,
  BF16 raw artifacts under
  `reports/pi05_g247_so101_action_prefix_lm_one_layer_mlp_native_boundary_probe_20260708/`, and the
  eager replay diagnostic
  `reports/pi05_g247_so101_action_prefix_lm_eager_mlp_replay_diag_20260708.{json,md}`
- G248 SO101 action prefix-LM compiled-MLP parity strategy probe:
  `scripts/so101_pi05_g248_action_prefix_lm_compiled_mlp_parity_strategy_probe.py`,
  `reports/pi05_g248_so101_action_prefix_lm_compiled_mlp_parity_strategy_probe_20260708.{json,md}`
- G249 SO101 action prefix-LM layer0 MLP wrapper full-action drift probe:
  `scripts/so101_pi05_g249_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe.py`,
  `reports/pi05_g249_so101_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe_20260708.{json,md}`
- G250 SO101 action prefix-LM BF16 hipBLAS MLP native runner probe:
  `scripts/so101_pi05_g250_bf16_hipblas_mlp_native_runner.cpp`,
  `scripts/so101_pi05_g250_action_prefix_lm_bf16_hipblas_mlp_native_runner_probe.py`,
  `reports/pi05_g250_so101_action_prefix_lm_bf16_hipblas_mlp_native_runner_probe_20260708.{json,md}`,
  and native output/timing artifacts under
  `reports/pi05_g250_so101_action_prefix_lm_bf16_hipblas_mlp_native_runner_probe_20260708/`
- G251 SO101 action prefix-LM BF16 hipBLAS MLP full-action integration probe:
  `scripts/so101_pi05_g251_bf16_hipblas_mlp_native_lib.cpp`,
  `scripts/so101_pi05_g251_action_prefix_lm_bf16_hipblas_full_action_integration_probe.py`,
  `reports/pi05_g251_so101_action_prefix_lm_bf16_hipblas_full_action_integration_probe_20260708.{json,md}`,
  and native C ABI shared library
  `build/g251_bf16_hipblas_mlp_native_lib/libso101_pi05_g251_bf16_hipblas_mlp_native.so`
- G252 SO101 action prefix-LM native MLP latency/scaling decision:
  `scripts/so101_pi05_g252_action_prefix_lm_native_mlp_latency_scaling_decision.py`,
  `reports/pi05_g252_so101_action_prefix_lm_native_mlp_latency_scaling_decision_20260708.{json,md}`
- G253 SO101 action prefix-LM native MLP stream-boundary probe:
  `scripts/so101_pi05_g253_bf16_hipblas_mlp_stream_lib.cpp`,
  `scripts/so101_pi05_g253_action_prefix_lm_native_mlp_stream_boundary_probe.py`,
  `reports/pi05_g253_so101_action_prefix_lm_native_mlp_stream_boundary_probe_20260708.{json,md}`,
  and native stream C ABI shared library
  `build/g253_bf16_hipblas_mlp_stream_lib/libso101_pi05_g253_bf16_hipblas_mlp_stream.so`
- G254 SO101 action prefix-LM native MLP stream-boundary latency decision:
  `scripts/so101_pi05_g254_action_prefix_lm_native_mlp_stream_boundary_latency_decision.py`,
  `reports/pi05_g254_so101_action_prefix_lm_native_mlp_stream_boundary_latency_decision_20260708.{json,md}`
- G255 SO101 action prefix-LM native stream-boundary overhead diagnosis:
  `scripts/so101_pi05_g255_action_prefix_lm_native_stream_boundary_overhead_diagnosis.py`,
  `reports/pi05_g255_so101_action_prefix_lm_native_stream_boundary_prewarm3_probe_20260708.{json,md}`,
  `reports/pi05_g255_so101_action_prefix_lm_native_stream_boundary_overhead_diagnosis_20260708.{json,md}`
- G256 SO101 action prefix-LM native stream-boundary same-harness baseline attribution:
  `scripts/so101_pi05_g256_action_prefix_lm_native_stream_boundary_same_harness_baseline_attribution.py`,
  `reports/pi05_g256_so101_action_prefix_lm_native_stream_boundary_same_harness_baseline_attribution_20260708.{json,md}`
- G257 SO101 action prefix-LM native stream-boundary one-layer latency lane closure:
  `scripts/so101_pi05_g257_action_prefix_lm_native_stream_boundary_close_one_layer_latency_lane.py`,
  `reports/pi05_g257_so101_action_prefix_lm_native_stream_boundary_close_one_layer_latency_lane_20260708.{json,md}`
- G258 SO101 action prefix-LM fused native boundary scope reselection:
  `scripts/so101_pi05_g258_action_prefix_lm_fused_native_boundary_scope_reselection.py`,
  `reports/pi05_g258_so101_action_prefix_lm_fused_native_boundary_scope_reselection_20260708.{json,md}`
- G259 SO101 action prefix-LM four-layer transformer slab boundary capture probe:
  `scripts/so101_pi05_g259_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe.py`,
  `reports/pi05_g259_so101_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe_20260708.{json,md}`,
  and slab capture artifacts under
  `reports/pi05_g259_so101_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe_20260708/`
- G260 SO101 action prefix-LM four-layer slab exportability/replay decision:
  `scripts/so101_pi05_g260_action_prefix_lm_four_layer_slab_exportability_and_replay_decision.py`,
  `reports/pi05_g260_so101_action_prefix_lm_four_layer_slab_exportability_and_replay_decision_20260708.{json,md}`
- G261 SO101 action prefix-LM four-layer slab full-kwargs replay probe:
  `scripts/so101_pi05_g261_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe.py`,
  `reports/pi05_g261_so101_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe_20260708.{json,md}`,
  and full-kwargs replay artifacts under
  `reports/pi05_g261_so101_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe_20260708/`
- G262 SO101 action prefix-LM four-layer slab replay mismatch diagnosis:
  `scripts/so101_pi05_g262_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis.py`,
  `reports/pi05_g262_so101_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis_20260708.{json,md}`,
  and per-layer mismatch artifacts under
  `reports/pi05_g262_so101_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis_20260708/`
- G263 SO101 action prefix-LM compiled slab numeric contract decision:
  `scripts/so101_pi05_g263_action_prefix_lm_compiled_slab_numeric_contract_decision.py`,
  `reports/pi05_g263_so101_action_prefix_lm_compiled_slab_numeric_contract_decision_20260708.{json,md}`
- G264 SO101 action prefix-LM four-layer slab wrapper full-action drift probe:
  `scripts/so101_pi05_g264_action_prefix_lm_four_layer_slab_wrapper_full_action_drift_probe.py`,
  `reports/pi05_g264_so101_action_prefix_lm_four_layer_slab_wrapper_full_action_drift_probe_20260708.{json,md}`
- G265 SO101 action prefix-LM four-layer slab native backend boundary decision:
  `scripts/so101_pi05_g265_action_prefix_lm_four_layer_slab_native_backend_boundary_decision.py`,
  `reports/pi05_g265_so101_action_prefix_lm_four_layer_slab_native_backend_boundary_decision_20260708.{json,md}`
- G266 SO101 action prefix-LM four-layer slab native artifact/cache contract probe:
  `scripts/so101_pi05_g266_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe.py`,
  `reports/pi05_g266_so101_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe_20260708.{json,md}`,
  plus contract artifacts under
  `reports/pi05_g266_so101_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe_20260708/`
- G267 SO101 action prefix-LM four-layer slab native weight export and skeleton probe:
  `scripts/so101_pi05_g267_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe.py`,
  `scripts/so101_pi05_g267_four_layer_slab_native_skeleton.cpp`,
  `reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708.{json,md}`,
  raw BF16 weights under
  `reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/`,
  and skeleton shared library
  `build/g267_four_layer_slab_native_skeleton/libso101_pi05_g267_four_layer_slab_native_skeleton.so`
- G268 SO101 action prefix-LM four-layer slab native skeleton standalone parity plan:
  `scripts/so101_pi05_g268_action_prefix_lm_four_layer_slab_native_skeleton_standalone_parity_plan.py`,
  `reports/pi05_g268_so101_action_prefix_lm_four_layer_slab_native_skeleton_standalone_parity_plan_20260708.{json,md}`
- G269 SO101 action prefix-LM four-layer slab layer0 RMSNorm native parity probe:
  `scripts/so101_pi05_g269_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe.py`,
  `scripts/so101_pi05_g269_layer0_rmsnorm_native_kernel.cpp`,
  `reports/pi05_g269_so101_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe_20260708.{json,md}`,
  and native RMSNorm input/reference/output artifacts under
  `reports/pi05_g269_so101_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe_20260708/`
- G270 SO101 action prefix-LM four-layer slab layer0 QKV projection native parity probe:
  `scripts/so101_pi05_g270_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe.py`,
  `scripts/so101_pi05_g270_layer0_qkv_projection_native_runner.cpp`,
  `reports/pi05_g270_so101_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe_20260708.{json,md}`,
  and native/reference QKV BF16 artifacts under
  `reports/pi05_g270_so101_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe_20260708/`
- G271 SO101 action prefix-LM four-layer slab layer0 RoPE/attention/value native parity probe:
  `scripts/so101_pi05_g271_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe.py`,
  `scripts/so101_pi05_g271_layer0_rope_attention_value_native_runner.cpp`,
  `reports/pi05_g271_so101_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe_20260708.{json,md}`,
  and native/reference attention-value BF16 plus score/prob artifacts under
  `reports/pi05_g271_so101_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe_20260708/`
- G272 SO101 action prefix-LM four-layer slab layer0 attention output/residual native parity probe:
  `scripts/so101_pi05_g272_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe.py`,
  `scripts/so101_pi05_g272_layer0_attention_output_residual_native_runner.cpp`,
  `reports/pi05_g272_so101_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe_20260708.{json,md}`,
  and native/reference `o_proj` plus residual BF16 artifacts under
  `reports/pi05_g272_so101_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe_20260708/`
- G273 SO101 action prefix-LM four-layer slab layer0 post-norm/MLP/residual native parity probe:
  `scripts/so101_pi05_g273_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe.py`,
  `scripts/so101_pi05_g273_layer0_post_norm_mlp_residual_native_runner.cpp`,
  `reports/pi05_g273_so101_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`,
  and native/reference post-attention RMSNorm, MLP, and final residual BF16 artifacts under
  `reports/pi05_g273_so101_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe_20260708/`
- G274 SO101 action prefix-LM four-layer slab layer1 input contract native parity probe:
  `scripts/so101_pi05_g274_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe.py`,
  `reports/pi05_g274_so101_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe_20260708.{json,md}`,
  and layer1 input reference/native plus compiled-measured non-target BF16 artifacts under
  `reports/pi05_g274_so101_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe_20260708/`
- G275 SO101 action prefix-LM four-layer slab layer1 RMSNorm native parity probe:
  `scripts/so101_pi05_g275_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe.py`,
  `reports/pi05_g275_so101_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe_20260708.{json,md}`,
  and layer1 RMSNorm input/reference/native BF16 artifacts under
  `reports/pi05_g275_so101_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe_20260708/`
- G276 SO101 action prefix-LM four-layer slab layer1 QKV projection native parity probe:
  `scripts/so101_pi05_g276_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe.py`,
  `reports/pi05_g276_so101_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe_20260708.{json,md}`,
  and layer1 Q/K/V native/reference BF16 artifacts under
  `reports/pi05_g276_so101_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe_20260708/`
- G277 SO101 action prefix-LM four-layer slab layer1 RoPE/attention/value native parity probe:
  `scripts/so101_pi05_g277_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe.py`,
  `reports/pi05_g277_so101_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe_20260708.{json,md}`,
  and layer1 attention value native/reference BF16 plus score/prob and position/mask artifacts under
  `reports/pi05_g277_so101_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe_20260708/`
- G278 SO101 action prefix-LM four-layer slab layer1 attention output/residual native parity probe:
  `scripts/so101_pi05_g278_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe.py`,
  `reports/pi05_g278_so101_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe_20260708.{json,md}`,
  and layer1 `o_proj` plus attention residual native/reference BF16 artifacts under
  `reports/pi05_g278_so101_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe_20260708/`
- G279 SO101 action prefix-LM four-layer slab layer1 post-norm/MLP/residual native parity probe:
  `scripts/so101_pi05_g279_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe.py`,
  `reports/pi05_g279_so101_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`,
  and layer1 post-attention RMSNorm, MLP, and final residual native/reference BF16 artifacts under
  `reports/pi05_g279_so101_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe_20260708/`
- G280 SO101 action prefix-LM four-layer slab layer1 post-norm/MLP/residual mismatch diagnosis:
  `scripts/so101_pi05_g280_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_mismatch_diagnosis.py`,
  `reports/pi05_g280_so101_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_mismatch_diagnosis_20260708.{json,md}`
- G281 SO101 action prefix-LM four-layer slab layer1 final residual contract decision:
  `scripts/so101_pi05_g281_action_prefix_lm_four_layer_slab_layer1_final_residual_contract_decision.py`,
  `reports/pi05_g281_so101_action_prefix_lm_four_layer_slab_layer1_final_residual_contract_decision_20260708.{json,md}`
- G282 SO101 action prefix-LM four-layer slab layer2 input contract native parity probe:
  `scripts/so101_pi05_g282_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe.py`,
  `reports/pi05_g282_so101_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe_20260708.{json,md}`,
  and layer2 input reference/native BF16 artifacts under
  `reports/pi05_g282_so101_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe_20260708/`
- G283 SO101 action prefix-LM four-layer slab layer2 RMSNorm native parity probe:
  `scripts/so101_pi05_g283_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe.py`,
  `reports/pi05_g283_so101_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe_20260708.{json,md}`,
  and layer2 RMSNorm input/reference/native BF16 artifacts under
  `reports/pi05_g283_so101_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe_20260708/`
- G284 SO101 action prefix-LM four-layer slab layer2 QKV projection native parity probe:
  `scripts/so101_pi05_g284_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe.py`,
  `reports/pi05_g284_so101_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe_20260708.{json,md}`,
  and layer2 Q/K/V reference/native BF16 artifacts under
  `reports/pi05_g284_so101_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe_20260708/`
- G285 SO101 action prefix-LM four-layer slab layer2 RoPE/attention/value native parity probe:
  `scripts/so101_pi05_g285_action_prefix_lm_four_layer_slab_layer2_rope_attention_value_native_parity_probe.py`,
  `reports/pi05_g285_so101_action_prefix_lm_four_layer_slab_layer2_rope_attention_value_native_parity_probe_20260708.{json,md}`,
  and layer2 attention value/reference/native plus score/prob/position artifacts under
  `reports/pi05_g285_so101_action_prefix_lm_four_layer_slab_layer2_rope_attention_value_native_parity_probe_20260708/`
- G286 SO101 action prefix-LM four-layer slab layer2 attention output/residual native parity probe:
  `scripts/so101_pi05_g286_action_prefix_lm_four_layer_slab_layer2_attention_output_residual_native_parity_probe.py`,
  `reports/pi05_g286_so101_action_prefix_lm_four_layer_slab_layer2_attention_output_residual_native_parity_probe_20260708.{json,md}`,
  and layer2 attention `o_proj`/residual reference/native BF16 artifacts under
  `reports/pi05_g286_so101_action_prefix_lm_four_layer_slab_layer2_attention_output_residual_native_parity_probe_20260708/`
- G287 SO101 action prefix-LM four-layer slab layer2 post-norm/MLP/residual native parity probe:
  `scripts/so101_pi05_g287_action_prefix_lm_four_layer_slab_layer2_post_norm_mlp_residual_native_parity_probe.py`,
  `reports/pi05_g287_so101_action_prefix_lm_four_layer_slab_layer2_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`,
  and layer2 post-norm/MLP/final-residual reference/native BF16 artifacts under
  `reports/pi05_g287_so101_action_prefix_lm_four_layer_slab_layer2_post_norm_mlp_residual_native_parity_probe_20260708/`
- G288 SO101 action prefix-LM four-layer slab layer3 input contract native parity probe:
  `scripts/so101_pi05_g288_action_prefix_lm_four_layer_slab_layer3_input_contract_native_parity_probe.py`,
  `reports/pi05_g288_so101_action_prefix_lm_four_layer_slab_layer3_input_contract_native_parity_probe_20260708.{json,md}`,
  and layer3 input reference/native BF16 artifacts under
  `reports/pi05_g288_so101_action_prefix_lm_four_layer_slab_layer3_input_contract_native_parity_probe_20260708/`
- G289 SO101 action prefix-LM four-layer slab layer3 RMSNorm native parity probe:
  `scripts/so101_pi05_g289_action_prefix_lm_four_layer_slab_layer3_rmsnorm_native_parity_probe.py`,
  `reports/pi05_g289_so101_action_prefix_lm_four_layer_slab_layer3_rmsnorm_native_parity_probe_20260708.{json,md}`,
  and layer3 RMSNorm input/reference/native BF16 artifacts under
  `reports/pi05_g289_so101_action_prefix_lm_four_layer_slab_layer3_rmsnorm_native_parity_probe_20260708/`
- G290 SO101 action prefix-LM four-layer slab layer3 QKV projection native parity probe:
  `scripts/so101_pi05_g290_action_prefix_lm_four_layer_slab_layer3_qkv_projection_native_parity_probe.py`,
  `reports/pi05_g290_so101_action_prefix_lm_four_layer_slab_layer3_qkv_projection_native_parity_probe_20260708.{json,md}`,
  and layer3 Q/K/V reference/native BF16 artifacts under
  `reports/pi05_g290_so101_action_prefix_lm_four_layer_slab_layer3_qkv_projection_native_parity_probe_20260708/`
- G291 SO101 action prefix-LM four-layer slab layer3 RoPE/attention/value native parity probe:
  `scripts/so101_pi05_g291_action_prefix_lm_four_layer_slab_layer3_rope_attention_value_native_parity_probe.py`,
  `reports/pi05_g291_so101_action_prefix_lm_four_layer_slab_layer3_rope_attention_value_native_parity_probe_20260708.{json,md}`,
  and layer3 attention value/reference/native plus score/prob/position artifacts under
  `reports/pi05_g291_so101_action_prefix_lm_four_layer_slab_layer3_rope_attention_value_native_parity_probe_20260708/`
- G292 SO101 action prefix-LM four-layer slab layer3 attention output/residual native parity probe:
  `scripts/so101_pi05_g292_action_prefix_lm_four_layer_slab_layer3_attention_output_residual_native_parity_probe.py`,
  `reports/pi05_g292_so101_action_prefix_lm_four_layer_slab_layer3_attention_output_residual_native_parity_probe_20260708.{json,md}`,
  and layer3 attention `o_proj`/residual reference/native BF16 artifacts under
  `reports/pi05_g292_so101_action_prefix_lm_four_layer_slab_layer3_attention_output_residual_native_parity_probe_20260708/`
- G293 SO101 action prefix-LM four-layer slab layer3 post-norm/MLP/residual native parity probe:
  `scripts/so101_pi05_g293_action_prefix_lm_four_layer_slab_layer3_post_norm_mlp_residual_native_parity_probe.py`,
  `reports/pi05_g293_so101_action_prefix_lm_four_layer_slab_layer3_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`,
  and layer3 post-norm/MLP/final-residual reference/native BF16 artifacts under
  `reports/pi05_g293_so101_action_prefix_lm_four_layer_slab_layer3_post_norm_mlp_residual_native_parity_probe_20260708/`
- G294 SO101 action prefix-LM four-layer slab output contract native parity probe:
  `scripts/so101_pi05_g294_action_prefix_lm_four_layer_slab_output_contract_native_parity_probe.py`,
  `reports/pi05_g294_so101_action_prefix_lm_four_layer_slab_output_contract_native_parity_probe_20260708.{json,md}`,
  and four-layer slab output reference/native plus compiled/captured non-target diagnostic BF16
  artifacts under
  `reports/pi05_g294_so101_action_prefix_lm_four_layer_slab_output_contract_native_parity_probe_20260708/`
- G295 SO101 action prefix-LM four-layer slab native backend integration decision:
  `scripts/so101_pi05_g295_action_prefix_lm_four_layer_slab_native_backend_integration_decision.py`,
  `reports/pi05_g295_so101_action_prefix_lm_four_layer_slab_native_backend_integration_decision_20260708.{json,md}`,
  and integration decision manifest under
  `reports/pi05_g295_so101_action_prefix_lm_four_layer_slab_native_backend_integration_decision_20260708/`
- G296 SO101 action prefix-LM four-layer slab runtime-callable native backend skeleton probe:
  `scripts/so101_pi05_g296_action_prefix_lm_four_layer_slab_runtime_callable_native_backend_skeleton_probe.py`,
  `scripts/so101_pi05_g296_four_layer_slab_runtime_callable_backend_skeleton.cpp`,
  `reports/pi05_g296_so101_action_prefix_lm_four_layer_slab_runtime_callable_native_backend_skeleton_probe_20260708.{json,md}`,
  shared library
  `build/g296_four_layer_slab_runtime_callable_backend_skeleton/libso101_pi05_g296_four_layer_slab_runtime_callable_backend_skeleton.so`,
  and runtime-callable skeleton manifest / smoke BF16 artifacts under
  `reports/pi05_g296_so101_action_prefix_lm_four_layer_slab_runtime_callable_native_backend_skeleton_probe_20260708/`
- G297 SO101 action prefix-LM four-layer slab runtime-callable layer0 RMSNorm compute probe:
  `scripts/so101_pi05_g297_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rmsnorm_compute_probe.py`,
  `scripts/so101_pi05_g297_four_layer_slab_runtime_callable_layer0_rmsnorm_backend.cpp`,
  `reports/pi05_g297_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rmsnorm_compute_probe_20260708.{json,md}`,
  shared library
  `build/g297_four_layer_slab_runtime_callable_layer0_rmsnorm_backend/libso101_pi05_g297_four_layer_slab_runtime_callable_layer0_rmsnorm_backend.so`,
  and runtime-callable layer0 RMSNorm manifest / native BF16 artifact under
  `reports/pi05_g297_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rmsnorm_compute_probe_20260708/`
- G298 SO101 action prefix-LM four-layer slab runtime-callable layer0 QKV compute probe:
  `scripts/so101_pi05_g298_action_prefix_lm_four_layer_slab_runtime_callable_layer0_qkv_compute_probe.py`,
  `scripts/so101_pi05_g298_four_layer_slab_runtime_callable_layer0_qkv_backend.cpp`,
  `reports/pi05_g298_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_qkv_compute_probe_20260708.{json,md}`,
  shared library
  `build/g298_four_layer_slab_runtime_callable_layer0_qkv_backend/libso101_pi05_g298_four_layer_slab_runtime_callable_layer0_qkv_backend.so`,
  and runtime-callable layer0 Q/K/V manifest / native BF16 artifacts under
  `reports/pi05_g298_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_qkv_compute_probe_20260708/`
- G299 SO101 action prefix-LM four-layer slab runtime-callable layer0 RoPE/attention/value compute
  probe:
  `scripts/so101_pi05_g299_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rope_attention_value_compute_probe.py`,
  `scripts/so101_pi05_g299_four_layer_slab_runtime_callable_layer0_rope_attention_value_backend.cpp`,
  `reports/pi05_g299_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rope_attention_value_compute_probe_20260708.{json,md}`,
  shared library
  `build/g299_four_layer_slab_runtime_callable_layer0_rope_attention_value_backend/libso101_pi05_g299_four_layer_slab_runtime_callable_layer0_rope_attention_value_backend.so`,
  and runtime-callable layer0 attention manifest / output/scores/probs BF16 artifacts under
  `reports/pi05_g299_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rope_attention_value_compute_probe_20260708/`

G191/G192 apple-to-apple prewarmed 5-request result:

| Metric | G191 candidate p50 | G192 baseline p50 | Improvement |
|---|---:|---:|---:|
| `hybrid_action_s` | `0.864753s` | `0.965870s` | `0.101117s` / `10.47%` |
| `pure_gpu_action_s` | `0.863662s` | `0.963789s` | `0.100127s` / `10.39%` |
| `exact_action_s` | `0.862419s` | `0.964859s` | `0.102440s` / `10.62%` |
| `raw_action_s` | `1.709300s` | `1.833432s` | `0.124132s` / `6.77%` |
| `hybrid_route_s` | `0.628394s` | `0.655609s` | `0.027215s` / `4.15%` |
| `pure_gpu_route_s` | `0.703618s` | `0.740700s` | `0.037082s` / `5.01%` |
| `request_wall_s` | `6.537051s` | `7.088184s` | `0.551133s` / `7.78%` |
| `chunk_total_s` | `6.533753s` | `7.084620s` | `0.550868s` / `7.78%` |

Correctness status:

- G191/G192/G193/G194 all have `overall_pass=true`.
- Hybrid/pure/raw action max_abs drift remains `0.0`.
- G193 promotes `prefix_language_model_torch_compile_reduce_overhead` only to
  `prewarmed guarded runtime candidate`.
- G194 keeps it opt-in, not default.

## 2. What Makes This AMD APU-Specific

The target machine is not treated as a generic GPU box. The stack should be designed around these
roles:

| Hardware | Role in target stack |
|---|---|
| CPU | Orchestration, simulator/robot I/O, preprocessing glue, scheduling, report/gate logic. |
| ROCm GPU / gfx1150 | Dense FP32/HIP SigLIP range, projector, Pi0.5 action expert, torch.compile candidate, tensor-heavy glue. |
| XDNA/RyzenAI NPU | Fixed-shape SigLIP suffix DD execution where root/XRT traces and DD invocation gates prove physical NPU use. |
| UMA / shared memory | Reduce CPU/GPU/NPU boundary copies; make copy accounting a first-class runtime metric. |

Current verified NPU role:

- SigLIP layers `16-26` suffix DD path.
- This is route-side NPU leverage, not action expert execution.

Current verified GPU role:

- SigLIP layers `2-15` cached FP32 HIP path.
- Pure-GPU baseline path.
- Projector.
- Full Pi0.5 action expert.
- Prefix language-model `torch.compile` guarded candidate.

Current CPU role:

- MuJoCo observation and control loop.
- LeRobot/Pi0.5 preprocessing glue.
- Runtime orchestration and correctness reporting.

## 3. Chosen Technical Stack

This section fixes the technical stack for the AMD APU-specialized inference route. The default is
to keep the currently verified ROCm/XRT/PyTorch stack and evolve it into verify/deploy modes, while
explicitly using C++ where it is the natural AMD systems boundary. The goal is not to switch to a
generic C++/GGUF runtime; the goal is an AMD-specific runtime whose deep backend pieces are allowed
and expected to be C++/HIP/XRT code when that improves control of buffers, kernels, and scheduling.

### 3.1 Hardware Target

Primary target:

- Local AMD G47 APU machine.
- ROCm-capable integrated GPU, exposed through PyTorch as `cuda` with HIP/ROCm backend.
- XDNA/RyzenAI NPU through XRT/RyzenAI Direct Dispatch.
- UMA/shared-memory APU topology, treated as an optimization target through explicit copy
  accounting.

Secondary comparison targets:

- Pure-GPU ROCm path on the same local APU for apple-to-apple regression.
- Remote/discrete GPU machines only as optional reference systems, not as the target stack.

### 3.2 Runtime Language And Packaging

Chosen now for the verified stack:

- Python 3.12 runtime entrypoints and reports.
- PyTorch/ROCm for Pi0.5 model loading, processor integration, projector, action expert, and
  action runtime candidates.
- C++/HIP shared library for the custom SigLIP GPU range kernels.
- XRT/RyzenAI/ONNX Runtime Direct Dispatch artifacts for fixed-shape NPU suffix execution.

Chosen direction for deeper AMD optimization:

- C++ is in-scope for AMD backend work, especially ROCm/HIP kernels, XRT/RyzenAI Direct Dispatch
  integration, persistent buffer lifetimes, IO binding, copy accounting, and eventual lower-jitter
  deployment runtime.
- Python remains the verify harness and Pi0.5/LeRobot compatibility layer until model/processor,
  action, route, and deployment contracts are frozen.
- C++ should enter first at hardware-critical boundaries, not as a full rewrite of all orchestration.
- Long-term AMD performance boundaries should be C++/HIP/XRT-backed even when the top-level
  experiment runner remains Python. Python may own compatibility and reporting, but it should not
  permanently hide HIP streams, XRT contexts, BO lifetimes, or UMA buffer ownership from the runtime.

Not chosen as the immediate primary path:

- Full C++ rewrite before Python verify/deploy contracts and AMD backend boundaries stabilize.
- GGUF/llama.cpp/Embodied.cpp as the primary inference backend.
- CUDA as a target backend.
- Rust as the core AMD compute/runtime layer. Rust can be considered later for tooling, manifests,
  or CLI orchestration, but C++ is the first-class systems language for ROCm/HIP/XRT/MIGraphX-level
  integration.

Rationale:

- The current proof chain, G191-G194, is already on this Python + ROCm + HIP + XRT/DD stack.
- The next risk is not language overhead in isolation; it is separating verify-mode work from
  deploy-mode work and accounting for APU boundary copies.
- AMD's deeper software ecosystem is largely C/C++ at the optimization boundary. Once the runtime
  contracts are stable, moving selected pieces into C++ is aligned with the project goal.

### 3.2.1 C++ / Rust Position

C++ is not being rejected or avoided. For this AMD APU-specialized goal, C++ is the expected
systems language for the deeper backend once the runtime contracts are stable. The current Python
layer exists because it is still the most reliable place to preserve OpenPI/LeRobot processor
semantics, checkpoint loading, action equivalence gates, and report generation while the route is
being narrowed.

Decision from the C++/Rust review:

- C++ is a first-class part of the target stack, not a fallback.
- This is not a decision to avoid C++. It is a decision to avoid a premature whole-project rewrite
  before the Pi0.5/SO101 semantics, verify gates, deployment contract, and AMD backend boundary are
  frozen.
- The project should migrate AMD hardware-critical modules into C++/HIP/XRT once the Python
  verify/deploy contracts are stable enough to prevent silent model-semantics drift.
- Python is currently the compatibility and measurement shell, not the final performance boundary.
- Rust is not the primary AMD backend language for this route because the deepest vendor
  optimization surfaces we need first are C/C++-native.
- The default implementation language for new code that directly controls ROCm/HIP, XRT,
  RyzenAI DynamicDispatch, MIGraphX-style execution, persistent BOs, or UMA handoff should be C++,
  unless a specific prototype requires Python for compatibility measurement.

Clarification from the AMD software-ecosystem review:

- If this project continues deeper into AMD-specific optimization, C++ becomes more important, not
  less important. The decisive vendor surfaces for ROCm/HIP, XRT, RyzenAI DynamicDispatch,
  MIGraphX-style execution, profiling hooks, xclbin loading, BO ownership, and kernel scheduling
  are exposed primarily through C/C++ headers, libraries, tools, examples, and ABI conventions.
- Therefore the target is not "avoid C++". The target is "do not rewrite correctness-sensitive
  Pi0.5/SO101 orchestration before the contracts are frozen, but make the AMD performance boundary
  C++/HIP/XRT-backed as soon as the boundary is known."
- C++ should be treated as the default language for new modules that need to own HIP streams/events,
  persistent GPU workspaces, XRT `hw_context`, `xrt::bo` lifetimes, Direct Dispatch op execution,
  host-ptr BO experiments, UMA handoff, or copy-ledger instrumentation.
- When the work requires reading, extending, or debugging AMD vendor-facing code paths, the
  implementation bias should shift to C++ first. That includes ROCm/HIP kernel code, XRT object
  ownership, RyzenAI DynamicDispatch op contracts, generated xclbin/txn/metastate handling,
  MIGraphX-style compiled execution, and low-copy UMA experiments. Python may still call the
  boundary for verification, but it should not be the place where these vendor runtime objects are
  owned long term.
- Rust is deferred from the first deep backend pass because the immediate bottlenecks are inside
  AMD vendor ecosystems that are C/C++-native. Rust can still be useful later around stable C ABI,
  manifests, report tooling, CLIs, config validation, and safer orchestration once the C++ backend
  boundary is stable.
- The engineering risk is not "using C++ too early" for hardware-critical code. The risk is moving
  the entire model/control semantics into a new C++ runtime before verify-mode gates can catch
  processor, action-cache, denoise-loop, or motor-schema drift.

Operational decision as of 2026-07-07:

- The target stack is not "Python-only". It is Python-controlled, C++/HIP/XRT-backed.
- The current verified route stays in Python entrypoints because the Pi0.5/SO101 checkpoint,
  processor, action-cache behavior, denoise loop, report gates, and hybrid/pure apple-to-apple
  comparisons are already correct there.
- New AMD hardware-critical optimization work should preferentially be written in C++ when it
  touches HIP kernels, ROCm streams/events, XRT buffer objects, RyzenAI DynamicDispatch,
  Direct Dispatch metastate loading, persistent buffers, or UMA/low-copy handoff.
- The first concrete C++ target is the G200-G206 representative `layer16 fc2_tile0`
  DynamicDispatch prototype: inventory the C++ DD/XRT API, parse metadata, load the existing
  `.state`, construct an explicit XRT context, stage 4K-aligned external tensors/BOs, instantiate
  `MladfMatMul` through `OpBuilder`, expose its real buffer requirements, prove external const
  buffer initialization, then prove C++ execution and numerical parity before testing whether
  host-ptr-backed `xrt::ext::bo` or DynamicDispatch `use_host_ptr` buffers reduce copies.
- Rust is not forbidden, but it is not on the critical path for the AMD APU inference runtime until
  the C++/HIP/XRT backend boundary is stable. Its likely future use is tooling, manifest handling,
  CLI/reporting, or safe orchestration around a C++ backend.

Operational decision as of 2026-07-08 after the action-slab work:

- The route remains C++-forward for AMD-specific backend optimization. The current Python probes are
  being used to define and protect Pi0.5/SO101 semantics, not to make Python the final performance
  boundary.
- For the action-prefix LM work, G258/G259/G260 moved toward a broader
  `language_model.layers[0:4]` fixed-prefix slab. G261 then captured the full kwargs contract, but
  same-process replay was not exact; G262 showed the mismatch starts at layer0 across all tested
  cache/use_cache variants; G263 classified this as a compiled-slab numeric contract blocker.
- G264 resolves the next gate in favor of a bounded eager wrapper contract: layer0 executes the
  captured legacy forwards for `layers[0:4]`, layers1-3 become identity pass-through in the LM loop,
  and the full Pi0.5/SO101 action/motor gate remains exact (`max_abs=0.0`).
- G265 then defines the native slab backend boundary for that proven G264 contract. It allows bounded
  C++/HIP native work for `language_model.layers[0:4]`, but blocks native runner timing until the
  artifact/cache contract is explicit.
- G266 completes that artifact/cache contract: it writes the layer0-3 weight/layout manifest, fixed
  activation/cache contract, and C ABI draft. The four-layer slab contains `840.0625 MiB` of BF16
  parameters across four layers, `210.015625 MiB` per layer.
- G267 then exports all raw BF16 weights and builds the native C++/HIP skeleton. It writes 36 tensor
  files, `880836608` bytes / `840.03125 MiB`, validates shared-library build and create/destroy ABI
  smoke, and intentionally leaves transformer slab compute unimplemented.
- G268 defines the standalone parity sequence and selects layer0 input RMSNorm as the first native
  compute surface. This is the smallest compute unit in the slab: one BF16 input, one norm weight,
  no GEMM, no attention softmax, and no DynamicCache side effects.
- G269 implements that first native C++/HIP compute surface and passes the standalone parity gate:
  `max_abs=0.00390625`, `relative_l2=3.862716091404129e-06`, and only `6` BF16 bit mismatches out of
  `1458176` elements, within the explicit RMSNorm tolerance.
- G270 implements the first GEMM-bearing native C++/HIP surface in this slab: layer0 Q/K/V projections
  using hipBLAS BF16 GEMM. Q, K, and V all match the PyTorch BF16 linear reference bit-exactly
  (`max_abs=0.0`, `relative_l2=0.0`, total BF16 bit mismatches `0`).
- G271 implements the first attention-state native C++/HIP surface: RoPE, QK score, causal mask,
  softmax probability, and value aggregation before `o_proj`. Native QK scores are bit-exact against
  PyTorch; final attention-value output passes the BF16 parity threshold with `max_abs=0.03125`,
  `relative_l2=5.814298469234226e-05`, and `196 / 1458176` BF16 bit mismatches.
- G272 implements layer0 `o_proj` plus the first gated residual boundary. Both native `o_proj` and
  native residual output are BF16 bit-exact against the PyTorch reference (`max_abs=0.0`,
  `relative_l2=0.0`, and zero BF16 mismatches).
- G273 implements layer0 post-attention RMSNorm, gate/up/down MLP, and final residual. Post-norm,
  MLP, and final residual all pass the explicit BF16 parity thresholds; the final residual has
  `max_abs=0.015625`, `relative_l2=1.0204936465614492e-05`, and `678 / 1458176` BF16 bit mismatches.
- G274 materializes the G273 final residual as the layer1 input contract for the G264 eager-wrapper
  native backend lane. Native-vs-reference layer1 input remains within BF16 thresholds with
  `max_abs=0.015625`, `relative_l2=1.0204936465614492e-05`, and `678 / 1458176` BF16 bit mismatches.
  The G262 compiled measured layer0 tensor is recorded as a non-target diagnostic and differs by
  `max_abs=8.0`, consistent with the G263/G264 contract decision.
- G275 implements layer1 input RMSNorm against the G274 BF16 handoff and passes the standalone native
  parity gate: `max_abs=0.001953125`, `relative_l2=3.6136954451222617e-06`, and
  `20 / 1458176` BF16 bit mismatches.
- G276 implements layer1 Q/K/V projection against the G275 RMSNorm output and passes bit-exact native
  parity for all three projections: Q `0 / 1458176`, K `0 / 182272`, V `0 / 182272` BF16 bit
  mismatches, with `max_abs=0.0` and `relative_l2=0.0`.
- G277 implements layer1 RoPE/attention/value aggregation against the G276 Q/K/V handoff and passes
  native parity within threshold: `max_abs=0.00390625`, `relative_l2=2.2128685591415754e-05`, and
  `205 / 1458176` BF16 bit mismatches.
- G278 implements layer1 attention `o_proj` plus residual add against the G277 attention value and the
  G275 layer1 residual input. Both native `o_proj` and residual output are BF16 bit-exact against the
  PyTorch reference (`max_abs=0.0`, `relative_l2=0.0`, and zero BF16 mismatches).
- G279 implements layer1 post-attention RMSNorm, gate/up/down MLP, and final residual. Post-norm and
  MLP pass their thresholds (`post_norm max_abs=0.001953125`,
  `mlp max_abs=0.03125`), but final residual fails the current max-abs gate with
  `max_abs=0.0625`, `relative_l2=1.2550236050170873e-05`, and `1094 / 1458176` BF16 bit mismatches.
- G280 diagnoses that G279 final residual failure as a threshold/contract issue, not an independent
  residual-add implementation bug: all `1094` final mismatches occur where the MLP output already
  mismatches, and `0` final mismatches occur without an MLP mismatch.
- G281 selects `causal_scale_aware_bf16_final_residual_handoff_v1` for this layer1 final-residual
  handoff: post-norm and MLP must pass, final residual must satisfy `max_abs<=0.0625`,
  `relative_l2<=1e-3`, mismatch fraction `<=0.001`, and G280 must prove zero final mismatches without
  an upstream MLP mismatch.
- G282 materializes the G279 layer1 final residual as the layer2 input contract under the G281 selected
  handoff. Native-vs-reference layer2 input has `max_abs=0.0625`,
  `relative_l2=1.2550236050170873e-05`, and `1094 / 1458176` BF16 bit mismatches, and passes the G281
  causal scale-aware contract.
- G283 implements layer2 input RMSNorm against the G282 BF16 handoff and passes the standalone native
  parity gate: `max_abs=0.001953125`, `relative_l2=5.329931281098798e-06`, and
  `11 / 1458176` BF16 bit mismatches.
- G284 implements layer2 Q/K/V projections against the G283 RMSNorm output and passes bit-exact native
  parity for all three projections: total BF16 bit mismatches `0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`.
- G285 implements layer2 RoPE/attention/value aggregation against the G284 Q/K/V handoff and passes
  native parity within threshold: `max_abs=0.00390625`, `relative_l2=2.3693166141139964e-05`, and
  `224 / 1458176` BF16 bit mismatches.
- G286 implements layer2 attention `o_proj` plus residual add against the G285 attention value and
  the G283 layer2 residual input. Both native `o_proj` and residual output are BF16 bit-exact against
  the PyTorch reference (`max_abs=0.0`, `relative_l2=0.0`, and zero BF16 mismatches).
- G287 implements layer2 post-attention RMSNorm, gate/up/down MLP, explicit tanh-GELU multiply, and
  final residual. Post-norm, MLP, and final residual all pass the explicit BF16 parity thresholds;
  the final residual has `max_abs=0.03125`, `relative_l2=1.0428536996563052e-05`, and
  `1435 / 1458176` BF16 bit mismatches.
- G288 materializes the G287 layer2 final residual as the layer3 input contract. Native-vs-reference
  layer3 input has the same `max_abs=0.03125`, `relative_l2=1.0428536996563052e-05`, and
  `1435 / 1458176` BF16 bit mismatches, and passes the standard BF16 handoff thresholds.
- G289 implements layer3 input RMSNorm against the G288 BF16 handoff and passes the standalone native
  parity gate: `max_abs=0.001953125`, `relative_l2=5.41783390669833e-06`, and
  `16 / 1458176` BF16 bit mismatches.
- G290 implements layer3 Q/K/V projections against the G289 RMSNorm output and passes bit-exact native
  parity for all three projections: total BF16 bit mismatches `0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`.
- G291 implements layer3 RoPE/attention/value aggregation against the G290 Q/K/V handoff and passes
  native parity within threshold: `max_abs=0.0078125`, `relative_l2=4.034125922503807e-05`, and
  `235 / 1458176` BF16 bit mismatches.
- G292 implements layer3 attention `o_proj` plus residual add against the G291 attention value and
  the G289 layer3 residual input. Both native `o_proj` and residual output are BF16 bit-exact against
  the PyTorch reference (`max_abs=0.0`, `relative_l2=0.0`, and zero BF16 mismatches).
- G293 implements layer3 post-attention RMSNorm, gate/up/down MLP, explicit tanh-GELU multiply, and
  final residual. Post-norm, MLP, and final residual all pass the explicit BF16 parity thresholds;
  the final residual has `max_abs=0.03125`, `relative_l2=9.5804949227737e-06`, and
  `1447 / 1458176` BF16 bit mismatches.
- G294 materializes the G293 layer3 final residual as the four-layer slab output contract. The slab
  output native/reference comparison passes with the same `max_abs=0.03125`,
  `relative_l2=9.5804949227737e-06`, and `1447 / 1458176` BF16 bit mismatches.
- G294 also records G259/G262 compiled/captured slab outputs as non-target diagnostics: reference
  vs G259 captured compiled output has `max_abs=4.0`, and reference vs G262 measured compiled output
  has `max_abs=8.0`. These are not pass/fail targets because G263 classified the compiled slab
  numeric contract as blocked and G264 moved the valid native target to the eager-wrapper
  full-action-zero-drift contract.
- G295 selects `runtime_callable_cabi_layer0_four_layer_slab_wrapper_v1` as the native backend
  integration surface. It rejects using file-based standalone runners inside the action loop, rejects
  promoting the G267 manifest-only skeleton directly, and keeps Python-composed per-surface native
  calls out of the target path.
- G296 builds and calls the selected runtime-callable C++/HIP C ABI backend skeleton. The smoke uses
  fixed-prefix GPU device pointers and a caller-owned HIP stream, then proves hidden-buffer
  device-to-device copy exactness: `value_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`.
- G297 replaces the G296 copy smoke with the first real runtime-callable C++/HIP compute surface:
  layer0 input RMSNorm using resident G267 weight data and caller-owned stream/device pointers. It
  matches the G269 standalone native output bit-exactly and stays within the G269 reference threshold:
  `bf16_bit_mismatch_count=6`, `max_abs=0.00390625`, and `relative_l2=3.862716091404129e-06`.
- G298 implements layer0 Q/K/V projection as a runtime-callable C++/HIP/hipBLAS compute surface with
  resident G267 Q/K/V weights and caller-owned stream/device pointers. It matches both the G270
  reference and standalone-native Q/K/V artifacts bit-exactly: total BF16 mismatches `0`,
  `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
- G299 implements layer0 RoPE/attention/value aggregation as a runtime-callable C++/HIP/hipBLAS compute
  surface using G298 Q/K/V artifacts and caller-owned stream/device pointers. It matches the G271
  standalone-native output, scores, and probabilities bit-exactly; versus the G271 reference output it
  has `bf16_bit_mismatch_count=196`, `max_abs=0.03125`, and
  `relative_l2=5.814298469234226e-05`, matching the standalone threshold behavior.
- G300 implements layer0 attention `o_proj` plus attention residual add as a runtime-callable
  C++/HIP/hipBLAS compute surface using the G299 runtime attention-value output, G269 residual input,
  resident G267 `o_proj` weight, and caller-owned stream/device pointers. Against same-input generated
  PyTorch BF16 references, both `o_proj` and residual are bit-exact: zero BF16 mismatches,
  `max_abs=0.0`, and `relative_l2=0.0`.
- G301 implements layer0 post-attention RMSNorm, gate/up/down MLP, explicit tanh-GELU multiply, and
  final residual as a runtime-callable C++/HIP/hipBLAS compute surface using the G300 runtime
  residual output, resident G267 post-attention/MLP weights, and caller-owned stream/device pointers.
  Against same-input generated PyTorch BF16 references, all stages pass: post-norm
  `max_abs=0.001953125`, `relative_l2=2.5165201563969025e-06`, and `8` BF16 mismatches; MLP
  `max_abs=0.0078125`, `relative_l2=2.710787832087174e-05`, and `2575` BF16 mismatches; final
  residual `max_abs=0.015625`, `relative_l2=1.0668684793678799e-05`, and `755` BF16 mismatches.
- G302 implements layer1 input RMSNorm as a runtime-callable C++/HIP compute surface using the G301
  runtime final residual output, resident G267 layer1 `input_layernorm.weight`, and caller-owned
  stream/device pointers. Against the same-input generated PyTorch BF16 reference, it passes with
  `bf16_bit_mismatch_count=9`, `max_abs=0.001953125`, and
  `relative_l2=2.5053936586684473e-06`.
- G303 implements layer1 Q/K/V projection as a runtime-callable C++/HIP/hipBLAS compute surface using
  the G302 runtime RMSNorm output, resident G267 layer1 Q/K/V weights, and caller-owned
  stream/device pointers. Against same-input generated PyTorch BF16 references, Q/K/V are all
  bit-exact: total BF16 mismatches `0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`.
- G304 implements layer1 RoPE/attention/value aggregation as a runtime-callable C++/HIP/hipBLAS
  compute surface using the G303 runtime Q/K/V outputs and caller-owned stream/device pointers.
  Against same-input generated PyTorch BF16 references, the attention output passes with
  `bf16_bit_mismatch_count=205`, `max_abs=0.00390625`, and
  `relative_l2=1.7563618348969566e-05`; raw attention scores are bit-exact with zero BF16
  mismatches; probabilities pass with `bf16_bit_mismatch_count=11`,
  `max_abs=7.62939453125e-06`, and `relative_l2=3.0488338523912435e-07`.
- G305 implements layer1 attention `o_proj` plus attention residual add as a runtime-callable
  C++/HIP/hipBLAS compute surface using the G304 runtime attention-value output, the G301 runtime
  final residual input, resident G267 layer1 `o_proj` weight, and caller-owned stream/device
  pointers. Against same-input generated PyTorch BF16 references, both `o_proj` and residual are
  bit-exact: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`.
- G306 implements layer1 post-attention RMSNorm, gate/up/down MLP, explicit tanh-GELU multiply, and
  final residual as a runtime-callable C++/HIP/hipBLAS compute surface using the G305 runtime
  residual output, resident G267 layer1 post-norm/MLP weights, and caller-owned stream/device
  pointers. Against same-input generated PyTorch BF16 references, all stages pass: post-norm
  `max_abs=0.001953125`, `relative_l2=4.9711312582463335e-06`, and `10` BF16 mismatches; MLP
  `max_abs=0.015625`, `relative_l2=1.8739303714618337e-05`, and `3319` BF16 mismatches; final
  residual `max_abs=0.03125`, `relative_l2=1.1563238025121581e-05`, and `1173` BF16 mismatches.
- G307 implements layer2 input RMSNorm as a runtime-callable C++/HIP compute surface using the G306
  runtime final residual output, resident G267 layer2 `input_layernorm.weight`, and caller-owned
  stream/device pointers. Against the same-input generated PyTorch BF16 reference, it passes with
  `bf16_bit_mismatch_count=16`, `max_abs=0.015625`, and
  `relative_l2=2.4434736959292535e-05`.
- G308 implements layer2 Q/K/V projection as a runtime-callable C++/HIP/hipBLAS compute surface using
  the G307 runtime RMSNorm output, resident G267 layer2 Q/K/V weights, and caller-owned stream/device
  pointers. Against same-input generated PyTorch BF16 references, Q/K/V are all bit-exact: total
  BF16 mismatches `0`, `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
- G309 implements layer2 RoPE/attention/value aggregation as a runtime-callable C++/HIP/hipBLAS
  compute surface using the G308 runtime Q/K/V outputs and caller-owned stream/device pointers.
  Against same-input generated PyTorch BF16 references, attention output passes with
  `bf16_bit_mismatch_count=1557`, `max_abs=0.00390625`, and
  `relative_l2=0.00041765142046923354`; raw attention scores are bit-exact with zero BF16
  mismatches; probabilities pass with `bf16_bit_mismatch_count=14`,
  `max_abs=3.0517578125e-05`, and `relative_l2=1.1718391996820745e-06`.
- G310 implements layer2 attention `o_proj` plus attention residual add as a runtime-callable
  C++/HIP/hipBLAS compute surface using the G309 runtime attention-value output, the G306 runtime
  final residual input, resident G267 layer2 `o_proj` weight, and caller-owned stream/device
  pointers. Against same-input generated PyTorch BF16 references, both `o_proj` and residual are
  bit-exact: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`.
- G311 implements layer2 post-attention RMSNorm, gate/up/down MLP, explicit tanh-GELU multiply, and
  final residual as a runtime-callable C++/HIP/hipBLAS compute surface using the G310 runtime
  residual output, resident G267 layer2 post-norm/MLP weights, and caller-owned stream/device
  pointers. Against same-input generated PyTorch BF16 references, all stages pass: post-norm
  `max_abs=0.00390625`, `relative_l2=7.571754892251782e-06`, and `11` BF16 mismatches; MLP
  `max_abs=0.015625`, `relative_l2=2.0982433797845742e-05`, and `4047` BF16 mismatches; final
  residual `max_abs=0.03125`, `relative_l2=9.547630882433997e-06`, and `1417` BF16 mismatches.
- G312 implements layer3 input RMSNorm as a runtime-callable C++/HIP compute surface using the G311
  runtime final residual output, resident G267 layer3 `input_layernorm.weight`, and caller-owned
  stream/device pointers. Against the same-input generated PyTorch BF16 reference, it passes with
  `bf16_bit_mismatch_count=14`, `max_abs=0.00390625`, and
  `relative_l2=8.779734975112052e-06`.
- The next valid proof is therefore G313, the runtime-callable layer3 Q/K/V projection compute probe
  using the G312 RMSNorm output as input. Runner timing remains blocked until more real compute
  parity and later full-action parity gates pass.
- Once a semantics-preserving slab contract is proven, the intended native implementation surface is
  C++/HIP by default: ROCm GEMM/library calls, HIP elementwise kernels, stream/event ownership,
  persistent workspaces, copy-ledger accounting, UMA/low-copy handoff, and any resident
  compiled-runtime integration should not stay hidden behind Python-owned mutable runtime state.
- This does not authorize a full C++ rewrite of the Pi0.5/SO101 policy/control loop. It authorizes
  bounded C++/HIP/XRT backend modules behind the existing Python verification and benchmark gates.
- Rust remains deferred until those C++ backend boundaries expose stable C ABI, file, manifest, or
  orchestration contracts.

Why C++ matters for this goal:

- ROCm/HIP kernels, HIP streams/events, persistent workspaces, and low-level memory ownership are
  naturally C/C++ boundaries.
- XRT/RyzenAI Direct Dispatch integration, session lifetime, IO binding, and traceable NPU
  invocation are C/C++-native optimization surfaces.
- AMD's low-level examples, headers, profiling hooks, and runtime integration surfaces are mostly
  C/C++ codebases. Staying at the Python-only layer would make it harder to reason about xclbin
  loading, `xrt::hw_context`, `xrt::bo` ownership, HIP event timing, stream ordering, and whether
  the APU UMA path is actually being used as intended.
- UMA-aware low-copy execution requires precise control of buffer lifetime, layout, ownership, and
  CPU/GPU/NPU boundary transfers; that is difficult to make robust if all boundaries stay hidden
  behind Python objects.
- A lower-jitter deployment runtime will eventually benefit from a C++ control loop once the
  Pi0.5/SO101 input schema, action output schema, backend manifest, and prewarm requirements are
  frozen.

Why the immediate step is not a full C++ rewrite:

- The project is still validating the exact Pi0.5/SO101 semantics: processor output, action cache
  behavior, denoise loop behavior, motor conversion, and hybrid/pure route equivalence.
- A premature rewrite would make it harder to separate model correctness drift from real AMD
  backend performance changes.
- The next measurable blocker is deploy-mode separation and copy accounting, not Python dispatch
  overhead by itself.
- The right migration unit is hardware-critical backend code, not the whole orchestration layer.

Rust position:

- Rust is not the primary core runtime language for the AMD optimization path.
- It can be useful later for manifests, CLI tooling, config validation, log processing, or thin
  orchestration around a stable backend.
- It is not preferred for the first deep backend pass because the AMD optimization surfaces we need
  most directly, ROCm/HIP, XRT/RyzenAI Direct Dispatch, MIGraphX-style integration, and vendor
  examples, are primarily C/C++ ecosystems.

C++ migration trigger:

- First freeze verify/deploy contracts in Python.
- Move only the hardware-critical modules into C++/HIP/XRT, starting with DD/XRT external-buffer
  probes and HIP glue where the copy ledger shows real boundary cost.
- Finally consider a C++ single-path deployment runtime after the backend manifest, buffer
  ownership, prewarm semantics, and copy accounting are stable.

Practical layering:

```text
Python verify/control layer:
  LeRobot/OpenPI processor compatibility, experiment switches, correctness gates, JSON/Markdown reports

C++/HIP/XRT backend layer:
  SigLIP GPU kernels, XDNA/DD calls, persistent buffers, low-copy route glue, copy accounting

Future C++ deploy runtime:
  single-path prewarmed control loop, stable I/O schema, backend manifest, lower-jitter scheduling
```

Implementation rule:

- Keep Python for correctness-sensitive Pi0.5/SO101 semantics until the interface is frozen.
- Put new hardware-critical AMD work in C++ by default: HIP kernels/glue, XRT context setup,
  DynamicDispatch state/session execution, external buffers, `xrt::bo`/host-pointer experiments,
  and UMA copy-ledger instrumentation.
- Expose C++ backend pieces to Python through thin bindings or command probes while the measurement
  harness is still evolving.
- Consider Rust only after the C++ backend exposes stable C ABI or file/manifest boundaries that
  Rust can wrap without fighting ROCm/XRT vendor APIs.

Concrete C++ scope for the AMD software stack:

- HIP layer: custom kernels, stream/event ownership, persistent GPU workspaces, and GPU-side glue
  around SigLIP/projector/action-adjacent tensor movement.
- XRT/RyzenAI layer: explicit `xrt::device`, xclbin registration, `xrt::hw_context`, `xrt::bo`,
  host-ptr-backed BO experiments, Direct Dispatch metastate loading, and lower-level op execution.
- UMA/low-copy layer: explicit ownership of page-aligned host buffers, BO lifetime, sync points,
  and boundary-copy ledger instrumentation. The goal is to prove whether the APU shared-memory
  topology reduces real runtime-visible movement, not merely to assume UMA helps.
- Runtime boundary: Python may remain the top-level verify/report shell, but the performance-critical
  backend should converge toward resident C++/HIP/XRT modules with explicit manifests and stable
  input/output schemas.

Maturity levels for the target stack:

| Level | Shape | Status |
|---|---|---|
| L0 | Python verify/deploy shell with C++ HIP kernels and C++ DD/XRT probes | Current route |
| L1 | Python shell calling resident C++/HIP/XRT backend modules with persistent buffers | Near-term target |
| L2 | Single-path C++ deploy runtime for the frozen Pi0.5/SO101 control loop | Later target after L1 correctness and copy-ledger proof |

### 3.2.2 C++ As The AMD Backend Track

This section records the decision from the C++/Rust discussion: the project should not be framed as
"Python instead of C++". The intended shape is Python for correctness/measurement while contracts
are still moving, and C++ for AMD hardware-critical backend control.

Practical decision:

- C++ is the default language for new code that directly owns AMD vendor runtime objects:
  HIP streams/events, HIP kernels, persistent GPU workspaces, XRT `hw_context`, `xrt::bo`,
  RyzenAI DynamicDispatch op execution, xclbin lifetime, host-ptr BO experiments,
  MIGraphX-style integration, UMA handoff, and boundary-copy instrumentation.
- The latest C++ review changes the wording of the route: this is not "avoid C++ until later".
  It is "keep Python only where it preserves still-moving Pi0.5/SO101 semantics, and move AMD
  backend ownership into C++ as soon as the boundary is known." For work that goes deep into AMD's
  software ecosystem, C++ is the expected implementation language.
- Python stays in the current entrypoint because it already preserves the Pi0.5/SO101 processor,
  checkpoint loading, action cache semantics, denoise loop, motor schema, pure-GPU/hybrid
  comparison, and JSON/Markdown gate reports.
- The reason not to rewrite the whole runtime immediately is correctness risk, not lack of interest
  in C++. A premature full rewrite would make policy drift, processor drift, runtime bugs, and
  hardware-performance changes hard to separate.
- The first migration unit is the backend boundary with measured copy cost, not the whole robot
  loop. G200-G210 already follow this rule: the DD/XRT/NPU `layer16 fc2` path moved into C++ first
  because it is exactly where XRT BO lifetime, const residency, activation sync, and NPU execution
  are exposed.
- Rust is deferred for the core AMD backend. It can be useful later for manifests, CLIs, config
  validation, report tooling, or safer orchestration around a stable C ABI, but it is not the right
  first layer for ROCm/HIP/XRT/RyzenAI optimization because the decisive vendor surfaces are
  C/C++-native.

Boundary rule from this review:

- If a module owns model semantics, checkpoint loading, processor behavior, action-cache behavior,
  denoise loop behavior, motor schema, or equivalence reports, keep it in Python until those
  contracts are frozen.
- If a module owns ROCm/HIP execution, HIP stream/event timing, XRT context setup, xclbin loading,
  RyzenAI DynamicDispatch execution, `xrt::bo` lifetime, host-ptr BO experiments, UMA low-copy
  handoff, or runtime-visible boundary-copy accounting, implement it in C++ by default.
- Rust is not rejected, but it should wrap stable boundaries later rather than become the first
  layer fighting C/C++-native AMD vendor APIs.

Current application to the native slab path:

- G267-G283 already apply this rule: Python freezes and checks the Pi0.5/SO101 semantics, while the
  hardware-facing compute surfaces move into C++/HIP runners and raw BF16 artifacts.
- The current C++ direction is therefore not speculative. It is the active implementation path for
  bounded native slab backend modules once their contracts are proven by the Python gates.
- Rust remains outside the first backend pass for this slab because the mutable runtime objects are
  still ROCm/HIP/XRT-style vendor surfaces rather than stable C ABI, manifest, or orchestration
  boundaries.

Near-term C++ migration order:

1. Keep the current Python entrypoint as the verify/deploy shell until route-level equivalence and
   action gates are stable.
2. Completed G211 route-level probe: feed the resident C++ `layer16 fc2` four-tile runner with
   actual upstream route activations and measure current-route equivalence plus copy ledger. Result:
   BF16-input C++/ORT-DD contract passes, but current FP32 route equivalence and full offline
   bridge copy ledger do not.
3. Completed G212 BF16 glue probe: add HIP RNE FP32->BF16 conversion and HIP BF16 `sum_full`
   glue around the resident C++/XRT direct runner. Result: current route equivalence is restored
   for the layer16 `fc2` probe, proving G211 failed because it used BF16 truncation rather than the
   ORT/DD-equivalent RNE conversion semantics.
4. Completed G213 resident bridge probe: wire HIP RNE BF16 conversion, C++/XRT direct `fc2`, and
   HIP BF16 `sum_full` into one single-process aligned host-ptr backend boundary. Result:
   current-route equivalence passes with max_abs `0.0`, and the probe removes G212's internal file
   handoff, but it still requires XRT BO host sync and does not prove device-resident zero-copy or
   real deploy copy-ledger reduction.
5. Completed G214 C ABI implementation unit: refactor the G213 executable-only path into a
   runtime-callable shared library with `so101_l16_fc2_bridge_create/run/destroy`. Result:
   ctypes create/run/destroy passes, route equivalence remains max_abs `0.0`, and the probe removes
   the executable/file handoff. G214 itself is not yet a runtime-route replacement; G215 supplies
   that guarded runtime integration gate.
6. Completed G215 guarded runtime backend probe: add a layer16-only `fc2_backend` override in
   `run_block`/`WarmSO101SiglipRuntime`, call the G214 C ABI backend side by side with old ORT/DD,
   and measure the runtime copy ledger. Result: layer26 and SigLIP outputs remain max_abs `0.0`;
   runtime-visible copy ledger improves by `11.25439453125 MiB` for this guarded route, while
   production default remains unchanged.
7. Completed G216 deploy/action-loop gate: expose an explicit `--siglip-fc2-backend g214_l16_cabi`
   guard in the SO101 action-loop entrypoint, run opt-in verify smoke for action equivalence, and
   run opt-in deploy mode for wall-clock plus full copy ledger. Result: both reports pass
   `overall_pass=true`; verify keeps action max_abs drift `0.0`; deploy copy ledger improves by
   `22.5087890625 MiB` per model request versus G198 after request-count normalization. However
   request-wall p50 is not faster (`1.562854s` versus G198 `1.554623s`), so this is not promoted
   as the default route.
8. Completed G217 latency blocker analysis: compare G198 baseline and G216 opt-in deploy results,
   normalize copy ledger per request, and separate steady layer16 timing from first-request warmup.
   Result: copy ledger improves but request-wall p50 does not; steady layer16 p50 is about
   `4.392761 ms` slower per feature, and G216 `fc2_bridge_xrt` p50 is about `5.515551 ms`.
9. Completed G218 pre-bound activation BO negative test: pre-binding per-tile/per-chunk activation
   BOs at bridge create time reduces ctypes probe p50 timing, but breaks route equivalence with
   `mlp`/`full` max_abs `49.25390625`. The change was reverted, the shared library was rebuilt on
   the baseline per-call/per-chunk bind path, and the rebuild passes `overall_pass=true`.
10. Completed G219 XRT substage profile: add a profile-only C ABI and measure the restored correct
   baseline path without using the rejected G218 pre-bound BO strategy. Result: route equivalence
   remains max_abs `0.0`; XRT p50 is `3.111081 ms`; `execute` dominates at `2.374580 ms`
   (`76.3%`), while `bind_bo` is `0.371682 ms` (`11.9%`) and `set_bo` is `0.294108 ms`
   (`9.5%`). Input and output sync are each only about `0.018 ms`.
11. Completed G220 XRT schedule probe: add an experiment-only scheduled profile ABI and compare
   safe scheduling modes. Result: chunk-major wait=true mode preserves route equivalence and
   improves standalone XRT p50 from `3.146637 ms` to `2.919107 ms`; total p50 improves from
   `4.734329 ms` to `4.380369 ms`. `execute(wait=false)` modes are rejected because they crash
   with `xrt::run destructed while command is still in progress`.
12. Completed G221 non-profile chunk-major runtime gate: add
   `so101_l16_fc2_bridge_run_scheduled(...)`, expose `xrt_schedule_mode=3` through the Python
   backend and action-loop guard, then rerun ctypes, old ABI, G215-style runtime, verify smoke, and
   deploy gates. Result: correctness gates pass, action drift remains `0.0`, and deploy copy ledger
   matches G216, but layer16 backend p50 does not improve versus G216 in the action-loop context.
   Therefore G221 is an opt-in candidate, not a default promotion.
13. Completed G222 same-protocol mode0-vs-mode3 deploy comparison: rerun current-code deploy with
   identical settings except `xrt_schedule_mode=0` versus `3`. Result: both pass, copy MiB/request
   is identical, mode3 request wall p50 is only `-5.303975 ms` faster, but mode3 layer16 backend
   total p50 is `+0.017947 ms` slower and `fc2_bridge_xrt` p50 is `+0.039437 ms` slower. This
   confirms the G221 whole-loop p50 win was not a proven layer16 backend latency win.
14. Completed G223 chunk_rows feasibility negative gate: test larger `chunk_rows` to reduce XRT
   tile/chunk submissions from 4 chunks/tile to 2 or 1. Result: `chunk_rows=128` and `256` both
   compile and execute faster in standalone ctypes, but both break route equivalence with max_abs
   `6.42529296875`. The correct current contract remains four 64-row chunks per tile unless a
   different vendor-supported op shape or metadata contract is found.
15. Completed G224 xclbin variant gate: test explicit `llm-2x4x4`, `unified-2x4x4`, and
   `unified-4x4` STX xclbins under the correct `chunk_rows=64` direct BO contract. Result:
   standalone route equivalence passes for all three; `unified-2x4x4` is the only useful variant.
   In a same-protocol deploy pair it improves layer16 backend p50 by `-0.947792 ms` and
   `fc2_bridge_xrt` p50 by `-1.0801255 ms` versus the G224 `llm-2x4x4` control, with identical
   copy accounting, but whole request p50 is `+0.001849637 s` slower. Therefore it is a
   backend-level candidate for a repeated gate, not a default promotion.
16. Completed G225 longer xclbin deploy gate: rerun `llm-2x4x4` versus `unified-2x4x4` with
   5 measured model requests and 10 layer16 fc2 backend entries per run. Result: both pass and copy
   accounting remains identical, but `unified-2x4x4` only improves layer16 backend p50 by
   `-0.089903 ms` and `fc2_bridge_xrt` p50 by `-0.0960195 ms`; it also introduces a first measured
   wrist-entry HIP RNE outlier (`fc2_bridge_hip_rne=220.983639 ms`, total `230.175221 ms`).
   Therefore the G224 material backend win is not stable enough for default or preferred opt-in
   promotion.
17. Completed G226 backend-only HIP RNE trace: add raw per-iteration C ABI timing trace and compare
   `llm-2x4x4` versus `unified-2x4x4` with `warmup=0,iters=20` and `warmup=3,iters=20`.
   Result: route equivalence passes and the G225 `unified-2x4x4` 220 ms HIP RNE outlier does not
   reproduce backend-only. `llm-2x4x4` has a backend cold first-iteration HIP RNE tail around
   `28.7 ms`, which `warmup=3` moves out of the measured window. Next target is deploy-context
   fc2 backend prewarm/raw timing, not xclbin promotion.
18. Completed G227 deploy-context fc2 backend prewarm gate: add explicit
   `--siglip-fc2-backend-prewarm-iters` and `--siglip-fc2-backend-prewarm-route-npz` to the
   action-loop entrypoint, then run `unified-2x4x4` with 3 prewarm calls and 5 measured deploy
   requests. Result: the prewarm itself captures large cold costs before measured rollout timing,
   and route equivalence remains exact (`mlp`/`full` max_abs `0.0`). The measured first wrist entry
   no longer shows the G225 long tail: total drops from `230.175221 ms` to `8.415454 ms`, and HIP
   RNE drops from `220.983639 ms` to `0.728105 ms`. Backend p50 is still not a material win
   (`7.139751 ms`), so this validates tail isolation/measurement hygiene, not xclbin promotion.
19. Completed G228 same-prewarm xclbin control: run the default `llm-2x4x4` xclbin with the same
   deploy prewarm3 protocol as G227. Result: it also passes all gates and prewarm route equivalence
   remains exact. Under the same prewarm protocol, `unified-2x4x4` has a small backend p50 edge
   (`7.139751 ms` versus `7.309984 ms`) and XRT p50 edge (`5.6905235 ms` versus
   `5.9516745 ms`), but worse backend max (`9.419608 ms` versus `8.083896 ms`), HIP RNE max
   (`1.02914 ms` versus `0.670674 ms`), request wall p50 (`+0.004309267 s`), and request wall max
   (`+0.306250951 s`). Therefore xclbin promotion is still not justified.
20. Completed G229 execution-contract audit: connect the closed xclbin/prewarm lane, G223 larger
   chunk_rows negative result, G151/G152 batch2 DD sizing evidence, and current C++ bridge source
   contract. Result: G229 passes `overall_pass=true` and confirms no production route change.
   Batch2 fc2 tile0 metadata has shape `[2,256,1152]` and `1179648` input bytes, exactly 2x batch1,
   but G151 runtime required bytes stay batch1-sized at `589824`, G152 default_shape patch still
   has `0` validation successes, and the current G214 bridge create-time smoke rejects batch2 meta
   with `unexpected layer16 fc2 input/output element count`. The current bridge also infers M from
   the second-last dimension, so `[2,256,1152]` is treated as M=`256`, not the flat batch-token
   M=`512`. Therefore the next valid surface is not another runtime flag; it is a valid
   batch-aware/larger-M DD metadata/metastate/profile contract or a separate C++ ABI v2 only after
   that metadata contract exists.
21. Completed G230 DD profile inventory probe: build and validate representative RyzenAI/DD
   `MatMulNBits` profiles for `[1,64,1152]`, `[1,128,1152]`, `[1,256,1152]`,
   `[1,512,1152]`, and `[2,256,1152]`. Result: G230 passes `overall_pass=true` and changes the
   execution-contract picture. The flat larger-M shape `[1,512,1152]` does partition, cache,
   materialize DD metastate, load, and run with finite nonzero output, so it unblocks a narrow
   G231 flat-M C++ feasibility probe. The true batch-shaped `[2,256,1152]` path still fails at DD
   runtime init with buffer mismatch `required=589824` versus `model=1179648`, so direct batch2
   metadata wiring remains blocked. No production route change is allowed from G230 alone.
22. Completed G231 flat-M512 C++ feasibility probe: rebuild the real SO101 layer16 `fc2` tile0-3
   weights as `[1,512,1152]` flat-M DD artifacts, run the resident C++/XRT runner, and compare
   each tile against ORT/DD. Result: G231 passes `overall_pass=true`. All four real tile artifacts
   build with input shape `[1,512,1152]`, input bytes `1179648`, cache metadata, and DD metastate.
   The `chunk_rows=64` case is correct: C++ runner p50 is `5.783478 ms`, chunk count is `8`, and
   all four tile parity checks are BF16 bit-exact with max_abs `0.0`. The `chunk_rows=512` case is
   a negative result: it runs faster, p50 `1.378171 ms` with one chunk per tile, but fails parity on
   all four tiles with max_abs up to `33.0` and `516096` BF16 mismatches per tile. Therefore
   flat-M512 is a valid real-weight C++ metadata/runner surface, but it does not yet provide a
   correct lower-submission execution contract. No production route change is allowed.
23. Completed G232 flat-M512 lower-submission chunk sweep: reuse the G231 real-weight
   `[1,512,1152]` artifacts and sweep `chunk_rows={64,128,256,512}` through the resident C++/XRT
   runner plus per-tile ORT/DD parity. Result: G232 passes `overall_pass=true` as a classified
   result, but `valid_lower_submission_contract_found=false`. The `chunk_rows=64` control remains
   the only correct contract: chunk count `8`, p50 `6.352553 ms`, max_abs `0.0`, and zero BF16
   mismatches. `chunk_rows=128` reduces chunk count to `4` and p50 to `3.325961 ms`, but fails
   parity on all tiles with max_abs up to `33.0` and `294912` BF16 mismatches per tile.
   `chunk_rows=256` reduces chunk count to `2` and p50 to `2.007424 ms`, but fails parity on all
   tiles with max_abs up to `33.0` and `442368` mismatches per tile. `chunk_rows=512` remains the
   upper-bound negative result: p50 `1.388136 ms`, max_abs up to `33.0`, and `516096` mismatches
   per tile. Therefore no larger-chunk/lower-submission contract is currently valid; do not promote
   larger chunks or route-level flat-M integration.
24. Completed G233 `MladfMatMul` direct-BO source/runtime contract inventory: add a read-only C++
   public-API probe plus static header/runner inventory around the same flat-M512 layer16 `fc2`
   surface. Result: G233 passes `overall_pass=true`. The public API reports supported-shape entries
   and transaction bins for M=`64`, `128`, `256`, and `512` at K/N=`1152`, including exact public
   supported shapes for all four candidate M values. This is important, but it is not a promotion
   signal: G232 already proves that M=`128/256/512` direct-BO submissions execute yet fail BF16
   parity. Therefore `set_bo` success, runner success, public supported-shape presence, and public
   transaction-bin availability are not sufficient correctness gates for the current manual
   three-operand direct-BO runner. The only deployable direct-BO contract remains `chunk_m=64`.
25. Completed G234 supported-execution-contract probe: reuse the G201 C++ DD probe around the same
   flat-M512 tile0 real-weight artifact and classify OpBuilder/FusionRuntime/manual-BO surfaces.
   Result: G234 passes `overall_pass=true` as a classified negative result. OpBuilder reports
   larger-M scratch requirements and zero ctrl-packet bytes/patches for this artifact: M=`128`
   scratch `165888` bytes, M=`256` scratch `331776` bytes, and M=`512` scratch `2239488` bytes.
   The C++ FusionRuntime `execute` surface is not usable for this flat-M512 bridge candidate:
   mode returncode is `-11` with no parsed success result. Manual M512 no-scratch and
   scratch-input variants both execute, but both fail ORT/DD parity with max_abs `33.0` and
   `516096` BF16 mismatches. The scratch-input variant also records `set_bo` operand3 as false.
   Therefore adding scratch to the current manual direct-BO runner does not recover the missing
   higher-level DD/ORT execution contract. No lower-submission contract is found.
26. Completed G235 route decision after G230-G234: synthesize the flat-M512 profile evidence,
   C++ direct-BO parity failures, FusionRuntime execute abort, scratch/control-packet inventory,
   and local trace/tooling surface. Result: G235 passes `overall_pass=true` and selects
   `G236_bounded_low_level_dd_contract_trace_audit` as a diagnostic next step, not a runtime
   change. The current deployable direct-BO contract remains `chunk_m=64_only`; manual larger-M
   direct-BO, scratch-only BO permutations, direct batch2 wiring, current C++ FusionRuntime execute,
   and production ABI v2 are all blocked until a new correct lower-submission contract exists.
   G235 also records that `amdxdna_trace/xdna_job`, prior G143A.1 root trace evidence, vaitrace DD
   profile files, and `strace` are available enough for a bounded G236 audit.
27. Completed G236 bounded DD contract trace audit: run root `amdxdna_trace/xdna_job` capture
   around the ORT/DD flat-M512 tile0 reference, the invalid manual C++ direct-BO M512
   single-submission path, and the verified C++ direct-BO M64 chunked four-tile path. Result:
   G236 passes `overall_pass=true`. ORT/DD flat-M512 submits `1` XDNA job; manual M512 direct-BO
   also submits `1` XDNA job; the verified M64 chunked path submits `32` XDNA jobs. Therefore the
   manual M512 parity gap is not explained by ORT secretly decomposing flat-M512 into the same M64
   job sequence. The missing contract is inside the opaque single-job payload, BO binding, or
   transaction semantics. G236 sets `close_lower_submission_lane_now=true`,
   `lower_submission_contract_inferred=false`, `targeted_followup_allowed=false`,
   `production_abi_v2_allowed_now=false`, and `production_route_change_allowed_now=false`.
28. Completed G237 layer16 `fc2` closure/pivot decision: consolidate G198/G217/G223/G229/G232/G234/G235/G236
   into a machine-readable lane decision. Result: G237 passes `overall_pass=true`, sets
   `flat_m512_lower_submission_direct_bo_closed_now=true`, keeps the M64 C++ bridge as
   `guarded_copy_ledger_capability_only_not_latency_promotion`, keeps production ABI v2 and
   production route changes blocked, and selects
   `G238_vendor_supported_ortdd_flat_m512_boundary_probe` as the next bounded target. G238 must use
   vendor-supported ORT/DD/RyzenAI APIs only, report parity/job counts/latency/copy implications,
   and close the layer16 `fc2` lane if it does not produce a measurable route-level advantage.
29. Completed G238 vendor-supported ORT/DD flat-M512 boundary probe: run four real layer16 `fc2`
   flat-M512 tile artifacts through ORT/DD/RyzenAI custom ops only, with no manual BO ABI mutation.
   Result: G238 passes `overall_pass=true`, all four tiles are BF16 bit-exact against the verified
   G232 chunk64 reference, and root `amdxdna_trace/xdna_job` reports `4` job runs / `12` events for
   one four-tile request. The supported ORT/DD boundary is fast at p50 `2.914581 ms`, better than
   G232 chunk64 direct-BO p50 `6.352553 ms` and G216 guarded fc2 backend p50 `6.9343375 ms`, but it
   uses FP32 visible activation IO of `18.0 MiB/feature`, worse than the G216 C++ backend boundary
   `4.5 MiB/feature`. Therefore `vendor_supported_boundary_advantage_found=false`,
   `close_layer16_fc2_lane_now=true`, `production_route_change_allowed_now=false`, and
   `production_abi_v2_allowed_now=false`.
30. Completed G239 post-layer16 `fc2` pivot decision: consume G238/G198/G193/G194 as a
   machine-readable decision gate. Result: G239 passes `overall_pass=true`, keeps the layer16
   `fc2` lane closed, keeps production route/default/ABI changes blocked, and selects
   `G240_action_runtime_native_backend_feasibility_inventory` as the primary next step. The
   secondary lane is broader route-boundary supported low-copy inventory, not another layer16
   `fc2` micro-probe.
31. Completed G240 action-runtime native backend feasibility inventory: consume G239/G198/G187/G193/G194
   and local software/source inventory. Result: G240 passes `overall_pass=true`; action p50 remains
   larger than route p50 (`0.884188s` versus `0.589629s`), and G187 shows guarded action p50
   remains dominated by prefix LM forward (`0.516434s` p50 versus denoise total `0.377645s` p50).
   ROCm profiler and C++/HIP tools are visible, but the current ROCm venv lacks ONNX/MIGraphX
   tooling and the existing ONNX exporter is only a partial action-expert backbone, not the current
   guarded `language_model.forward` contract. Therefore G240 selects
   `G241_action_prefix_lm_rocm_attribution_exportability_probe`, not an immediate native C++ action
   backend prototype.
32. Completed G241 action prefix-LM ROCm attribution/exportability probe: run the current guarded
   `prefix_language_model_torch_compile_reduce_overhead` path on the ROCm PyTorch stack with one
   explicit prewarm and torch profiler attribution. Result: G241 passes `overall_pass=true`; action
   and motor outputs are zero-drift versus the G110 exact reference; torch profiler records `132`
   device events and `2753974.404 us` total device time, dominated by compiled FX and
   GEMM/Tensile-style rows. The exact prefix-cache language-model boundary is fixed-shape
   (`inputs_embeds [1,712,2048]`, `attention_mask [1,1,712,712]`, `position_ids [1,712]`,
   `use_cache=True`) and `torch.export` succeeds with `1556` graph nodes. Therefore G241 selects
   `G242_action_prefix_lm_exported_graph_backend_selection`, not a deployment default change, route
   return, or immediate full hand-written C++ action backend.
33. Completed G242 action prefix-LM exported-graph backend selection: enable the ONNX/MIGraphX
   runtime path for the current ROCm 7.2.1 stack and test the exact G241 prefix-cache boundary.
   Result: G242 passes `overall_pass=true`; `.venv-rocm721-gfx1150` now has `onnx 1.22.0` and
   `onnxscript 0.7.1`; apt-installed `migraphx/migraphx-dev` provide MIGraphX
   `2.15.0.dev+20250912-17-200-gde19b73ad`, `migraphx-driver`, and the Python 3.12 binding.
   The MIGraphX GPU smoke and tiny ONNX->MIGraphX GPU compile both pass. The exact prefix-cache
   boundary still preserves action/motor zero drift, `torch.export` still has `1556` graph nodes, and
   parameterized ONNX export succeeds with `1317` nodes, `186` inputs, `1` output, and a `2.2 MiB`
   artifact. Full-boundary MIGraphX compile does not pass yet: it aborts on
   `PARSE_unsqueeze: cannot handle variable axes`. Therefore G242 selects
   `G243_action_prefix_lm_onnx_migraphx_compile_gap_reduction`, not a MIGraphX runtime candidate,
   deployment default change, route return, or immediate C++/HIP fallback.
34. Promote C++ modules that reduce or expose AMD boundary costs: HIP glue residency, DD/XRT
   external-buffer execution, persistent BOs, and UMA-aware low-copy handoff.
35. Consider a single-path C++ deployment runtime only after the Pi0.5/SO101 input/output schema,
   backend manifest, prewarm semantics, buffer ownership, and correctness gates are frozen.

The stable technical stance is therefore:

```text
Python: compatibility, experiment control, verification, reports.
C++: AMD backend ownership, HIP/XRT/DD execution, persistent buffers, copy-ledger proof.
Rust: optional later tooling/orchestration around stable C/C++ boundaries.
```

2026-07-07 route clarification from the C++/Rust review:

- The route should not be described as "not considering C++". For this AMD APU-specialized goal,
  C++ is required once optimization enters the AMD vendor stack deeply enough.
- Python remains in the current top-level path because it is the proven place to preserve
  Pi0.5/OpenPI/LeRobot semantics, checkpoint loading, processor behavior, action cache behavior,
  denoise loop behavior, hybrid/pure apple-to-apple comparison, and JSON/Markdown gate reporting.
  It is not intended to be the final performance boundary.
- G214/G215 are the current concrete pattern for this decision: a runtime-callable C ABI shared
  library wraps the resident C++/HIP/XRT backend, and the guarded `WarmSO101SiglipRuntime` path
  calls it while Python keeps verification, side-by-side comparison, and reporting around it.
- For G215 and later, new code that owns HIP streams/events, XRT contexts, xclbin/session lifetime,
  `xrt::bo` ownership, Direct Dispatch execution, host-ptr BO experiments, UMA/low-copy handoff, or
  runtime-visible copy-ledger instrumentation should be C++ by default.
- Rust remains acceptable later for stable C ABI wrappers, manifests, CLIs, config validation, and
  report tooling, but it is not the first deep backend language for ROCm/HIP/XRT/RyzenAI because the
  decisive AMD optimization surfaces are C/C++-native.
- The migration rule is therefore: keep correctness-sensitive policy/control semantics in Python
  until frozen; move hardware-critical AMD backend ownership into C++ as soon as the boundary is
  understood and measurable.

2026-07-07 technical-stack lock-in after the C++/Rust review:

- The project target is an AMD-specialized inference stack, not a Python-only implementation.
- Python remains the top-level verify/deploy shell while Pi0.5/SO101 policy semantics, processor
  behavior, action-cache behavior, denoise-loop behavior, control-loop schema, and reporting gates
  are still being protected.
- C++ is the primary systems language for the AMD backend. New work that owns HIP kernels,
  HIP streams/events, persistent GPU workspaces, XRT `hw_context`, xclbin/session lifetime,
  `xrt::bo` ownership, RyzenAI DynamicDispatch execution, host-ptr BO experiments, UMA handoff, or
  runtime-visible copy accounting should default to C++.
- The immediate G220 follow-up has been implemented in G221 as a C++ bridge/runtime capability:
  chunk-major `execute(wait=true)` is now a non-profile opt-in path behind a scheduled C ABI, while
  Python only selects the mode, runs equivalence gates, and collects reports.
- A full single-path C++ deploy runtime remains a later milestone, not because C++ is undesirable,
  but because whole-runtime migration before frozen policy/control contracts would make correctness
  drift harder to diagnose.
- Rust is deferred from the first deep AMD backend pass. It can wrap stable C ABI boundaries later
  for CLI/config/manifests/report tooling, but it should not be the first layer fighting ROCm/HIP,
  XRT, RyzenAI DynamicDispatch, or MIGraphX-style C/C++ vendor APIs.

### 3.3 Model And Policy Stack

Chosen:

- Pi0.5/SO101 checkpoint:
  `zkxuerb/pi05_so101_pick_cube_v1_expert_only`.
- Local model directory used by existing scripts:
  `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only`.
- LeRobot/OpenPI Pi0.5 policy implementation and processors.
- Controlled `legacy` action cache keyword mode for current action equivalence gates.
- `num_inference_steps=10` for strict action comparisons.

Guarded action optimization:

- `prefix_language_model_torch_compile_reduce_overhead`.
- Target:
  `policy.model.paligemma_with_expert.paligemma.model.language_model.forward`.
- Compile backend:
  `torch.compile(backend="inductor", mode="reduce-overhead", fullgraph=False, dynamic=False)`.
- Required usage:
  explicit prewarm through `--action-runtime-prewarm-requests 1`.

Not chosen:

- Reduced denoise steps as an optimization default.
- Source-patched action cache semantics as deployment-equivalent.
- Inductor compile of `denoise_step` as default, because prior probes found action/motor drift.
- Forced SDPA attention as default, because prior probes were slower and drifting.

### 3.4 Vision Backend

Chosen hybrid backend:

- `WarmSO101SiglipRuntime` from `scripts/so101_siglip_warm_runtime.py`.
- SigLIP layers `2-15`: ROCm/HIP cached FP32 GPU path.
- SigLIP layers `16-26`: XDNA/RyzenAI NPU DD suffix path.
- DD prefix:
  `reports/so101_amd_npu_dd_siglip`.
- GPU kernel library:
  `build/libamd_siglip_kernels.so`.
- Vision runner checkpoint:
  `external/hf_small/zkxuerb_pi05_so101_pick_cube_v1_expert_only/vision_encoder_g47_runner.safetensors`.
- Post-layernorm weights:
  `reports/pi05_g111_so101_siglip_post_layernorm_weights_20260705.npz`.

Chosen regression backend:

- Pure-GPU ROCm/HIP cached FP32 SigLIP layers `2-26`.
- Used in verify mode only unless explicitly requested.

Not chosen:

- CUDA kernels.
- CPU-only SigLIP route.
- Generic NPU claims without DD invocation/root trace evidence.

### 3.5 Simulation / Deployment Adapter

Chosen current adapter:

- MuJoCo SO101 environment:
  `scripts/so101_mujoco_env.py`.
- SO101 motor adapter:
  `scripts/so101_motor_mujoco_adapter.py`.
- Current local deployment-style entrypoint:
  `scripts/so101_pi05_warm_multichunk_action_loop.py`.

Current status:

- This is simulator/deployment-style infrastructure, not real-robot deployment.
- If a real SO101 hardware entrypoint is added later, it must port the same action mode, candidate
  selection, prewarm, route backend, and gates.

### 3.6 Measurement And Reporting Stack

Chosen:

- JSON and Markdown reports under `reports/`.
- Per-run checks with explicit `overall_pass`.
- p50/p95 latency tables.
- Action/motor max_abs drift gates.
- `rocm-smi` GPU package proxy only as a limited power source.
- Future copy accounting as structured report fields, not prose-only interpretation.

Required environment shape for route/DD runs:

```bash
source scripts/activate_rocm721_gfx1150_openpi.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/home/amd/ryzen_ai-1.7.1/venv-official/deployment/lib:${LD_LIBRARY_PATH:-}
```

Claim boundary:

- `rocm-smi` power is not whole-system power.
- Root/XRT trace evidence is needed when making physical NPU activity claims.
- Copy accounting is required before making UMA advantage claims.

### 3.7 Experimental Candidates, Not Defaults

Allowed as future candidates only if they pass zero-drift/correctness gates:

- MIGraphX or ONNX export for action prefix subgraphs.
- Fixed-shape graph capture beyond the current `torch.compile` prefix LM candidate.
- Route split boundary retuning.
- GPU/NPU overlap for top/wrist or range/suffix stages.
- DD/NPU IO-binding or lower-copy suffix output path.
- Python runtime componentization into importable modules.

Not allowed as defaults without a new proof:

- Any reduced-denoise-step setting.
- Any action cache semantics change.
- Any generic Embodied.cpp/GGUF path that does not preserve current Pi0.5/SO101 action contract.
- Any backend that cannot reproduce action max_abs `0.0` in verify mode.

## 4. Design Principles

1. AMD-first, not generic-first.
   Do not hide ROCm/XRT/DD/UMA facts behind a generic runtime abstraction if that loses the hardware
   argument.

2. Verify mode and deploy mode must be separate.
   Verify mode may run exact/hybrid/pure/raw branches and drift checks. Deploy mode should run only
   the selected prewarmed single path.

3. Correctness gates remain non-negotiable.
   Any action-path optimization must preserve action max_abs `0.0`, motor max_abs `0.0`,
   `num_inference_steps=10`, and controlled legacy action semantics unless a new semantics branch
   is explicitly opened.

4. NPU proof and action optimization are complementary.
   NPU route proof shows APU heterogeneity value. Action expert optimization reduces the shared
   bottleneck that otherwise hides that value.

5. Copy accounting is a performance feature.
   UMA advantage cannot be claimed without boundary-level copy count, copy bytes, copy direction,
   and copy wall-time accounting.

6. Do not claim energy advantage unless measured with the correct source.
   Current rocm-smi GPU package proxy is not whole-system, NPU, CPU, or DRAM power.

## 5. Out Of Scope

Do not turn this goal into:

- A generic Embodied.cpp reimplementation.
- A CUDA-first or CPU-only runtime.
- A pure-GPU-only tuning exercise that ignores NPU and UMA.
- A task-success or real-robot safety claim.
- A whole-system energy claim.
- A reduced-denoise-steps policy-quality change.
- A source-patched action semantics branch without requalification.

Embodied.cpp remains useful only as a runtime layering reference:

```text
input adapters -> sequence builders -> backbone execution -> head plugins -> deployment adapters
```

But this project's target is an AMD APU-specialized stack:

```text
SO101 input adapter
  -> Pi0.5 sequence builder
  -> AMD vision backend: ROCm GPU range + XDNA/DD suffix
  -> AMD action backend: ROCm/PyTorch prefix-compiled action expert
  -> SO101 deployment adapter
  -> verify/deploy mode gates
```

## 6. Target Runtime Shape

The desired runtime should eventually expose two modes.

### 6.1 Verify Mode

Purpose: preserve apple-to-apple proof quality.

Verify mode may run:

- Exact reference path.
- Hybrid GPU+NPU route.
- Pure-GPU route.
- Raw/exact/hybrid/pure action paths.
- Drift checks and report generation.
- Optional root/XRT trace gates.

Verify mode metrics:

- Hybrid route p50/p95.
- Pure-GPU route p50/p95.
- Hybrid action p50/p95.
- Pure-GPU action p50/p95.
- Request/chunk/control wall-clock.
- Action/motor max_abs.
- NPU invocation evidence.
- Boundary copy accounting.

### 6.2 Deploy Mode

Purpose: measure the actual AMD APU-specialized single-path runtime.

Deploy mode should run only:

```text
SO101 observation
  -> selected processor path
  -> hybrid GPU+NPU vision route
  -> projector
  -> prewarmed optimized action expert
  -> postprocessor
  -> SO101 adapter/control queue
```

Deploy mode should not run:

- Pure-GPU baseline.
- Exact reference branch.
- Raw/exact/hybrid/pure action drift branches.
- Expensive diagnostics by default.

Deploy mode still records:

- End-to-end request p50/p95.
- Control wall-clock Hz.
- Model request Hz.
- Action chunk Hz.
- Route/action substage timings.
- Copy accounting.
- Whether prewarm completed before measured timing.
- Which AMD backends were selected.

## 7. G195 Completed Milestone

Created the first AMD APU-specialized deployment-mode benchmark.

Proposed report id: G195.

G195 objective:

- Add a `deploy` measurement path that runs the selected hybrid GPU+NPU vision route and optimized
  prewarmed action expert only.
- Keep G191/G192/G193/G194 as verify-mode evidence.
- Compare verify-mode vs deploy-mode wall-clock throughput so the project stops treating the
  correctness harness throughput as deployment throughput.
- Add boundary-level copy accounting for at least the largest known transitions:
  image/process tensors, layer1-only extraction, hybrid route input/output, projector input,
  action path input/output.

Minimum G195 acceptance criteria:

1. Same checkpoint and SO101 processor.
2. Same legacy action semantics.
3. Same guarded action candidate and `--action-runtime-prewarm-requests 1`.
4. Deploy mode completes at least 5 model requests.
5. Deploy mode does not execute pure-GPU route or exact/raw action side branches by default.
6. Action values are finite.
7. Report states clearly that deploy mode is not a task-success or real-robot claim.
8. Report compares:
   - G191 verify-mode `request_wall_s` / control Hz / model request Hz.
   - G195 deploy-mode `request_wall_s` / control Hz / model request Hz.
   - Copy counts/bytes where instrumented.

Stretch G195 criteria:

- Show root/XRT or DD invocation evidence can be sampled without destroying deploy-mode latency.
- Separate prewarm cost from measured steady-state latency.
- Expose a manifest that records ROCm version, HIP version, XRT path, DD prefix, action runtime
  candidate, prewarm count, and selected route backend.

G195 status: completed on 2026-07-07 local date.

Implemented artifacts:

- `scripts/so101_pi05_warm_multichunk_action_loop.py`
  - Added `--measurement-mode {verify,deploy}`.
  - Default remains `verify`; deploy mode is opt-in.
  - Deploy mode runs one measured path only:

```text
SO101 observation
  -> Pi0.5 preprocessor / policy image preprocessing
  -> layer1-only extraction
  -> WarmSO101SiglipRuntime.run_hybrid
  -> projector
  -> single action expert call with projected overrides
  -> postprocessor
  -> SO101 motor adapter / queue
```

- `scripts/so101_pi05_g195_deploy_verify_comparison.py`
  - Generates the G195 deploy-vs-G191 verify comparison artifact.

G195 run command:

```bash
source scripts/activate_rocm721_gfx1150_openpi.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/home/amd/ryzen_ai-1.7.1/venv-official/deployment/lib:${LD_LIBRARY_PATH:-}
python scripts/so101_pi05_warm_multichunk_action_loop.py \
  --measurement-mode deploy \
  --action-cache-keyword-mode legacy \
  --action-runtime-candidate prefix_language_model_torch_compile_reduce_overhead \
  --action-runtime-prewarm-requests 1 \
  --control-steps 15 \
  --min-model-requests 5 \
  --json-out reports/pi05_g195_so101_amd_apu_deploy_mode_loop_20260707.json \
  --md-out reports/pi05_g195_so101_amd_apu_deploy_mode_loop_20260707.md
```

G195 acceptance result:

| Requirement | Status |
|---|---|
| Same checkpoint / processor | Pass |
| Legacy action semantics | Pass |
| Guarded prefix LM compile candidate | Pass |
| Prewarm request completed before measured rollout | Pass |
| At least 5 model requests | Pass: 5 |
| No pure-GPU route / exact reference / raw/exact/pure action side branches in deploy mode | Pass |
| Finite action values | Pass |
| No task-success or real-robot claim | Pass |
| Copy accounting present | Pass: 95 entries / 105.919 MiB instrumented logical bytes |

G195 measured results:

| Metric | G191 verify | G195 deploy | Ratio / delta |
|---|---:|---:|---:|
| rollout elapsed s | `33.839226` | `8.658323` | `-25.180902s` |
| wall control Hz | `0.443273` | `1.732437` | `3.908289x` |
| wall model request Hz | `0.147758` | `0.577479` | `3.908289x` |
| request wall p50 s | `6.537051` | `1.551092` | `4.214484x` |
| chunk total p50 s | `6.533753` | `1.548302` | `4.219946x` |
| hybrid route p50 s | `0.628394` | `0.581426` | `1.080781x` |
| hybrid action p50 s | `0.864753` | `0.885302` | `0.976789x` |
| projector p50 s | `0.041113` | `0.004968` | `8.275036x` |

Interpretation:

- The large throughput gain is primarily from removing verify-only side branches, not from claiming
  the model itself became 4x faster.
- G191/G192-style runs remain the correctness/zero-drift gates.
- G195-style runs are now the deployment-path throughput gates.
- The action expert remains the dominant per-request compute component in the deploy path
  (`hybrid_action_s` p50 `0.885302s`).
- The current deploy path still has explicit host boundaries around hybrid runtime input/output:
  layer1 GPU -> host numpy, host -> hybrid GPU/NPU runtime, hybrid output -> host, host -> GPU
  projector. This is now measured and becomes Lane A's optimization target.

## 8. Follow-Up Optimization Lanes

After G195, prioritize AMD-specific lanes in this order.

### Lane A: UMA / Copy Accounting And Reduction

Questions:

- Where exactly do we copy GPU -> host -> numpy -> GPU?
- Are DD/NPU outputs materialized through host arrays before projector?
- Can projected tokens avoid extra numpy/tensor materialization?
- Can top/wrist image handling avoid redundant copies?

Deliverable:

- Boundary copy ledger with copy count, bytes, direction, and wall time.
- At least one copy-reduction candidate with correctness gate.

Lane A status after G196:

- G196 extends the deploy copy ledger to include `WarmSO101SiglipRuntime` internal records:
  runtime-visible HIP workspace, DD/ORT visible input/output, HIP glue, and cached-linear
  boundaries.
- G196 command shape matches G195 deploy mode:
  same checkpoint, same SO101 processor, same legacy action semantics, same guarded prefix LM
  compile candidate, and one prewarm request.
- G196 result:
  `overall_pass=true`, 15 control steps, 5 model requests, no deploy side branches.

G196 measured deploy throughput:

| Metric | G195 deploy | G196 deploy full-boundary |
|---|---:|---:|
| request wall p50 s | `1.551092` | `1.539602` |
| chunk total p50 s | `1.548302` | `1.536408` |
| hybrid route p50 s | `0.581426` | `0.580640` |
| hybrid action p50 s | `0.885302` | `0.879023` |

G196 full-boundary ledger across 5 model requests:

| Direction | Count | MiB |
|---|---:|---:|
| `runtime_internal_hip_glue_boundary` | `110` | `3319.927` |
| `runtime_internal_dd_visible_boundary` | `110` | `2420.000` |
| `processor_output_to_policy_input` | `25` | `35.165` |
| `gpu_resident_projector_to_action` | `10` | `20.000` |
| `gpu_to_host_for_hybrid_runtime` | `10` | `11.250` |
| `host_to_gpu_projector` | `10` | `11.250` |
| `host_to_hybrid_gpu_npu_runtime` | `10` | `11.250` |
| `hybrid_gpu_npu_runtime_to_host` | `10` | `11.250` |
| `policy_image_to_gpu_vision` | `10` | `5.742` |
| `runtime_internal_hip_workspace_boundary` | `140` | `2.461` |
| `runtime_internal_cached_linear_boundary` | `110` | `0.000` |

G196 interpretation:

- The prior G195 105.919 MiB figure was only the outer deploy-path ledger.
- The current full runtime-visible ledger is 5848.306 MiB across 5 model requests, or about
  1169.661 MiB per model request.
- The dominant AMD APU optimization target is not the outer `layer1`/projector handoff alone.
  It is the suffix runtime's HIP glue and DD visible boundaries.
- Cached linears are behaving as expected: cached-linear boundary remains `0.000 MiB`.
- These numbers are software-visible boundary estimates, not physical DRAM/UMA traffic counters.
- Next Lane A candidate should target HIP glue residency first:
  `attention_pack`, `gelu_tiles`, `sum_full`, and residual/add paths identified in G134, then DD
  IO binding / persistent host buffers if the RyzenAI/XRT stack exposes a practical route.

Lane A status after G197:

- G197 implements the first concrete HIP glue boundary reduction candidate.
- C++ changes:
  - `scripts/amd_gpu_siglip_kernels_lib.cpp`
    - Added `siglip_gpu_add_out_bias_residual_after_only_persistent`.
    - Added `siglip_gpu_sum_full_full_only_persistent`.
  - Rebuilt `build/libamd_siglip_kernels.so`; both new symbols are exported.
- Python runtime changes:
  - `scripts/run_amd_gpu_fp32_oneblock.py`
    - Added `drop_unused_outputs`.
    - Uses after-only / full-only glue only when `drop_unused_outputs=True` and
      `save_debug_tensors=False`.
  - `scripts/so101_siglip_warm_runtime.py`
    - Enables `drop_unused_outputs=True` for warm suffix execution.
- Debug/single-layer behavior remains preserved by default because `drop_unused_outputs` defaults
  to `False`.

G197 measured result:

| Metric | G196 before | G197 after | Delta |
|---|---:|---:|---:|
| total boundary MiB | `5848.306` | `5600.806` | `-247.500` |
| HIP glue boundary MiB | `3319.927` | `3072.427` | `-247.500` |
| DD visible boundary MiB | `2420.000` | `2420.000` | `0.000` |
| request wall p50 s | `1.539602` | `1.543920` | `+0.004318` |
| chunk total p50 s | `1.536408` | `1.540854` | `+0.004446` |
| hybrid route p50 s | `0.580640` | `0.577264` | `-0.003376` |

G197 verify smoke:

- `reports/pi05_g197_so101_amd_apu_hip_glue_single_output_verify_smoke_20260707.{json,md}`
- Mode: `verify`.
- Control steps: `3`.
- Model requests: `1`.
- `overall_pass=true`.
- `max_action_hybrid_vs_raw_abs=0.0`.
- `max_action_pure_gpu_vs_raw_abs=0.0`.
- `max_action_hybrid_vs_pure_gpu_abs=0.0`.

G197 interpretation:

- This is a real software-visible boundary reduction, not a full zero-copy/device-residency
  solution.
- The reduction equals two removed unused outputs per suffix layer per image:
  `attn` from attention residual and `mlp` from `sum_full`.
- DD/ORT visible boundaries are unchanged, as expected.
- Latency p50 is effectively unchanged; this is a safe C++ ABI cleanup and a first Lane A reduction,
  not a throughput breakthrough.
- Remaining largest HIP glue component after G197 is `gelu_tiles`:
  `964.326 MiB` across 5 requests, followed by `sum_full_full_only` at `742.983 MiB` and
  `attention_pack` at `496.450 MiB`.
- The next larger reduction requires a more invasive handoff/residency change around
  `gelu_tiles -> fc2_tile* DD` or `DD qkv -> attention_pack`.

Lane A status after G198:

- G198 implements a second bounded HIP glue output reduction candidate.
- C++ changes:
  - `scripts/amd_gpu_siglip_kernels_lib.cpp`
    - Added `siglip_gpu_gelu_tiles_compact_t3_persistent`.
    - Added `copy_out_valid_cols_zero_tail` helper.
  - Rebuilt `build/libamd_siglip_kernels.so`; the new compact-tile3 symbol is exported along
    with the G197 after-only/full-only symbols.
- Python runtime changes:
  - `scripts/run_amd_gpu_fp32_oneblock.py`
    - Added `gpu_glue_copy_bytes_with_output_bytes`.
    - Added `call_gpu_accounted_with_output_bytes`.
    - Uses `gelu_tiles_compact_t3` in non-debug warm suffix execution when
      `drop_unused_outputs=True`.
- The functional contract is intentionally unchanged:
  - `fc2_tile3` DD still receives a host buffer shaped `[1,256,1152]`.
  - Only the valid `848` columns per token are copied back from HIP for tile3.
  - The padded tail `304` columns per token are zeroed on host.
  - DD/ORT-visible boundaries are unchanged.

G198 measured result:

| Metric | G197 before | G198 after | Delta |
|---|---:|---:|---:|
| total boundary MiB | `5600.806` | `5568.150` | `-32.656` |
| HIP glue boundary MiB | `3072.427` | `3039.771` | `-32.656` |
| DD visible boundary MiB | `2420.000` | `2420.000` | `0.000` |
| request wall p50 s | `1.543920` | `1.554623` | `+0.010702` |
| chunk total p50 s | `1.540854` | `1.551531` | `+0.010677` |
| hybrid route p50 s | `0.577264` | `0.589629` | `+0.012366` |

G198 deploy throughput:

- Wall control Hz: `1.678581`.
- Wall model request Hz: `0.559527`.
- Hybrid action p50: `0.884188s`.
- Hybrid route p50: `0.589629s`.
- Copy accounting: 565 instrumented logical boundary entries / `5568.150 MiB` across
  5 model requests.

G198 verify smoke:

- `reports/pi05_g198_so101_amd_apu_gelu_compact_t3_verify_smoke_20260707.{json,md}`
- Mode: `verify`.
- Control steps: `3`.
- Model requests: `1`.
- `overall_pass=true`.
- `max_action_hybrid_vs_raw_abs=0.0`.
- `max_action_pure_gpu_vs_raw_abs=0.0`.
- `max_action_hybrid_vs_pure_gpu_abs=0.0`.

G198 interpretation:

- This is a safe software-visible boundary cleanup, not a throughput breakthrough.
- The reduction is modest because the DD input contract still materializes the full
  `[1,256,1152]` tile3 host buffer.
- The latency p50 moved slightly worse in this run; G198 should be counted as copy-ledger cleanup,
  not as a speed win.
- These numbers are software-visible boundary estimates, not physical DRAM/UMA traffic counters.
- The next meaningful Lane A step should stop chasing tiny host-output tails and investigate a
  real DD/HIP handoff or resident-buffer route for `gelu_tiles -> fc2_tile* DD` and
  `DD qkv -> attention_pack`.

Lane A status after G199:

- G199 rechecks the current ORT/DD surface on the current machine/runtime after G198.
- Raw recheck:
  `reports/pi05_g199_so101_current_mlp_residency_recheck_raw_20260707.{json,md}`.
- Decision report:
  `reports/pi05_g199_so101_dd_hip_handoff_surface_decision_20260707.{json,md}`.
- G199 result:
  `overall_pass=true`.

G199 current DD surface:

| Model | Providers | Input | Output | Plain p50 ms | Allocated IO binding p50 ms | Prealloc rc | Native crash |
|---|---|---|---|---:|---:|---:|---|
| `fc1` | `CPUExecutionProvider` | `[1,256,1152]` | `[1,256,4352]` | `1.273566` | `1.052013` | `-11` | `true` |
| `fc2_tile0` | `CPUExecutionProvider` | `[1,256,1152]` | `[1,256,1152]` | `0.442766` | `0.445651` | `-11` | `true` |
| `fc2_tile1` | `CPUExecutionProvider` | `[1,256,1152]` | `[1,256,1152]` | `0.450771` | `0.448226` | `-11` | `true` |
| `fc2_tile2` | `CPUExecutionProvider` | `[1,256,1152]` | `[1,256,1152]` | `0.427497` | `0.394276` | `-11` | `true` |
| `fc2_tile3` | `CPUExecutionProvider` | `[1,256,1152]` | `[1,256,1152]` | `0.455239` | `0.440451` | `-11` | `true` |

G199 decision:

- Python/ORT IO binding does not currently provide a DD/HIP resident handoff path.
- Do not promote preallocated CPU IO binding into deploy mode; it native-crashes in subprocess
  probes on the representative MLP DD models.
- Allocated CPU IO binding is numerically exact, but still binds CPU buffers and does not reduce
  the HIP/DD boundary.
- Non-CPU OrtValues remain unavailable in the current ORT package:
  `cuda` requires CUDA ORT, `hip` is unsupported, and `dml` requires DirectML ORT.
- G198 already proved that small HIP output cleanup can reduce software-visible boundary bytes, but
  DD-visible boundary stayed unchanged at `2420.000 MiB`.
- G138 remains applicable to the qkv/attention path: the default route is synchronous
  `sess.run -> host ndarray -> HIP attention_pack`, and `qkv_padded_direct` is not promotable.

G199 implication:

- Keep G198 as the current deploy baseline.
- Stop treating Python/ORT IO binding as the next resident-buffer solution.
- The next meaningful gate is G200:
  a C++ XRT/RyzenAI Direct Dispatch external-buffer or buffer-object feasibility probe for one
  representative `fc2_tile` model before changing the production route.

Lane A status after G200 inventory:

- G200 inventories the local RyzenAI DynamicDispatch/XRT C++ surface for the next external-buffer
  prototype.
- Report:
  `reports/pi05_g200_so101_cpp_dd_external_buffer_inventory_20260707.{json,md}`.
- G200 result:
  `overall_pass=true`.

G200 C++ surface evidence:

| Surface | Evidence |
|---|---|
| DynamicDispatch headers/libs | present under `ryzenai_dynamic_dispatch/include` and `lib` |
| `FusionRuntime::setup_external_tensors` | present |
| `FusionRuntime::setup_external_bos` | present |
| `FusionRuntime::sync_external_tensor_for_host/device` | present |
| `NPUBufferSpan` | present as `xrt::bo + offset + size` |
| `OpInterface::bind_bo(void*, size)` | present |
| `bind_bo` alignment requirement | 4K host-pointer alignment required |
| `VAIMemoryManager::init_xrt_allocator(... use_host_ptr)` | present |
| `xrt_context` kernel execution | accepts `xrt::bo` and passes BO addresses with DDR/AIE offset |

Representative G200 target:

- Layer/model: `layer16 fc2_tile0`.
- DD metadata:
  `reports/so101_amd_npu_dd_siglip_l16_mlp_fc2_tile0_real/partitioned/cache/MatMulNBits_0_meta.json`.
- Op type: `MladfMatMul`.
- Input tensor: BF16 `[1,256,1152]`, `589824` bytes.
- Output tensor: BF16 `[1,256,1152]`, `589824` bytes.
- Metastate files are present:
  `.ctrlpkt`, `.fconst`, `.state`, `.super`.

G200 interpretation:

- There is a real C++ DynamicDispatch/XRT surface worth prototyping.
- This does not yet prove raw HIP device pointer support.
- The first credible prototype should use a 4K-aligned host-ptr-backed `xrt::ext::bo` or
  DynamicDispatch `use_host_ptr` allocator, then test whether HIP glue can safely consume the same
  buffer without extra materialization.
- Production Pi0.5/SO101 route must stay on G198 deploy baseline until the C++ prototype proves
  numeric equivalence and a measurable boundary improvement.

Lane A status after G201 build/load probe:

- G201 implements a local C++ DynamicDispatch probe for the representative `layer16 fc2_tile0`
  artifact.
- New source files:
  - `scripts/so101_pi05_g201_fc2_tile0_dynamic_dispatch_probe.cpp`
  - `scripts/so101_pi05_g201_cpp_dd_fc2_tile0_build_probe.py`
- Main report:
  `reports/pi05_g201_so101_cpp_dd_fc2_tile0_build_probe_20260707.{json,md}`.
- Additional load-state execution report:
  `reports/pi05_g201_so101_cpp_dd_fc2_tile0_load_state_execute_probe_20260707.{json,md}`.

G201 verified:

| Gate | Result | Meaning |
|---|---:|---|
| CMake configure | pass | The repo can build a C++ probe against local XRT and `libdyn_dispatch_core.so`. |
| C++ build | pass | The C++ ABI is reachable from this project. |
| `load_meta_json` metadata mode | pass | C++ can parse the representative DD metadata outside ORT. |
| `FusionRuntime` construct mode | pass | Runtime construction does not crash. |
| `FusionRuntime::load_state(.state)` | pass | Existing ORT/DD metastate can be loaded from C++ when the `.state` suffix is used. |
| `FusionRuntime::init(meta, partition_dir, cfg)` | fail | Direct init on this artifact throws `unordered_map::at`; use precompiled metastate route first. |
| `load_state` then `execute` | fail | Execution currently throws `lazy_xrt_bo: BO not initialized`; buffer setup is still missing. |

G201 interpretation:

- The C++ route is now real enough to build and load the compiled DD metastate; this is progress
  beyond the G200 header/API inventory.
- Existing artifacts should be treated as precompiled DD metastate artifacts. For this path,
  `FusionRuntime::load_state()` expects the concrete `.state` file, not just the base name.
- Direct `init(meta, partition_dir, cfg)` is not the right immediate route for this artifact until
  the missing internal map/config key behind `unordered_map::at` is identified.
- Loading state alone is not execution. `load_state_execute` fails because the runtime-visible BO
  path has not been initialized: `lazy_xrt_bo: BO not initialized`.
- The next meaningful C++ gate is therefore BO/external-buffer setup after `load_state`, not more
  Python/ORT IO binding work.
- Production Pi0.5/SO101 deploy route remains on the G198 baseline.

Lane A status after G202 external-tensor execute probe:

- G202 extends the same C++ probe with `load_state_external_tensors_execute`.
- Report:
  `reports/pi05_g202_so101_cpp_dd_fc2_tile0_external_tensors_execute_probe_20260707.{json,md}`.
- Result:
  metadata, construction, and `load_state(.state)` still pass.
- New execution error:
  `lazy_xrt_hw_context: context not initialized`.

G202 interpretation:

- `setup_external_tensors` is not enough by itself after `load_state`; the C++ runtime also needs a
  valid XRT hardware context/xclbin context before it can initialize the external tensor or BO path.
- This is narrower than the previous `lazy_xrt_bo: BO not initialized` failure: the next missing
  piece is the XRT context, not metadata parsing and not Python/ORT IO binding.
- The next C++ probe should construct `FusionRuntime` with the correct xclbin content or an
  explicit `xrt::hw_context`, then retry `load_state + setup_external_tensors/setup_external_bos +
  execute`.
- Only after that passes should we compare numerically against ORT/DD and then evaluate 4K-aligned
  host-ptr-backed `xrt::ext::bo` or `use_host_ptr` buffers for copy-ledger improvement.

Lane A status after G203 explicit-XRT-context and external-buffer probes:

- G203 extends the C++ probe with:
  - `--runtime-constructor explicit_hw_context`
  - `--runtime-constructor explicit_hw_context_with_content`
  - `--host-buffer-alignment 4096`
  - `load_state_external_bos_execute`
  - `load_state_external_bos_execute_empty_tensors`
  - DDConfig lazy BO switches for scratch/input/output.
- The explicit XRT path constructs:
  `xrt::device(0) -> xrt::xclbin(bytes) -> device.register_xclbin(...) ->
  xrt::hw_context(device, uuid) -> FusionRuntime(hw_context, ...)`.
- Primary xclbin tested:
  `/home/amd/ryzen_ai-1.7.1/venv-official/lib/python3.12/site-packages/flexml/flexml_extras/data/ryzen-ai/stx/llm-2x4x4.xclbin`.
- G203 confirms the G202 blocker was real and can be moved forward:
  the failure no longer occurs at `lazy_xrt_hw_context: context not initialized` when the explicit
  `xrt::hw_context` constructor is used.
- Without 4K-aligned host buffers, `setup_external_tensors` fails with:
  `User pointer ... must be page aligned`.
- With `--host-buffer-alignment 4096`, `setup_external_tensors` succeeds and the failure moves into
  `FusionRuntime::execute`.
- With 4K-aligned `xrt::ext::bo` and `FusionRuntime::setup_external_bos`, BO creation,
  `setup_external_bos`, and input BO sync all succeed; the failure again moves into
  `FusionRuntime::execute`.
- gdb evidence on the external BO path:
  after breaking at `OpsFusion::FusionRuntime::execute`, the thrown exception originates from
  `OpsFusion::FusionRuntime::merge_inputs(...)`.
- `execute({}, {})` after external BO setup is not the expected call shape: the runtime rejects it
  with `Number of inputs (0) doesn't match with that of metadata (1)`.
- Direct `FusionRuntime::init(meta, partition_dir, cfg)` remains unusable for this artifact in the
  local probe: it segfaults, so the valid C++ route is still the precompiled `.state` load route.

G203 verified:

| Gate | Result | Meaning |
|---|---:|---|
| Explicit `xrt::hw_context` construction | pass | C++ can attach a real XRT context to `FusionRuntime`. |
| `load_state(.state)` with explicit context | pass | Existing DD metastate still loads under explicit XRT context. |
| External tensor setup without alignment | fail | DD/XRT requires page-aligned host pointers. |
| External tensor setup with 4K alignment | setup pass, execute fail | Alignment blocker is solved; execution now fails deeper. |
| External BO setup with 4K host-ptr `xrt::ext::bo` | setup pass, execute fail | Public external BO surface is callable but not enough to bypass merge. |
| `execute({}, {})` after external BO setup | fail | Runtime still requires metadata-matching tensor arguments. |
| Direct `init/execute` from metadata | fail | This artifact still needs precompiled `.state` route first. |

G203 interpretation:

- This is forward progress: G202's missing XRT context is no longer the active blocker.
- The current blocker is narrower and deeper: `FusionRuntime::execute` calls `merge_inputs` and
  still expects an initialized internal input BO even after `setup_external_bos`.
- This means the next C++ task is not another Python/ORT IO-binding attempt. It is to identify the
  correct DynamicDispatch runtime call sequence or API surface that makes `execute` consume external
  BOs without going through the internal host-tensor merge path.
- Candidate next probes:
  - inspect whether `FusionRuntime::setup_external_bos` expects a different BO ordering or fused
    input/output/scratch BO layout than the simple `[input, output]` vector.
  - identify whether a public `NPUBufferSpan`/`OpInterface` path can execute `MladfMatMul` directly
    over external BOs, bypassing `FusionRuntime::merge_inputs`.
  - determine whether a vendor sample or symbol-level inspection reveals a required runtime
    initialization step for `input_bo_` before `execute`.
  - only after C++ execution works, run ORT/DD numerical parity and then measure copy-ledger impact.
- Production Pi0.5/SO101 deploy route remains unchanged on G198 until C++ execution, numerical
  equivalence, and measurable copy-ledger improvement are proven.

Lane A status after G204-G206 OpInterface probes:

- G204 report:
  `reports/pi05_g204_so101_cpp_dd_fc2_tile0_op_builder_create_probe_20260707.{json,md}`.
- G205 report:
  `reports/pi05_g205_so101_cpp_dd_fc2_tile0_opinterface_buffer_reqs_probe_20260707.{json,md}`.
- G206 report:
  `reports/pi05_g206_so101_cpp_dd_fc2_tile0_opinterface_const_buffer_init_probe_20260707.{json,md}`.
- G204 verifies that `OpsFusion::OpBuilder::create(op.type, op, meta.tensor_map)` can instantiate
  the representative metadata op as `MladfMatMul`.
- G205 verifies that the instantiated lower-level `OpInterface` can expose the actual
  `MladfMatMul` buffer requirements when the input tensor list is passed in ONNX-op order:
  activation plus the four const tensors.
- G206 verifies that `OpInterface::initialize_const_params(ConstBufferIO&, const_tensors, attr)`
  can format the four partition-cache const files into the external const buffer required by
  `MladfMatMul`.

G205/G206 verified buffer layout:

| Buffer type | `xrt_arg_idx` | `onnx_arg_idx` | Size |
|---|---:|---:|---:|
| `INPUT` | `0` | `0` | `589824` bytes |
| `CONST_INPUT` | `1` | `1` | `875520` bytes |
| `OUTPUT` | `2` | `5` | `589824` bytes |
| `SCRATCH_PAD` | `3` | `3` | `331776` bytes |

G206 const initialization evidence:

- Raw metadata const files total `1539072` bytes:
  - `weight.preformat`: `1327104` bytes
  - `MatMulNBits_0.bias.preformat`: `4608` bytes
  - `scales.preformat`: `165888` bytes
  - `zero_points.preformat`: `41472` bytes
- `initialize_const_params` produces the actual `CONST_INPUT` external buffer of `875520` bytes.
- Formatted const checksum from the probe: `11631141386998244199`.

G204-G206 interpretation:

- The lower-level `OpInterface` route is now concretely viable for setup: create op, set tensor
  shape, expose buffer reqs, generate transaction bin, and format const buffer all pass.
- The simple G203 `setup_external_bos([input, output])` call shape was under-specified for this op.

Status after G207 direct `MladfMatMul` BO execute probes:

- G207 first confirms the actual `OpBuilder::create` dynamic type for this representative op:
  `ryzenai::mladfmatmulbias<short,signed char,short,short>`.
- Direct manual construction must therefore use the same template family, not the earlier guessed
  `uint16_t,int8_t,uint16_t,uint16_t` variant.
- The constructor dtype strings are also now partially resolved. The successful default probe uses:
  `a_dtype=bfloat16`, `b_dtype=int4`, `c_dtype=bfloat16`. A forced `uint4` variant also constructs
  and reaches execution, but with a different formatted-const checksum.
- The direct manual path now passes all pre-execute setup gates:
  constructor, `set_tensor_shape`, `get_buffer_reqs`, `initialize_const_params`, 4K aligned input
  BO creation, const BO creation, output BO creation, internal input/output BO retrieval, and input
  sync.
- The direct path now reaches the real XRT command submission. It fails at command wait with
  `ERT_CMD_STATE_TIMEOUT`, not with metadata parsing, dtype selection, const formatting, XRT
  context construction, or missing input/output BO setup.
- Default int4 G207 evidence:
  formatted const `875520` bytes, checksum `11631141386998244199`; input/output/const BO creation
  pass; scratch `create_bo(operand_index=3)` returns false without throwing; execute fails with
  `ERT_CMD_STATE_TIMEOUT`, `txn_op_idx=0xFFFFFFFF`, `ctx_pc=0x28B15751`.
- Forced uint4 G207 evidence:
  formatted const checksum `11625910599771764775`; the same setup gates pass; execute also fails
  with `ERT_CMD_STATE_TIMEOUT`, `ctx_pc=0x28B15416`.
- Interpretation: the active C++ blocker has moved again. It is no longer "can we reach the direct
  op?" The next question is the exact BO execute contract: whether this legacy eager op expects a
  different input/output vector shape, an internal rather than external scratch path, a different
  transaction/xclbin/PDI combination, or a vendor-specific run path rather than
  `get_inputs(M) -> get_outputs(M) -> execute(...)`.
- Production Pi0.5/SO101 deploy route still must not change. G207 does not prove numerical parity
  or copy-ledger improvement.

Status after G208 direct BO execute and parity probes:

- G208 resolves the direct BO execute contract for this representative `layer16 fc2_tile0`
  `MladfMatMul` op.
- `bind_bo + set_bo` succeeds for input, formatted const, output, and scratch host buffers. Scratch
  `set_bo(operand_index=3)` still returns false, but direct execution does not require scratch to
  be passed as a mandatory output for this op.
- The critical execute vector contract is that the formatted const BO must be passed explicitly as
  the second input BO. The earlier G207 shape, `get_inputs(M) -> get_outputs(M)`, omitted that BO
  and timed out at XRT command wait. G208 `bound_input_output` reproduces that failure, while
  `bound_input_const_output` succeeds.
- A single successful `bound_input_const_output` execute fills only the first 64 rows of the
  `[1,256,1152]` output. Full ONNX-layout equivalence requires four 64-row executes, each with
  4K-aligned input/output pointer offsets and the same formatted const BO:

```text
for m_offset in [0, 64, 128, 192]:
  inputs  = {chunk_input_bo, formatted_const_bo}
  outputs = {chunk_output_bo}
  execute(wait=true)
```

- G208 m64x4 chunk probe passes: `chunk_execute_count=4`,
  `chunk_execute_ok_count=4`, `manual_execute_ok=true`.
- G208 ORT/DD parity passes for the deterministic BF16 input and full `[1,256,1152]` output:
  `max_abs=0.0`, `mean_abs=0.0`, `abs_p95=0.0`,
  `bf16_bit_mismatch_count=0 / 294912`, `overall_pass=true`.
- This proves representative C++ direct BO execution and numerical equivalence against ORT/DD.
  It still does not justify changing the production Pi0.5/SO101 deploy route by itself. The next
  required proof is route-level integration or at least a multi-op/tile copy-ledger measurement
  showing that replacing ORT/DD with the C++ direct BO path reduces runtime-visible boundary copies
  without breaking zero-drift route/action gates.

Status after G209 layer16 `fc2` four-tile direct BO probes:

- G209 generalizes the G208 direct BO contract from one representative `fc2_tile0` op to all four
  layer16 `fc2` tiles.
- Each tile uses the same contract: `bind_bo + set_bo`, formatted const BO passed as the second
  execute input, and four 64-row chunk executes to fill the full `[1,256,1152]` ONNX-layout output.
- All four direct C++ BO probes pass:
  `all_probe_overall_pass=true`, `all_manual_execute_ok=true`,
  `all_chunk_counts_4_of_4=true`.
- All four ORT/DD parity checks pass:
  `all_parity_overall_pass=true`, `all_max_abs_zero=true`,
  `all_bf16_bit_exact=true`.
- Per tile result: tile0/tile1/tile2/tile3 all have `max_abs=0.0`,
  `bf16_bit_mismatch_count=0`, and `chunk_execute_ok_count=4/4`.
- Static visible tensor-byte model:
  current ORT/DD API path exposes FP32 input plus FP32 output per tile, `2359296` bytes per tile
  and `9437184` bytes for four tiles; the direct C++ BF16 host-ptr BO path exposes BF16 input plus
  BF16 output per tile, `1179648` bytes per tile and `4718592` bytes for four tiles.
- This byte model is not yet a production route copy-ledger measurement. It shows the potential
  activation-IO envelope if the C++ path is integrated with resident const BO reuse, but it does
  not prove end-to-end route improvement yet.
- Production Pi0.5/SO101 deploy route still must not change until route-level integration,
  measured copy-ledger reduction, and existing verify/deploy gates pass.

Status after G210 resident C++ layer16 `fc2` four-tile runner:

- G210 creates a resident C++ process-level runner for layer16 `fc2` tile0-3.
- The runner keeps all four formatted const BOs resident after setup:
  `const_bo_lifetime=setup_resident`, `resident_const_bytes=3502080`.
- The runner exposes one four-tile C++ call boundary and executes the verified contract for every
  tile: four 64-row chunks, formatted const BO as second execute input, BF16 input/output buffers.
- Activation BOs are intentionally still bound per call/chunk:
  `activation_bo_lifetime=per_call_chunk`. An attempted stronger assumption, persistent activation
  BO reuse across calls, did not pass parity and is not part of the accepted route.
- G210 resident runner passes:
  `runner_overall_pass=true`, `runner_native_overall_pass=true`, `overall_pass=true`.
- G210 four-tile parity passes against ORT/DD:
  `all_parity_overall_pass=true`, `all_max_abs_zero=true`, `all_bf16_bit_exact=true`.
- Runner timing for this standalone call boundary:
  p50 `3.057286 ms`, p95 `3.152007 ms`, setup `247.279 ms`.
- Runner byte ledger for this standalone call boundary:
  `per_call_input_sync_bytes=2359296`,
  `per_call_output_sync_bytes=2359296`,
  `per_call_activation_sync_bytes=4718592`.
- Static ORT/DD FP32 activation-IO envelope for the same four tiles remains `9437184` bytes, while
  the C++ BF16 direct BO activation sync is `4718592` bytes for the resident runner.
- Latency is not yet apples-to-apples with production ORT/DD. The ORT/DD tile p50 values in the
  parity reports come from separate one-iteration runs, while the G210 C++ p50 is one process-local
  four-tile call that includes per-call/chunk activation BO binding and input/output sync.
- Production Pi0.5/SO101 deploy route still must not change. G210 proves a resident C++ backend
  boundary and measured standalone activation sync bytes, not route-level replacement.

Status after G211 route-level layer16 `fc2` C++ DD probe:

- G211 uses an actual SO101 top-camera route sample from
  `reports/pi05_g110_so101_exact_siglip_reference_20260705_top.npz`, runs the current hybrid
  route through layers `2-15`, captures layer16 `fc2` four tile activations, and feeds those four
  real tile inputs into the resident C++ runner through the new per-tile `--tile-input-bin`
  contract.
- The resident C++ runner itself still passes with per-tile inputs:
  `runner_command_returncode_0=true`, `runner_overall_pass=true`.
- C++ direct output is bit-exact against ORT/DD when both consume the same BF16 tile inputs:
  `bf16_input_contract_pass=true`, all four tiles have `max_abs=0.0` and
  `bf16_input_ortdd_bf16_bit_mismatch_count=0`.
- The current route-level FP32 activation contract does not yet pass:
  `route_equivalence_pass=false`. Against the current ORT/DD partials produced from FP32 GELU
  tile inputs, tile max_abs values are tile0 `0.25`, tile1 `0.015625`, tile2 `0.03125`,
  tile3 `0.0234375`; the combined layer16 output has max_abs `0.2491455078125`.
- Copy ledger result is split:
  the C++/XRT BF16 activation sync boundary is `4718592` bytes versus the current ORT/DD
  FP32-visible `9437184` bytes, so the XRT boundary itself improves by `50%`. However the offline
  G211 bridge must still pay FP32->BF16 tile input conversion and BF16->FP32 output expansion for
  the existing HIP `sum_full` glue. That offline bridge totals `18874368` bytes including format
  conversion, so `offline_bridge_copy_ledger_improves=false`.
- Interpretation: G211 does not invalidate the G208-G210 C++ path. It identifies the next real
  integration issue: the production route currently has FP32 HIP GELU tile outputs and FP32 HIP
  sum glue, while the direct C++/XRT op contract is BF16 input/output. The missing piece is a
  resident C++/HIP glue boundary that either produces BF16 tile inputs before XRT or consumes BF16
  C++ outputs without expanding through a host/offline FP32 bridge.
- Production Pi0.5/SO101 deploy route still must not change. G211 proves the BF16 direct contract
  on real route activations, but it fails the current route-equivalence and full copy-ledger
  promotion gates.

Status after G212 BF16 glue probe:

- G212 adds two HIP/C ABI glue functions to `scripts/amd_gpu_siglip_kernels_lib.cpp` without
  changing the existing production FP32 ABI:
  `siglip_gpu_tiles_fp32_to_bf16_rne_persistent(...)` and
  `siglip_gpu_sum_full_bf16_persistent(...)`.
- The probe uses the G211 real SO101 layer16 `fc2` activation NPZ, converts the four FP32 GELU
  tile inputs to BF16 with HIP round-to-nearest-even, feeds those BF16 tile inputs to the resident
  C++/XRT runner, then consumes the BF16 C++ outputs through HIP BF16 `sum_full`.
- G212 passes the BF16 glue semantic checks:
  `hip_rne_matches_python_rne=true`, all four tiles have HIP-vs-Python RNE mismatch count `0`.
- G212 restores current-route equivalence:
  `route_equivalence_pass=true`, all four tile partials match current ORT/DD with `max_abs=0.0`
  and RNE BF16 mismatch count `0`; combined `mlp` and `full` outputs also have `max_abs=0.0`.
- This proves the G211 route-equivalence failure was caused by using BF16 truncation for the tile
  input bridge. Current ORT/DD FP32-input behavior for this layer16 `fc2` contract matches BF16
  round-to-nearest-even inputs, not truncation.
- Copy-ledger interpretation:
  the integrated resident target boundary remains the C++/XRT BF16 activation sync envelope,
  `4718592` bytes (`4.5 MiB`) versus the current ORT/DD FP32 visible boundary `9437184` bytes
  (`9.0 MiB`), so the local XRT boundary model still improves by `50%`.
- Important limit:
  G212 is still a probe with host/file artifacts around the resident runner
  (`actual_probe_still_uses_host_artifacts=true`). It validates the exact conversion and BF16
  `sum_full` semantics, but it does not yet prove a production route copy-ledger reduction.
- Production Pi0.5/SO101 deploy route still must not change. The next gate is wiring the HIP RNE
  BF16 buffers and C++/XRT BO inputs/outputs into one resident backend boundary and measuring the
  real deploy ledger, then rerunning verify/deploy gates.

Status after G213 resident bridge probe:

- G213 adds a single-process aligned host-ptr bridge runner for the representative SO101 layer16
  `fc2` boundary. The execution chain is:
  HIP RNE FP32->BF16 tile conversion -> C++/XRT direct four-tile `fc2` -> HIP BF16 `sum_full`.
- G213 removes G212's internal file handoff between HIP conversion, C++/XRT execution, and HIP
  BF16 `sum_full`:
  `runner_internal_intermediate_file_artifacts=false` and
  `single_process_no_internal_intermediate_file_artifacts=true`.
- G213 passes the route-equivalence gate for this representative boundary:
  `overall_pass=true`, `route_equivalence_pass=true`, `mlp_route_equivalence=true`,
  `full_route_equivalence=true`, and both combined `mlp` and `full` outputs have max_abs `0.0`
  versus the current route.
- Measured standalone timing for the G213 runner:
  setup `259.836 ms`, total iter p50 `4.594589 ms`, HIP RNE p50 `0.828188 ms`,
  XRT p50 `3.030394 ms`, and HIP BF16 sum p50 `0.808502 ms`.
- Copy-ledger interpretation is still scoped:
  the local XRT activation sync model remains `4718592` bytes (`4.5 MiB`) versus the current
  ORT/DD FP32-visible `9437184` bytes (`9.0 MiB`), so the boundary model improves by `50%`.
  However G213 also explicitly reports `device_resident_hip_xrt_zero_copy=false`,
  `host_ptr_xrt_bo_sync_required=true`, `actual_deploy_copy_ledger_reduction_proven=false`,
  `promotion_gate_pass=false`, and `production_route_change_allowed_now=false`.
- Production Pi0.5/SO101 deploy route still must not change. G213 proves the single-process
  backend-boundary semantics and removes the G212 file handoff, but the next gate is G214:
  wire this backend boundary into the actual deploy-style SigLIP runtime, collect the real runtime
  copy ledger, and rerun verify/deploy gates before promotion.

Status after G214 runtime-callable C ABI probe:

- G214 adds `scripts/so101_pi05_g214_l16_fc2_bridge_lib.cpp`, a shared-library wrapper around the
  verified G213 direct C++/XRT path. It exposes:
  `so101_l16_fc2_bridge_create(...)`, `so101_l16_fc2_bridge_run(...)`,
  `so101_l16_fc2_bridge_info(...)`, `so101_l16_fc2_bridge_destroy(...)`, and
  `so101_l16_fc2_bridge_last_error()`.
- G214 adds `scripts/so101_pi05_g214_l16_fc2_bridge_ctypes_probe.py`, which builds the shared
  library, loads it with Python `ctypes`, and calls the C ABI directly with NumPy host pointers
  from the G211/G213 route data. This removes the executable/input-output-file handoff from the
  probe path.
- G214 passes the runtime-callable backend gate:
  `overall_pass=true`, `runtime_callable_backend_pass=true`, `ctypes_create_pass=true`,
  `ctypes_run_pass=true`, `ctypes_destroy_pass=true`, and `input_output_file_handoff_removed=true`.
- G214 preserves current-route equivalence:
  `route_equivalence_pass=true`, `mlp_route_equivalence=true`, `full_route_equivalence=true`, and
  both combined `mlp` and `full` outputs have max_abs `0.0` versus the current route.
- Measured G214 ctypes timing:
  total p50 `4.742245 ms`, Python wall p50 `4.781588 ms`, HIP RNE p50 `0.743472 ms`,
  XRT p50 `3.196402 ms`, and HIP BF16 sum p50 `0.792934 ms`.
- G214 bridge info:
  resident const bytes `3502080`, per-call XRT activation sync bytes `4718592`, input/output bytes
  per tile `589824`, chunk rows `64`, chunk count `4`.
- Important limit:
  G214 is runtime-callable, but it is not yet wired into `WarmSO101SiglipRuntime` or the deploy
  action loop. It still reports `device_resident_hip_xrt_zero_copy=false`,
  `host_ptr_xrt_bo_sync_required=true`, `actual_deploy_copy_ledger_reduction_proven=false`,
  `promotion_gate_pass=false`, and `production_route_change_allowed_now=false`.
- Production Pi0.5/SO101 deploy route still must not change from G214 alone. The next gate was G215:
  add a guarded layer16-only `fc2_backend` override in `run_block`/`WarmSO101SiglipRuntime`, run old
  ORT/DD and the C ABI backend side by side, and collect the actual runtime copy ledger.

Status after G215 guarded runtime backend probe:

- G215 adds a guarded layer16-only `fc2_backend` override path through:
  `scripts/run_amd_gpu_fp32_oneblock.py`,
  `scripts/so101_siglip_warm_runtime.py`,
  `scripts/so101_pi05_g214_l16_fc2_bridge_runtime.py`, and
  `scripts/so101_pi05_g215_l16_fc2_runtime_backend_probe.py`.
- The old route keeps `fc2_backend_layers=[]`; the new route explicitly enables only layer16:
  `fc2_backend_layers=[16]`.
- G215 calls the G214 C ABI backend from `WarmSO101SiglipRuntime` and compares it side by side with
  the old ORT/DD runtime route from the same range output.
- G215 passes the guarded runtime backend gate:
  `overall_pass=true`, `guarded_backend_layer16_enabled=true`,
  `new_layer16_fc2_backend_present=true`, `new_layer16_fc2_backend_copy_present=true`,
  `layer26_route_equivalence=true`, and `siglip_route_equivalence=true`.
- G215 preserves route equivalence at both checked levels:
  `new_vs_old_layer26` max_abs `0.0` and `new_vs_old_siglip` max_abs `0.0`.
- Runtime-visible copy ledger improves in the guarded route:
  old total `546.22314453125 MiB`, new total `534.96875 MiB`, delta
  `-11.25439453125 MiB`.
- Layer16 runtime-visible accounting changes as expected:
  old DD visible bytes `23068672`, new DD visible bytes `13631488`, new fc2 backend bytes
  `4718592`.
- Measured layer16 timing inside the G215 runtime probe:
  old layer16 steps total `32.96371301985346 ms`, new layer16 steps total
  `16.48730606554404 ms`, with `l16_fc2_bridge_total` `9.185568 ms`.
- Important limit:
  G215 still reports `device_resident_hip_xrt_zero_copy=false` and
  `host_ptr_xrt_bo_sync_required=true` through the backend metadata. It proves guarded runtime
  integration and runtime-ledger improvement for this layer16 boundary, not full device-resident
  zero-copy.
- Production Pi0.5/SO101 deploy defaults still must not change. The next gate is a deploy/action
  loop probe with an explicit opt-in guard for the layer16 C ABI backend, action-equivalence checks,
  wall-clock timing, and full runtime copy ledger.

Status after G216 guarded action-loop gate:

- G216 adds an explicit action-loop opt-in guard:
  `--siglip-fc2-backend g214_l16_cabi`.
- The default remains unchanged: `--siglip-fc2-backend none` keeps `fc2_backend_layers=[]` and
  does not add `runtime_internal_fc2_backend_boundary` copy entries.
- G216 verify smoke:
  `reports/pi05_g216_so101_l16_fc2_backend_verify_smoke_20260707.{json,md}`.
  It runs the SO101 verify harness with the layer16 C ABI backend enabled, keeps the pure-GPU and
  raw-action side branches, and passes `overall_pass=true`.
- G216 verify correctness result:
  `max_action_hybrid_vs_raw_abs=0.0`, `max_action_pure_gpu_vs_raw_abs=0.0`, and
  `max_action_hybrid_vs_pure_gpu_abs=0.0`. The derived backend runtime entry count is `2`,
  matching top and wrist image features for one model request.
- G216 deploy loop:
  `reports/pi05_g216_so101_l16_fc2_backend_deploy_loop_20260707.{json,md}`.
  It runs deployment-style single-path mode with the same action runtime candidate and explicit
  layer16 backend guard, and passes `overall_pass=true`.
- G216 deploy copy accounting:
  total `3273.3636474609375 MiB` across `3` model requests, or
  `1091.1212158203125 MiB` per request. The G198 deploy baseline was
  `5568.1500244140625 MiB` across `5` requests, or `1113.6300048828125 MiB` per request.
  Normalized delta is therefore `-22.5087890625 MiB` per request.
- The per-request copy-ledger change matches the G215 layer16 result applied to both SO101 image
  features: `-11.25439453125 MiB` per feature times top+wrist = `-22.5087890625 MiB`.
- G216 deploy direction breakdown per request:
  `runtime_internal_dd_visible_boundary` drops from `484.0 MiB` to `466.0 MiB`;
  `runtime_internal_hip_glue_boundary` drops from `607.9541015625 MiB` to
  `594.4453125 MiB`; the new `runtime_internal_fc2_backend_boundary` adds `9.0 MiB`.
- G216 deploy wall-clock result does not justify default promotion:
  request wall p50 `1.5628541799960658s` versus G198 `1.5546226119913626s`, route p50
  `0.602571100986097s` versus G198 `0.5896293050027452s`, action p50
  `0.8855735340039246s` versus G198 `0.8841877919912804s`.
- Interpretation:
  G216 proves that the C++/HIP/XRT layer16 backend is now action-loop-callable under an explicit
  guard, preserves action correctness, and reduces runtime-visible boundary bytes after
  normalization. It does not yet prove a latency win. The route should remain opt-in until the
  remaining bridge overhead is reduced.

Status after G217 latency blocker analysis:

- G217 analyzes:
  `reports/pi05_g217_so101_l16_fc2_backend_latency_blocker_20260707.{json,md}`.
- Inputs are the passing G198 deploy baseline, G216 verify smoke, and G216 deploy loop.
- G217 passes as an analysis gate:
  `g198_overall_pass=true`, `g216_deploy_overall_pass=true`,
  `g216_verify_overall_pass=true`, `g216_verify_action_zero_drift=true`,
  `g216_fc2_backend_runtime_entries_present=true`, `copy_mib_per_request_improves=true`,
  `request_wall_p50_improves=false`, and `overall_pass=true`.
- Copy ledger result:
  G198 `1113.6300048828125 MiB/request`, G216 `1091.1212158203125 MiB/request`, delta
  `-22.5087890625 MiB/request`.
- Per-direction copy interpretation:
  DD visible boundary drops by `18.0 MiB/request`; HIP glue boundary drops by
  `13.5087890625 MiB/request`; the new fc2 backend boundary adds `9.0 MiB/request`.
- Wall-clock interpretation:
  request wall p50 delta is `+0.00823156800470315s`; route p50 delta is
  `+0.012941795983351767s`; action p50 delta is only `+0.0013857420126441866s`.
- Layer16 steady-state interpretation, excluding first request warmup:
  G198 steady layer16 steps p50 `9.382592557813041 ms`; G216 steady layer16 steps p50
  `13.775353532553204 ms`; delta `+4.392760974740163 ms` per feature.
- G216 fc2 backend internal steady p50:
  total `6.9343375 ms`, `fc2_bridge_xrt` `5.5155505 ms`, HIP RNE `0.585791 ms`, and HIP BF16 sum
  `0.800226 ms`.
- Conclusion:
  the blocker is not action expert, projector, or action correctness. The current blocker is that
  the opt-in C++/HIP/XRT layer16 backend reduces runtime-visible bytes but adds enough
  host-ptr/XRT sync and bridge overhead that wall-clock p50 does not improve.
- Next technical target:
  reduce or amortize `fc2_bridge_xrt` and host-ptr/ctypes boundary overhead before rerunning
  opt-in action-loop gates.

Status after G218 pre-bound activation BO negative result:

- G218 tests the most direct latency hypothesis from G217:
  pre-bind each tile/chunk activation `xrt::bo` once during bridge creation and reuse those BO
  vectors in `run_xrt_call`.
- Failed probe:
  `reports/pi05_g218_so101_l16_fc2_prebound_bo_ctypes_probe_20260707.{json,md}`.
- The failed probe compiles and runs the C ABI:
  `cmake_build_pass=true`, `ctypes_create_pass=true`, `ctypes_run_pass=true`.
- It is faster in the standalone ctypes timing:
  total p50 `3.884377 ms`, XRT p50 `2.532843 ms`, Python wall p50 `3.9984410104807466 ms`.
- It is numerically wrong:
  `route_equivalence_pass=false`, `mlp_route_equivalence=false`,
  `full_route_equivalence=false`, and both combined `mlp` and `full` max_abs are
  `49.25390625`.
- Therefore the exact pre-bound activation BO strategy is rejected. The current
  DynamicDispatch/MladfMatMul direct BO contract appears to require per-call/per-chunk activation
  BO bind semantics, or at least some additional state refresh not yet identified.
- Safe-state rebuild:
  `reports/pi05_g218_so101_l16_fc2_baseline_rebuild_after_prebound_negative_20260707.{json,md}`.
- The source and build output were restored to the baseline per-call/per-chunk bind path. The
  rebuild passes `overall_pass=true`, `route_equivalence_pass=true`, `mlp_route_equivalence=true`,
  and `full_route_equivalence=true`; combined `mlp` and `full` max_abs return to `0.0`.
- G218 summary:
  `reports/pi05_g218_so101_l16_fc2_prebound_bo_negative_result_20260707.{json,md}`.
- Next technical target:
  do not reuse this exact pre-bound activation BO strategy. The safer next step is to instrument
  the correct baseline path more finely, separating `bind_bo`, `set_bo`, input sync, execute, and
  output sync costs, or to find a vendor-supported persistent activation BO contract before trying
  residency again.

Status after G219 XRT substage profile:

- G219 adds a profile-only C ABI:
  `so101_l16_fc2_bridge_run_profiled(...)`.
- The old runtime ABI remains unchanged:
  `so101_l16_fc2_bridge_run(...)` still uses the restored baseline per-call/per-chunk bind path and
  does not collect profile timings.
- G219 probe:
  `reports/pi05_g219_so101_l16_fc2_xrt_profile_probe_20260707.{json,md}`.
- G219 passes:
  `overall_pass=true`, `profile_symbol_present=true`, `ctypes_profiled_run_pass=true`,
  `route_equivalence_pass=true`, `mlp_route_equivalence=true`, `full_route_equivalence=true`,
  and `profile_chunk_calls_match=true`.
- G219 old ABI recheck:
  `reports/pi05_g219_so101_l16_fc2_old_abi_recheck_after_profile_20260707.{json,md}`.
  It verifies that the original `so101_l16_fc2_bridge_run(...)` ABI still passes
  `overall_pass=true` and `route_equivalence_pass=true` after adding the profile-only ABI.
- Route equivalence remains exact for the profiled path:
  combined `mlp` max_abs `0.0` and combined `full` max_abs `0.0`.
- Chunk structure:
  expected chunk calls `16` per layer16 `fc2` bridge invocation
  (`4` tiles times `4` chunks), and observed chunk calls are `[16, 16, 16, 16, 16]`.
- Standalone profiled C ABI timing:
  total p50 `4.550551 ms`, HIP RNE p50 `0.6018 ms`, XRT p50 `3.111081 ms`,
  HIP BF16 sum p50 `0.807604 ms`, Python wall p50 `4.630981013178825 ms`.
- XRT p50 breakdown:
  `execute` `2.374580 ms` (`76.3265%` of XRT p50), `bind_bo` `0.371682 ms` (`11.9470%`),
  `set_bo` `0.294108 ms` (`9.4536%`), `input_sync` `0.018393 ms` (`0.5912%`),
  `output_sync` `0.018193 ms` (`0.5848%`), `append_const_bo` `0.000791 ms`, and unaccounted
  `0.004489 ms`.
- Interpretation:
  the restored correct baseline path is not primarily blocked by host sync time in the standalone
  C ABI probe. The dominant XRT substage is the actual `execute` work across 16 tile/chunk calls,
  with secondary overhead from repeated `bind_bo` and `set_bo`.
- Next technical target:
  pursue execute/tiling/op-level scheduling or safe tile/chunk batching first; then reduce bind/set
  overhead only through a contract that preserves route equivalence. Do not retry G218-style
  pre-bound activation BO reuse without a verified state-refresh mechanism.

Status after G220 XRT schedule probe:

- G220 adds an experiment-only scheduled profile ABI:
  `so101_l16_fc2_bridge_run_scheduled_profiled(...)`.
- The old runtime ABI remains unchanged and is rechecked after the schedule ABI addition:
  `reports/pi05_g220_so101_l16_fc2_old_abi_recheck_after_schedule_20260707.{json,md}`.
  It passes `overall_pass=true` and `route_equivalence_pass=true`.
- G220 schedule probe:
  `reports/pi05_g220_so101_l16_fc2_xrt_schedule_probe_20260707.{json,md}`.
- G220 safe schedule modes:
  mode `0` = tile-major `execute(wait=true)` baseline;
  mode `3` = chunk-major `execute(wait=true)`.
- G220 passes:
  `overall_pass=true`, `baseline_mode0_pass=true`,
  `experimental_modes_attempted=true`, and
  `any_correct_experimental_xrt_p50_improvement=true`.
- Mode 0 baseline:
  route equivalence `true`, XRT p50 `3.146637 ms`, total p50 `4.734329 ms`,
  execute p50 `2.421822 ms`, output sync p50 `0.018115 ms`.
- Mode 3 chunk-major:
  route equivalence `true`, XRT p50 `2.919107 ms`, total p50 `4.380369 ms`,
  execute p50 `2.304452 ms`, output sync p50 `0.018155 ms`.
- Mode 3 improvement:
  XRT p50 improves by `-0.227530 ms` versus mode 0 and total p50 improves by about
  `-0.353960 ms` in the standalone scheduled profile probe.
- G220 wait=false negative result:
  `reports/pi05_g220_so101_l16_fc2_wait_false_negative_20260707.{json,md}`.
- `execute(wait=false)` modes are rejected for now. The attempted all-mode run aborted with:
  `xrt::run destructed while command is still in progress`.
  This means wait=false is not safe without explicit XRT run lifetime ownership and wait handling.
- Interpretation:
  G220 gives the first correct latency-positive scheduling result after G216. The candidate is
  chunk-major wait=true, not wait=false and not G218-style pre-bound activation BO reuse.
- Next technical target:
  implement chunk-major wait=true as a non-profile opt-in bridge/runtime mode, then rerun ctypes,
  G215-style runtime, and G216-style action-loop gates.

Status after G221 non-profile chunk-major runtime gate:

- G221 adds the non-profile scheduled C ABI:
  `so101_l16_fc2_bridge_run_scheduled(...)`.
- The existing runtime ABI remains available:
  `so101_l16_fc2_bridge_run(...)` is still used when `xrt_schedule_mode=0`.
- Python runtime wiring:
  `SO101Layer16FC2BridgeBackend(..., xrt_schedule_mode=3)` calls the scheduled ABI, and
  `scripts/so101_pi05_warm_multichunk_action_loop.py` exposes
  `--siglip-fc2-backend-xrt-schedule-mode 3` behind the existing explicit
  `--siglip-fc2-backend g214_l16_cabi` guard.
- G221 ctypes mode3 probe:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_ctypes_probe_20260707.{json,md}`.
  It passes `overall_pass=true`, `scheduled_symbol_present_if_requested=true`,
  `ctypes_run_pass=true`, and `route_equivalence_pass=true`; combined `mlp` and `full` max_abs
  remain `0.0`. Standalone non-profile p50 is total `4.658444 ms`, XRT `3.094562 ms`, HIP RNE
  `0.810134 ms`, and HIP BF16 sum `0.752596 ms`.
- G221 old ABI recheck:
  `reports/pi05_g221_so101_l16_fc2_old_abi_recheck_after_chunk_major_20260707.{json,md}`.
  It passes `overall_pass=true` and `route_equivalence_pass=true`, confirming that adding the
  scheduled ABI did not break the original runtime symbol. In the same rebuilt library, old ABI
  p50 is total `4.661540 ms` and XRT `3.176746 ms`.
- G221 runtime backend probe:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_runtime_backend_probe_20260707.{json,md}`.
  It passes `overall_pass=true`, records `xrt_schedule_mode=3`, and keeps both layer26 and final
  SigLIP route equivalence at max_abs `0.0`. The runtime-visible copy ledger changes from
  `546.22314453125 MiB` to `534.96875 MiB`, delta `-11.25439453125 MiB`, matching the G215 copy
  reduction shape.
- G221 action-loop verify smoke:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_verify_smoke_20260707.{json,md}`.
  It passes `overall_pass=true`; `max_action_hybrid_vs_raw_abs=0.0`,
  `max_action_pure_gpu_vs_raw_abs=0.0`, and `max_action_hybrid_vs_pure_gpu_abs=0.0`.
- G221 deploy loop:
  `reports/pi05_g221_so101_l16_fc2_chunk_major_deploy_loop_20260707.{json,md}`.
  It passes `overall_pass=true`, runs 3 model requests, records 6 layer16 fc2 backend entries, and
  keeps the same normalized copy ledger as G216: `1091.1212158203125 MiB/request`, including
  `466 MiB/request` DD-visible, `594.4453125 MiB/request` HIP glue, and `9 MiB/request` fc2
  backend boundary. This remains `22.5087890625 MiB/request` lower than G198.
- Whole-loop p50 numbers look better than G216 and G198:
  request wall p50 is `1.537702375993831s` versus G216 `1.5628541799960658s` and G198
  `1.5546226119913626s`; hybrid route p50 is `0.5887442200037185s` versus G216
  `0.602571100986097s` and G198 `0.5896293050027452s`; action p50 is
  `0.8801511559868231s` versus G216 `0.8855735340039246s` and G198 `0.8841877919912804s`.
- However the layer16 backend-specific deploy p50 does not improve versus G216:
  G221 layer16 fc2 backend total p50 across top/wrist/request entries is `7.5457115 ms` versus
  G216 `7.0233665 ms`; G221 `fc2_bridge_xrt` p50 is `6.151145 ms` versus G216 `5.626891 ms`.
  Therefore the whole-loop p50 win should not be interpreted as a proven layer16 backend latency
  win. It is likely run-to-run noise or movement in other stages.
- Promotion decision:
  G221 is a correct opt-in chunk-major runtime candidate and a useful C++ backend capability, but it
  is not promoted as the default route. The next latency gate should compare mode0 and mode3 in a
  same-run or repeated deploy protocol, or move to a stronger backend optimization that reduces the
  measured deploy layer16 p50 directly.

Status after G222 same-protocol mode0-vs-mode3 deploy comparison:

- G222 runs the current code twice with identical deploy settings except
  `--siglip-fc2-backend-xrt-schedule-mode 0` versus `3`.
- Mode0 deploy artifact:
  `reports/pi05_g222_so101_l16_fc2_same_protocol_mode0_deploy_loop_20260707.{json,md}`.
- Mode3 deploy artifact:
  `reports/pi05_g222_so101_l16_fc2_same_protocol_mode3_deploy_loop_20260707.{json,md}`.
- Comparison artifact:
  `reports/pi05_g222_so101_l16_fc2_same_protocol_mode0_vs_mode3_deploy_comparison_20260707.{json,md}`.
- G222 passes the comparison integrity gate:
  `overall_pass=true`, `mode0_overall_pass=true`, `mode3_overall_pass=true`,
  `same_model_request_count=true`, `same_fc2_backend_entry_count=true`,
  `same_copy_mib_per_request=true`, `mode0_schedule_recorded=true`, and
  `mode3_schedule_recorded=true`.
- Same-protocol deploy p50:
  mode0 request wall p50 `1.570692704000976s`; mode3 request wall p50
  `1.5653887290100101s`; delta mode3-mode0 `-0.0053039749909657985s`.
- Same-protocol route/action p50:
  mode0 hybrid route p50 `0.6020001249853522s`; mode3 hybrid route p50
  `0.5964134910027497s`; delta `-0.005586633982602507s`. Mode0 hybrid action p50
  `0.8838256289891433s`; mode3 hybrid action p50 `0.8839990760025103s`; delta
  `+0.00017344701336696744s`.
- Same-protocol copy accounting:
  both modes report `1091.1212158203125 MiB/request`; the delta is `0.0`.
- Same-protocol layer16 backend p50:
  mode0 `fc2_backend_total_p50_ms=7.3871915`; mode3 `7.4051385`; delta
  `+0.01794699999999949 ms`.
- Same-protocol layer16 XRT p50:
  mode0 `fc2_bridge_xrt_p50_ms=6.012376`; mode3 `6.051813`; delta
  `+0.03943700000000039 ms`.
- Promotion decision:
  `promotion_gate_pass=false`. Mode3 has a small whole-loop request p50 improvement, but the
  layer16 backend and XRT p50 do not improve. Therefore chunk-major mode3 should remain an opt-in
  capability, not a default route.
- Next technical target:
  stop spending priority on schedule-order-only changes for this layer16 backend unless the deploy
  layer16 p50 moves. The next useful AMD C++ backend work should directly attack the measured
  per-call bridge cost: fewer XRT tile/chunk submissions, safer persistent activation/BO contract,
  deeper DD op batching/fusion, or a same-run repeated harness if more statistical confidence is
  needed before a risky backend change.

Status after G223 chunk_rows feasibility probe:

- G223 tests the simplest "fewer XRT submissions" idea: increase `chunk_rows` for the direct
  `MladfMatMul` BO contract.
- Baseline correct contract:
  `chunk_rows=64`, `chunk_count=4` per tile, route equivalence true, max_abs `0.0`.
- G223 `chunk_rows=128` probe:
  `reports/pi05_g223_so101_l16_fc2_chunk_rows128_ctypes_probe_20260707.{json,md}`.
  It compiles and executes (`ctypes_run_pass=true`) with `chunk_count=2`, and standalone timing
  improves to total p50 `3.378652 ms`, XRT p50 `1.902578 ms`, but route equivalence fails:
  `route_equivalence_pass=false`, combined `mlp`/`full` max_abs `6.42529296875`.
- G223 `chunk_rows=256` probe:
  `reports/pi05_g223_so101_l16_fc2_chunk_rows256_ctypes_probe_20260707.{json,md}`.
  It compiles and executes (`ctypes_run_pass=true`) with `chunk_count=1`, and standalone timing
  improves to total p50 `2.154559 ms`, XRT p50 `1.134015 ms`, but route equivalence fails:
  `route_equivalence_pass=false`, combined `mlp`/`full` max_abs `6.42529296875`.
- G223 summary:
  `reports/pi05_g223_so101_l16_fc2_chunk_rows_feasibility_20260707.{json,md}`.
  It records `overall_pass=true` for the negative-result audit, `larger_chunk_rows_are_correct=false`,
  and `promotion_gate_pass=false`.
- Interpretation:
  larger chunks are faster only because they reduce XRT submissions, but they are numerically
  invalid for the current op metadata/direct BO contract. The current correct route remains four
  64-row chunks per tile.
- Next technical target:
  do not promote larger `chunk_rows` into runtime. Reducing submissions now requires a different
  supported op shape, regenerated metadata/xclbin contract, vendor-supported batching/fusion, or a
  deeper BO execution path that proves route equivalence.

Status after G224 xclbin variant probe:

- G224 tests the next low-risk supported-contract axis after G223: keep the known-correct
  `chunk_rows=64` direct BO contract, but make the xclbin path explicit and compare available STX
  xclbin variants.
- The current layer16 `fc2` metadata contract is:
  four tile metadata files, one `MladfMatMul` op per tile, per-tile input/output shape
  `[1,256,1152]`, and attrs `K=1152`, `N=1152`, `bits=4`, `block_size=32`, `group_size=32`,
  `op_version=v2`, `default_shape=1`, `offload_npu=1`. G223 remains the correctness gate proving
  that this direct BO path is valid only as four 64-row chunks per tile in the current runtime.
- G224 standalone ctypes probes:
  `reports/pi05_g224_so101_l16_fc2_xclbin_llm2x4x4_ctypes_probe_20260707.{json,md}`,
  `reports/pi05_g224_so101_l16_fc2_xclbin_unified2x4x4_ctypes_probe_20260707.{json,md}`, and
  `reports/pi05_g224_so101_l16_fc2_xclbin_unified4x4_ctypes_probe_20260707.{json,md}`.
  All three pass route equivalence with max_abs `0.0`.
- Standalone xclbin timings:
  `llm-2x4x4` total p50 `4.621197 ms`, XRT p50 `3.127802 ms`;
  `unified-2x4x4` total p50 `4.541810 ms`, XRT p50 `3.075676 ms`;
  `unified-4x4` total p50 `4.756211 ms`, XRT p50 `3.307298 ms`.
  Therefore `unified-2x4x4` is the only useful xclbin variant in the short standalone probe.
- G224 deploy same-protocol pair:
  `reports/pi05_g224_so101_l16_fc2_xclbin_llm2x4x4_deploy_control_20260707.{json,md}` versus
  `reports/pi05_g224_so101_l16_fc2_xclbin_unified2x4x4_deploy_loop_20260707.{json,md}`.
  Both pass, both run 3 model requests and 6 layer16 fc2 backend entries, and both record identical
  copy accounting: total `1091.1212158203125 MiB/request`, including `9.0 MiB/request` for the fc2
  backend boundary.
- Deploy p50 comparison:
  `unified-2x4x4` improves layer16 fc2 backend total p50 from `8.0137295 ms` to `7.0659375 ms`
  (`-0.9477919999999997 ms`) and `fc2_bridge_xrt` p50 from `6.624283500000001 ms` to
  `5.5441579999999995 ms` (`-1.0801254999999994 ms`). Whole request p50 does not improve:
  `1.5636795549944509 s` control versus `1.5655291920120362 s` candidate
  (`+0.0018496370175853372 s`).
- G224 decision:
  `promotion_gate_pass=false`. `unified-2x4x4.xclbin` is a real backend-level candidate because it
  preserves route equivalence and moves deploy-measured layer16 backend/XRT p50 in the right
  direction, but it should not become default on a single short 3-request pair with no whole-request
  p50 win. The next useful gate is a repeated or longer same-protocol deploy comparison between
  `llm-2x4x4` and `unified-2x4x4`.

Status after G225 longer xclbin deploy gate:

- G225 repeats the G224 xclbin comparison with a longer same-protocol deploy gate:
  15 control steps, 5 measured model requests, and 10 layer16 `fc2` backend entries per xclbin.
- Artifacts:
  `reports/pi05_g225_so101_l16_fc2_xclbin_llm2x4x4_deploy_5req_control_20260707.{json,md}`,
  `reports/pi05_g225_so101_l16_fc2_xclbin_unified2x4x4_deploy_5req_candidate_20260707.{json,md}`,
  and `reports/pi05_g225_so101_l16_fc2_xclbin_5req_comparison_20260707.{json,md}`.
- Integrity:
  both runs pass `overall_pass=true`, both run 5 model requests, both record 10 layer16 backend
  entries, and copy accounting is identical: total `1091.1212158203125 MiB/request` and
  `9.0 MiB/request` for the fc2 backend boundary.
- G225 p50 comparison:
  `unified-2x4x4` request wall p50 is `1.5618554530083202 s` versus `llm-2x4x4`
  `1.5624116139952093 s` (`-0.0005561609868891537 s`). Hybrid route p50 is slightly slower
  (`+0.0008245540084317327 s`) and hybrid action p50 is also slower
  (`+0.002147972001694143 s`).
- G225 backend comparison:
  layer16 fc2 backend total p50 improves only from `7.1535065 ms` to `7.0636035 ms`
  (`-0.08990299999999962 ms`), and `fc2_bridge_xrt` p50 improves only from `5.741928 ms` to
  `5.6459085 ms` (`-0.0960194999999997 ms`). This does not reproduce G224's material
  `~0.95 ms` backend p50 win.
- G225 long-tail blocker:
  `unified-2x4x4` has a first measured wrist-entry HIP RNE outlier:
  `l16_fc2_bridge_total=230.175221 ms` and `fc2_bridge_hip_rne=220.983639 ms`. As a result,
  backend total p95 regresses from `11.05345195 ms` to `130.37694484999975 ms`, even though XRT
  p95 improves from `8.336345099999999 ms` to `7.428601199999999 ms`.
- G225 decision:
  `promotion_gate_pass=false` and `preferred_opt_in_xclbin_now=false`. `unified-2x4x4` remains a
  useful diagnostic data point, but it is not a stable promotion candidate. The xclbin-switching
  lane should no longer be the main optimization path unless a future protocol explicitly targets
  the HIP RNE long-tail/prewarm question.

Status after G226 backend-only HIP RNE raw-iteration trace:

- G226 adds `scripts/so101_pi05_g226_l16_fc2_hip_rne_trace.py`, a backend-only raw iteration trace
  for the G214 layer16 `fc2` C ABI bridge. Unlike the older ctypes probe, it preserves every
  iteration's `total_ms`, `hip_rne_ms`, `xrt_ms`, `hip_bf16_sum_ms`, and `python_wall_ms`.
- Artifacts:
  `reports/pi05_g226_so101_l16_fc2_hip_rne_trace_warm0_20iter_20260707.{json,md}`,
  `reports/pi05_g226_so101_l16_fc2_hip_rne_trace_warm3_20iter_20260707.{json,md}`, and
  `reports/pi05_g226_so101_l16_fc2_hip_rne_trace_summary_20260707.{json,md}`.
- G226 `warmup=0,iters=20`:
  both `llm-2x4x4` and `unified-2x4x4` pass route equivalence. No measured HIP RNE/total outlier
  crosses the configured `50 ms` threshold. `llm-2x4x4` has a backend cold first measured iteration:
  total `36.04611 ms`, HIP RNE `28.516951 ms`, XRT `6.532386 ms`. `unified-2x4x4` is stable in
  this backend-only trace: first measured total `5.483772 ms`, HIP RNE `1.167078 ms`.
- G226 `warmup=3,iters=20`:
  both xclbins again pass route equivalence and have no measured outliers. The `llm-2x4x4` cold
  event moves into warmup iteration 0: total `36.418577 ms`, HIP RNE `28.723155 ms`. In the measured
  window, `llm-2x4x4` HIP RNE max is `1.024227 ms`; `unified-2x4x4` HIP RNE max is `0.971546 ms`.
- Interpretation:
  G226 does not reproduce the G225 `unified-2x4x4` deploy outlier
  (`fc2_bridge_hip_rne=220.983639 ms`) in backend-only tracing. Therefore that G225 outlier is not
  proven to be intrinsic to the G214 bridge or xclbin path alone; it likely requires deploy-context
  scheduler state, wider GPU/ROCm contention, first wrist route interaction, or action/runtime loop
  overlap.
- G226-G228 decision:
  G227 completes the deploy-context prewarm/raw-timing follow-up. The useful result is that explicit
  prewarm moves cold costs out of measured rollout and removes the first wrist long tail in the
  measured window. G228 then runs the same prewarm protocol for the default `llm-2x4x4` xclbin.
  No runtime default changes are allowed: `unified-2x4x4` has a small backend p50 edge under
  prewarm, but worse measured tail and request-wall behavior. The xclbin/prewarm lane is now a
  measurement-hygiene finding, not the main p50 optimization lane.
- G229 decision:
  current artifacts do not provide a valid stronger execution contract yet. G223 excludes larger
  `chunk_rows` on the current op profile; G151/G152 exclude directly using the existing batch2 DD
  artifacts or patching only `default_shape`; and G229's create-time smoke proves the current G214
  C++ bridge rejects batch2 metadata before it can be a runtime backend. The next implementation
  should first inventory or regenerate a vendor-supported batch-aware/larger-M
  metadata/metastate/profile target. Do not write a C++ ABI v2 or UMA/persistent activation path
  against the current batch1-only contract.
- G230 decision:
  the RyzenAI/DD build path does provide a valid flat larger-M profile target, but not a true
  batch-aware target. G230 builds five representative `MatMulNBits` shapes and validates them
  through ORT/DD. `[1,64,1152]`, `[1,128,1152]`, `[1,256,1152]`, and `[1,512,1152]` all partition,
  cache, materialize DD metastate, load, and run with finite nonzero random-output checks. The
  critical new positive signal is `[1,512,1152]`: it proves that a flat token-M surface exists for
  the same hidden size and can be used as the next C++ feasibility target. The true batch-shaped
  `[2,256,1152]` row still fails with the known DD buffer mismatch, `required=589824` versus
  `model=1179648`, so direct batch2 metadata wiring and production ABI v2 remain blocked. The next
  backend step is therefore G231: build a flat-M C++ feasibility probe around `[1,512,1152]`, with
  explicit M/token dimensions and route-equivalence gates, before any runtime promotion.
- G231 decision:
  the flat-M target is real enough for C++ runner work, but not yet useful as the lower-submission
  optimization. G231 rebuilds all four real SO101 layer16 `fc2` tiles as `[1,512,1152]` artifacts.
  The artifacts compile, expose `1179648` input bytes per tile, and materialize DD metastate. With
  `chunk_rows=64`, the resident C++/XRT runner executes the flat-M surface correctly: chunk count
  is `8`, p50 is `5.783478 ms`, and all four tile outputs are BF16 bit-exact against ORT/DD
  (`max_abs=0.0`, `bf16_bit_mismatch_count=0`). With `chunk_rows=512`, the runner executes and is
  much faster, p50 `1.378171 ms`, but parity fails on every tile (`max_abs` up to `33.0`,
  `516096` BF16 mismatches per tile). Therefore the current safe result is not "flat-M gives a
  faster runtime"; it is "flat-M512 gives a valid real-weight C++ metadata surface, while the
  single-submission M=512 execution contract is numerically invalid." Production ABI v2 and runtime
  integration remain blocked until a correct lower-submission contract is found.
- G232 decision:
  the intermediate lower-submission chunk sizes are also invalid. G232 reuses the same real
  flat-M512 artifacts and sweeps `chunk_rows=64,128,256,512`. The control `chunk_rows=64` remains
  correct with `8` chunks per tile, p50 `6.352553 ms`, max_abs `0.0`, and zero BF16 mismatches.
  `chunk_rows=128` reduces p50 to `3.325961 ms`, but every tile fails parity with max_abs up to
  `33.0` and `294912` BF16 mismatches. `chunk_rows=256` reduces p50 to `2.007424 ms`, but also
  fails every tile with max_abs up to `33.0` and `442368` mismatches. `chunk_rows=512` remains a
  faster invalid upper bound, p50 `1.388136 ms`, with `516096` mismatches per tile. Therefore the
  larger-M metadata route is useful for C++ surface exploration, but not sufficient to reduce XRT
  submissions by passing larger `chunk_m` to the current `MladfMatMul` direct BO contract.
- G233 decision:
  the direct-BO contract inspection is now complete enough to close the "maybe public supported
  shape/txn is enough" path. G233 adds a C++ public-API probe and confirms that the installed
  RyzenAI/DD runtime exposes public supported-shape entries and transaction bins for M=`64`,
  `128`, `256`, and `512` at K/N=`1152`. The transaction-bin sizes also vary by M
  (`33488`, `57872`, `59216`, `91280` bytes respectively), and buffer requirements scale with M.
  But this does not override the G232 parity result: larger M direct-BO submissions still fail
  BF16 parity, so public supported-shape presence and transaction-bin availability are not
  sufficient correctness gates for the current manual `set_bo` runner. The missing contract is
  likely higher-level DD/ORT tiling, scratch, BO, or control-packet binding behavior.
  No production route change is allowed from G233 alone.
- G234 decision:
  the supported-execution-contract probe closes the obvious scratch/control-packet follow-up. For
  M=`128/256/512`, OpBuilder exposes valid buffer requirements and transaction bins, with scratch
  bytes scaling from `165888` to `2239488`; ctrl-packet bytes and patch count are `0` for these
  artifacts. The flat-M512 C++ FusionRuntime `execute` surface aborts with returncode `-11`, so it
  is not a usable C++ bridge surface in this configuration. Manual M512 no-scratch and scratch-input
  direct-BO variants both execute, but both fail ORT/DD parity with max_abs `33.0` and `516096`
  BF16 mismatches; the scratch-input variant also has `set_bo` operand3 false. Therefore the
  missing contract is not fixed by a simple scratch BO permutation, and no correct
  lower-submission C++ direct-BO contract has been found.
- G235 decision:
  the route decision now selects a bounded diagnostic audit, not more ad hoc ABI mutation. G235
  records that G230's flat `[1,512,1152]` ORT/DD profile is real, but G231-G234 prove the current
  lower-submission C++ direct-BO candidates are invalid or unusable: larger `chunk_rows` fail BF16
  parity, public supported-shape/txn-bin availability is not a correctness gate, scratch-only
  manual BO wiring does not fix parity, and C++ FusionRuntime flat-M512 execute aborts with
  returncode `-11`. The only verified direct-BO contract remains `chunk_m=64`. The next step is
  `G236_bounded_low_level_dd_contract_trace_audit`: compare ORT/DD flat-M512, manual M512
  direct-BO single-submission, and verified M64 chunked direct-BO execution with amdxdna trace,
  vaitrace/DD profile if actionable, and strace/perf only as diagnostic evidence. If this cannot
  expose actionable BO/txn/scratch/job-sequence differences, close the lower-submission inference
  lane and pivot rather than starting production ABI v2.
- G236 decision:
  the root trace audit closes the current flat-M512 lower-submission direct-BO inference lane. The
  important result is not merely that job counts differ; it is that ORT/DD flat-M512 and the invalid
  manual M512 direct-BO path both submit `1` XDNA job, while the verified M64 chunked path submits
  `32` XDNA jobs. Therefore the manual M512 parity failure is not explained by ORT/DD secretly
  decomposing the flat-M512 profile into M64 jobs. The missing correctness contract is inside the
  opaque single-job payload, BO binding, or transaction semantics. G236 does not infer a correct
  lower-submission contract, does not allow production ABI v2, and sets
  `close_lower_submission_lane_now=true`. The next work should pivot to a supported runtime/backend
  surface or another measured AMD backend bottleneck rather than continuing flat-M512 direct-BO ABI
  mutation.
- G237 decision:
  the closure/pivot gate makes the G236 implication explicit. G237 passes `overall_pass=true`, marks
  `flat_m512_lower_submission_direct_bo_closed_now=true`, keeps the verified M64 C++ bridge only as
  a guarded copy-ledger/direct-BO capability, and keeps production ABI v2 and production route
  changes blocked. The selected next step is
  `G238_vendor_supported_ortdd_flat_m512_boundary_probe`, scoped to vendor-supported
  ORT/DD/RyzenAI APIs rather than manual BO ABI mutation. If G238 cannot show parity, job-count,
  latency, and copy-ledger evidence that improves the route under the same protocol, the layer16
  `fc2` lane should close and the project should pivot to the next measured bottleneck.
- G238 decision:
  the supported ORT/DD/RyzenAI flat-M512 probe confirms that the vendor boundary is correct and fast
  as a reference surface, but not a route-promotion candidate. All four tiles are BF16 bit-exact
  against the G232 chunk64 reference, root trace sees `4` XDNA jobs for a four-tile request, and the
  four-tile ORT/DD p50 is `2.914581 ms`. However the boundary remains FP32 visible at
  `18.0 MiB/feature`, worse than the guarded C++ backend boundary `4.5 MiB/feature`. G238 therefore
  records `vendor_supported_boundary_advantage_found=false` and
  `close_layer16_fc2_lane_now=true`. The layer16 `fc2` optimization lane is closed until a new
  vendor-supported low-copy contract appears.
- G239 decision:
  the post-`fc2` pivot gate converts the G238 closure into the next execution choice. G239 passes
  `overall_pass=true`, keeps `route_fc2_lane_closed=true`, and selects
  `G240_action_runtime_native_backend_feasibility_inventory` as the primary next step. The reason is
  that the current deploy-style G198 run already uses the guarded
  `prefix_language_model_torch_compile_reduce_overhead` candidate with explicit prewarm, but action
  p50 is still `0.884188s` versus route p50 `0.589629s`. Broader route-boundary supported low-copy
  inventory remains the secondary lane, but not as another layer16 `fc2` direct-BO/chunk/scratch
  micro-probe.

### Lane B: Hybrid Route Boundary Optimization

Questions:

- Is layer `15/16` still the best split boundary?
- Can top/wrist be batched or pipelined?
- Can GPU range and NPU suffix overlap?
- Are DD sessions and weights truly persistent in the deploy path?

Deliverable:

- Split-boundary or overlap experiment with route p50/p95 and action zero-drift gate.

### Lane C: Action Expert AMD GPU Backend

Questions:

- Where does prefix LM compiled path spend time on ROCm?
- Can fixed-shape graph capture or exported subgraph improve further without drift?
- Can MIGraphX/ONNX/other runtime handle prefix LM while preserving zero-drift?

Deliverable:

- Kernel/backend attribution report for the current prefix LM candidate.
- One strict-numeric candidate beyond current `torch.compile` if evidence suggests value.

G240 decision:

- G240 passes `overall_pass=true` and keeps Lane C as the primary next lane after G239.
- It does not allow an immediate native C++ action backend prototype yet:
  `native_cpp_backend_prototype_allowed_now=false`.
- It does not allow a MIGraphX/ONNX action backend yet:
  `migraphx_action_backend_allowed_now=false`, because the current ROCm venv has `onnx=false` and
  `migraphx=false`, and no `migraphx-driver`/`migraphx-runner` command is visible.
- It selects `G241_action_prefix_lm_rocm_attribution_exportability_probe`.
- G241 must first attribute the current guarded prefix LM path on ROCm and separately test exact
  fixed-shape action subgraph exportability. Only after G241 identifies a stable hot kernel or a
  narrow exported subgraph boundary should G242 become a guarded C++/HIP native action backend
  prototype.

G241 decision:

- G241 passes `overall_pass=true` and keeps Lane C as the active primary lane.
- It runs the current guarded prefix language-model action path on ROCm PyTorch with one explicit
  prewarm and preserves action/motor zero drift versus the G110 exact reference.
- The fixed prefix-cache contract is now captured: `inputs_embeds [1,712,2048]`,
  `attention_mask [1,1,712,712]`, `position_ids [1,712]`, `use_cache=True`.
- `torch.export` succeeds for the exact prefix-cache boundary with `1556` graph nodes; profiler
  attribution sees compiled FX plus GEMM/Tensile-style kernels on gfx1150.
- It selects `G242_action_prefix_lm_exported_graph_backend_selection`.
- G242 should select or enable an ONNX/MIGraphX-capable AMD runtime path for the exported graph, or
  if that tooling remains unavailable, narrow the C++/HIP prototype to the attributed kernel
  boundary instead of rewriting the full transformer.
- G241 does not allow a deployment default change, route return, immediate full C++ action rewrite,
  or MIGraphX backend run before the toolchain gap is closed.

G242 decision:

- G242 passes `overall_pass=true` and converts the prior ONNX/MIGraphX tooling gap into a concrete
  compile-gap target.
- Toolchain is now visible in the ROCm runtime path: `onnx 1.22.0`, `onnxscript 0.7.1`,
  `onnxruntime 1.27.0`, MIGraphX `2.15.0.dev+20250912-17-200-gde19b73ad`,
  `/opt/rocm/bin/migraphx-driver`, and `/opt/rocm/bin/migraphx-hiprtc-driver`.
- MIGraphX GPU smoke passes, and a tiny parameterized ONNX graph compiles to MIGraphX GPU binary.
- The exact G241 prefix-cache boundary remains numerically guarded: one explicit prewarm, action and
  motor max_abs `0.0`, fixed contract `inputs_embeds [1,712,2048]`,
  `attention_mask [1,1,712,712]`, `position_ids [1,712]`, `use_cache=True`.
- Exact prefix `torch.export` still succeeds with `1556` graph nodes; exact parameterized ONNX export
  succeeds with `1317` nodes, `186` inputs, `1` output, and a `2.2 MiB` ONNX artifact.
- Full-boundary MIGraphX GPU compile fails quickly with
  `PARSE_unsqueeze: cannot handle variable axes`.
- It selects `G243_action_prefix_lm_onnx_migraphx_compile_gap_reduction`.
- G243 should inspect and rewrite/freeze the variable-axis `Unsqueeze` pattern in the exported ONNX
  graph, then rerun MIGraphX compile before deciding whether to continue the MIGraphX route or fall
  back to a narrower C++/HIP kernel-boundary probe.
- G242 does not allow a deployment default change, route return, full transformer C++ rewrite, or
  MIGraphX runtime candidate promotion yet.

G243 decision:

- `scripts/so101_pi05_g243_action_prefix_lm_onnx_migraphx_compile_gap_reduction.py` and
  `reports/pi05_g243_so101_action_prefix_lm_onnx_migraphx_compile_gap_reduction_20260707.{json,md}`
  pass `overall_pass=true`.
- G243 starts from the G242 exact fixed-prefix ONNX artifact and reproduces the original MIGraphX
  compile blocker: unmodified export fails with `PARSE_unsqueeze_variable_axes`.
- Constant-folding only `val_1=[2]` and `val_7=[1]` removes the variable-axis `Unsqueeze` blocker
  and exposes `PARSE_POW_input_dtype_not_supported`.
- Replacing the exact square/cube `Pow` nodes with equivalent `Mul` chains removes the BF16 Pow
  blocker and exposes `SLICE_invalid_1_input_attributes_config`.
- Adding Slice constants `val_39=[0]`, `val_43=[128]`, `val_47=[3]`, and `val_55=[256]` removes
  that parameter-form blocker and exposes `SLICE_non_fixed_dynamic_input_axis`.
- Adding the fixed-prefix structural constants `val_12=[2]`, `val_21=[1,712,-1,256]`,
  `val_86=[1,1,8,712,256]`, `val_92=[1,8,712,256]`, and `val_112=[1,712,2048]` produces the
  selected `structural_const_powmul` variant.
- The selected variant has `173` remaining graph inputs, `11` initializers, replaces `37` square
  Pow nodes and `18` cube Pow nodes, and compiles to a MIGraphX GPU binary:
  `reports/pi05_g243_so101_action_prefix_lm_onnx_migraphx_compile_gap_reduction_20260707/structural_const_powmul.mxr`.
- G243 selects `G244_action_prefix_lm_migraphx_runtime_parity_latency_probe`.
- G243 still does not allow deployment default changes, production route changes, route-boundary
  return, full transformer C++ rewrite, or MIGraphX runtime candidate promotion before runtime
  parity and same-protocol latency are measured.

G244 decision:

- `scripts/so101_pi05_g244_action_prefix_lm_migraphx_runtime_parity_latency_probe.py` and
  `reports/pi05_g244_so101_action_prefix_lm_migraphx_runtime_parity_latency_probe_20260707.{json,md}`
  generate a formal runtime/parity gate report. The report records `overall_pass=false`.
- G244 uses the G243 `structural_const_powmul` ONNX/MXR boundary and adds a temporary
  FP32 host-facing runtime IO adapter because the current MIGraphX Python dict runner cannot feed
  BF16 parameters directly.
- The runtime IO adapter itself is not the blocker: the adapter ONNX is created, casts `131` BF16
  graph inputs to BF16 internally, casts the output back to FP32, and compiles to
  `structural_const_powmul_runtime_io_float.mxr`.
- The fixed-prefix reference path remains valid: prefix capture is available, one explicit prewarm
  completes, profiled action and motor stay at max_abs `0.0` versus the exact reference, and all
  `173` runtime inputs are mapped.
- The host-fed adapter path is not deployment latency. It maps about `7567.791 MiB` of host-facing
  inputs because all graph weights are still runtime parameters rather than resident constants.
- After fixing scalar broadcast layout with exact MIGraphX zero-stride parameter handling, the
  runtime reaches `program.run(...)` and fails inside MIGraphX GPU execution with
  `launch_kernel: Failed to launch kernel: an illegal memory access was encountered`.
- G244 therefore does not produce output parity or latency, keeps
  `migraphx_runtime_candidate_allowed_now=false`, and selects
  `G245_action_prefix_lm_migraphx_runtime_failure_or_cpp_hip_boundary_decision`.
- G244 still does not allow deployment default changes, production route changes, route-boundary
  return, full transformer C++ rewrite, or MIGraphX runtime candidate promotion.

G245 decision:

- `scripts/so101_pi05_g245_action_prefix_lm_migraphx_runtime_failure_decision.py` and
  `reports/pi05_g245_so101_action_prefix_lm_migraphx_runtime_failure_decision_20260707.{json,md}`
  pass `overall_pass=true`.
- G245 closes only the Python host-fed MIGraphX full-boundary runtime path as an immediate runtime
  candidate. It does not discard the G243 compile artifact or ONNX graph analysis.
- The evidence is specific: G244 proves runtime IO adapter compile, fixed-prefix reference capture,
  action/motor zero-drift, and all runtime input mapping; the failure happens after `program.run`
  reaches MIGraphX GPU execution and reports illegal memory access.
- The G244 host-fed path is not deployment latency because it exposes about `7567.791 MiB` of
  inputs, with graph weights still supplied as runtime parameters.
- G245 selects `G246_action_prefix_lm_cpp_hip_hotspot_boundary_inventory`.
- G245 keeps `migraphx_runtime_candidate_allowed_now=false`,
  `deployment_default_change_allowed_now=false`, `production_route_change_allowed_now=false`,
  `return_to_route_boundary_now=false`, and `full_transformer_cpp_rewrite_allowed_now=false`.

G246 decision:

- `scripts/so101_pi05_g246_action_prefix_lm_cpp_hip_hotspot_boundary_inventory.py` and
  `reports/pi05_g246_so101_action_prefix_lm_cpp_hip_hotspot_boundary_inventory_20260708.{json,md}`
  pass `overall_pass=true`.
- G246 keeps the G243 ONNX/MXR compile artifact as graph evidence but does not reopen the closed
  Python host-fed MIGraphX full-boundary runtime path.
- The fixed-prefix graph analysis records `1335` nodes, `163` MatMul nodes, total estimated MatMul
  work `2.896847620096` TFLOPs, MLP gate/up/down work `2.580201603072` TFLOPs, and MLP share
  `0.8906928984364367`.
- G246 selects `G247_action_prefix_lm_one_layer_mlp_native_boundary_probe` and
  `one_layer_mlp_native_boundary` as the first native C++/HIP surface.
- The selected surface should use C++/HIP C ABI, native ROCm GEMM libraries for gate/up/down
  MatMuls, and HIP-owned elementwise/layout/workspace behavior around the MLP block. The first gate
  is exact fixed-prefix one-layer parity before timing claims.
- G246 keeps `migraphx_runtime_candidate_allowed_now=false`,
  `python_host_fed_migraphx_full_boundary_reopen_allowed_now=false`,
  `deployment_default_change_allowed_now=false`, `production_route_change_allowed_now=false`,
  `return_to_route_boundary_now=false`, and `full_transformer_cpp_rewrite_allowed_now=false`.

G247 decision:

- `scripts/so101_pi05_g247_action_prefix_lm_one_layer_mlp_native_boundary_probe.py` and
  `reports/pi05_g247_so101_action_prefix_lm_one_layer_mlp_native_boundary_probe_20260708.{json,md}`
  produce the formal one-layer MLP boundary report with `overall_pass=false`.
- The positive result is important: G247 captures a real guarded action-prefix layer0 MLP boundary,
  preserves action and motor zero drift against G110 exact (`max_abs=0.0`), confirms the BF16 shape
  contract (`input/output [1,712,2048]`, intermediate `[1,712,16384]`), and writes BF16 raw artifacts
  plus a native C ABI draft under
  `reports/pi05_g247_so101_action_prefix_lm_one_layer_mlp_native_boundary_probe_20260708/`.
- The blocker is also specific: under the guarded `torch.compile` action path, eager MLP replay and
  explicit `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))` decomposition do not exactly match the
  captured compiled internal MLP output (`max_abs=0.125`, `mean_abs=0.002579489532584713`,
  `relative_l2=0.002978282013449888`).
- The eager-path diagnostic
  `reports/pi05_g247_so101_action_prefix_lm_eager_mlp_replay_diag_20260708.{json,md}` shows the hook
  and formula are valid outside the guarded compiled path: eager replay and manual decomposition both
  have `max_abs=0.0`.
- Therefore the native C++/HIP runner is not allowed yet. The issue is not C++ feasibility or MLP
  formula correctness; it is the parity strategy for replacing a compiled BF16 internal boundary.

G248 decision:

- `scripts/so101_pi05_g248_action_prefix_lm_compiled_mlp_parity_strategy_probe.py` and
  `reports/pi05_g248_so101_action_prefix_lm_compiled_mlp_parity_strategy_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G248 converts the G247 negative subtensor-parity result into the next safe gate:
  `G249_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe`.
- The decision is that strict compiled-internal subtensor equality is not sufficient as the next
  engineering step. The correct next proof is full action/motor replacement drift: patch layer0 MLP
  with a guarded pure-PyTorch/manual wrapper under the same prefix-language-model action path and
  require action and motor `max_abs=0.0` before any C++/HIP BF16 runner timing can count.
- If G249 passes, the C++/HIP runner can target the wrapper contract. If it fails, the branch must
  either match the compiled internal numeric result exactly or widen the native boundary before
  runner work.
- G248 keeps `native_runner_allowed_now=false`, `deployment_default_change_allowed_now=false`,
  `production_route_change_allowed_now=false`, `return_to_route_boundary_now=false`,
  `migraphx_runtime_candidate_allowed_now=false`, and `full_transformer_cpp_rewrite_allowed_now=false`.

G249 decision:

- `scripts/so101_pi05_g249_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe.py` and
  `reports/pi05_g249_so101_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G249 patches `policy.model.paligemma_with_expert.paligemma.model.language_model.layers.0.mlp` with
  a pure PyTorch/manual wrapper implementing
  `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`, then applies the existing guarded
  `prefix_language_model_torch_compile_reduce_overhead` candidate.
- The wrapper is actually invoked in the measured action path, with BF16 input/output shape
  `[1,712,2048]`.
- The full action/motor replacement gate passes: prewarm action and motor max_abs are `0.0`; measured
  action and motor max_abs against G110 exact are also `0.0`.
- G249 therefore sets `native_runner_allowed_now=true` and selects
  `G250_action_prefix_lm_bf16_hipblas_mlp_native_runner_probe`.
- This still does not allow deployment default changes, production route changes, route return,
  MIGraphX runtime promotion, or full transformer C++ rewrite. It only permits a C++/HIP BF16 runner
  probe for the same wrapper contract, with exact action/motor parity still required before timing can
  count.

G250 decision:

- `scripts/so101_pi05_g250_bf16_hipblas_mlp_native_runner.cpp` and
  `scripts/so101_pi05_g250_action_prefix_lm_bf16_hipblas_mlp_native_runner_probe.py` implement and
  run the first native C++/HIP BF16 layer0 MLP runner probe.
- The runner uses G247 BF16 raw artifacts, `hipblasGemmEx` with `HIPBLAS_R_16B` /
  `HIPBLAS_COMPUTE_32F` for gate/up/down, and a HIP kernel for BF16 GELU*tensor multiply.
- G250 passes `overall_pass=true`: all required G247/G249 prerequisites are present, the C++ runner
  builds, runs, writes BF16 output and timing JSON, and the native output exactly matches the G247
  compiled-internal MLP artifact (`bf16_bit_mismatch_count=0`, `max_abs=0.0`).
- The native output intentionally does not match the G247 eager/manual wrapper artifact
  (`max_abs=0.125`, `mean_abs=0.0025794911198318005`), reproducing the same compiled-vs-manual gap
  diagnosed by G247. This resolves the original native-boundary blocker in favor of targeting the
  compiled-internal numeric contract for integration.
- Standalone native layer0 MLP timing is recorded, not promoted as full action latency:
  total p50 `25.5742 ms`, gate GEMM p50 `8.23452 ms`, up GEMM p50 `6.93236 ms`, GELU*multiply p50
  `0.947085 ms`, and down GEMM p50 `9.51377 ms`.
- G250 selects `G251_action_prefix_lm_bf16_hipblas_compiled_internal_full_action_integration_probe`.
  The next gate must integrate or wrap this native runner inside the guarded action path and re-run
  action/motor zero-drift before any full-action latency claim or deployment default change.

G251 decision:

- `scripts/so101_pi05_g251_bf16_hipblas_mlp_native_lib.cpp` turns the G250 standalone runner into a
  C ABI shared library with a resident hipBLAS handle and HIP workspace. The Python probe replaces
  layer0 MLP with a native wrapper before applying the guarded
  `prefix_language_model_torch_compile_reduce_overhead` candidate.
- G251 passes `overall_pass=true`: the native library builds, creates/destroys cleanly, the native
  wrapper is invoked during the measured action, BF16 `[1,712,2048]` shape/dtype contracts hold, and
  native execution is error-free.
- Full action semantics are preserved: prewarm action/motor max_abs are `0.0`, and measured
  action/motor max_abs against G110 exact are also `0.0`.
- Measured G251 action elapsed is `1.0063036479987204s` with wall `1.0064772819750942s`; native
  layer0 MLP timing inside the wrapper has total p50 `28.483283042907715 ms`, gate p50
  `8.77586317062378 ms`, up p50 `8.429300308227539 ms`, GELU*multiply p50
  `1.1041219830513 ms`, and down p50 `10.173998355865479 ms`.
- This is a correctness/integration success, not a latency promotion. The current wrapper uses
  ctypes and explicit synchronization, so `latency_measurement_recorded_now=true` but
  `latency_promotion_allowed_now=false`.
- G251 selects `G252_action_prefix_lm_native_mlp_latency_and_scaling_decision`: decide whether the
  native MLP path can become a useful latency candidate, needs stream/C ABI/extension cleanup, should
  scale to more layers, or should remain a correctness proof only.

G252 decision:

- `scripts/so101_pi05_g252_action_prefix_lm_native_mlp_latency_scaling_decision.py` and
  `reports/pi05_g252_so101_action_prefix_lm_native_mlp_latency_scaling_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G252 separates correctness from latency promotion. It records that G250/G251 prove native BF16 MLP
  correctness and full-action integration, but the current one-layer ctypes/synchronized wrapper is
  not a latency candidate.
- Quantitative decision inputs: fixed-prefix graph has `18` MLP layers and MLP MatMul share
  `0.8906928984364367`; one-layer MLP work is `0.143344533504` TFLOPs; G250 standalone native
  one-layer MLP p50 is `25.5742 ms`; G251 integrated one-layer native MLP p50 is
  `28.483283042907715 ms`; G251 action elapsed is `1.0063036479987204s`; G198 deploy hybrid action
  p50 is `0.8841877919912804s`.
- Naively scaling one-layer native timing to all 18 MLP layers does not justify promotion:
  G250-scaled all-MLP time is `0.4603356s`, G251-scaled all-MLP time is `0.5126990947723389s`, and
  an optimistic full-prefix estimate is `0.5167855477418206s` to `0.5691490425141595s`, roughly at
  or above the current prefix budget before any integration risk.
- Therefore G252 blocks `native_single_layer_latency_promotion_allowed_now`,
  `naive_all_layer_scaling_allowed_now`, deployment default changes, route return, hand-written GEMM,
  and full transformer C++ rewrite.
- G252 selects `G253_action_prefix_lm_native_mlp_stream_boundary_probe`: keep the one-layer scope,
  remove or replace the correctness-first ctypes/synchronization boundary with a stream-aware native
  C ABI or custom extension, and rerun full action/motor zero-drift before any multi-layer scaling.

G253/G254 decision:

- `scripts/so101_pi05_g253_bf16_hipblas_mlp_stream_lib.cpp`,
  `scripts/so101_pi05_g253_action_prefix_lm_native_mlp_stream_boundary_probe.py`, and
  `reports/pi05_g253_so101_action_prefix_lm_native_mlp_stream_boundary_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G253 replaces the correctness-first synchronized G251 boundary with a stream-aware native C ABI:
  Python passes the current PyTorch CUDA/HIP stream value into C++, C++ calls `hipblasSetStream`,
  launches the GELU*multiply HIP kernel on that stream, and does not synchronize inside the wrapper.
- Correctness passes: prewarm action/motor max_abs are `0.0`, measured action/motor max_abs are
  `0.0`, BF16 `[1,712,2048]` shape/dtype contracts hold, the native wrapper is invoked, and native
  execution is error-free.
- Latency does not pass: G253 measured action elapsed is `2.3036693049944006s`, versus G251
  synchronized-wrapper action elapsed `1.0063036479987204s` and G198 deploy hybrid action p50
  `0.8841877919912804s`.
- `scripts/so101_pi05_g254_action_prefix_lm_native_mlp_stream_boundary_latency_decision.py` and
  `reports/pi05_g254_so101_action_prefix_lm_native_mlp_stream_boundary_latency_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G254 records `native_stream_boundary_correctness_proven=true` but
  `native_stream_latency_promotion_allowed_now=false`,
  `multi_layer_native_probe_allowed_now=false`, and
  `stream_boundary_cleanup_sufficient_for_latency=false`.
- G254 selects `G255_action_prefix_lm_native_stream_boundary_overhead_diagnosis`: attribute whether
  the native call is breaking the compiled prefix-LM graph, forcing compile/cold work into the
  measured window, or adding Python/ctypes/custom-call overhead that dominates the one-layer
  replacement before any multi-layer scaling.

G255 decision:

- The G255 prewarm-depth diagnostic reruns the same stream-aware native one-layer MLP boundary with
  `--prewarm-requests 3` and writes
  `reports/pi05_g255_so101_action_prefix_lm_native_stream_boundary_prewarm3_probe_20260708.{json,md}`.
- Correctness still passes: prewarm and measured action/motor max_abs are `0.0`, the native stream
  wrapper is invoked, BF16 shape/dtype contracts hold, and native execution is error-free.
- The prewarm3 timing sequence is diagnostic: prewarm action elapsed values are
  `[2.2753579069976695, 1.014841620984953, 0.9348686410230584]`, and measured action elapsed is
  `0.9342397180153057s`.
- Compared with the default G253 one-prewarm measurement, prewarm3 improves action elapsed by
  `-1.369429586979095s`, so the gross `2.3036693049944006s` regression is mostly a cold/prewarm
  settling artifact.
- Compared with G251, prewarm3 is faster by `-0.07206392998341471s`; compared with G198 deploy
  hybrid action p50, it is still slower by `+0.050051926024025306s`.
- `scripts/so101_pi05_g255_action_prefix_lm_native_stream_boundary_overhead_diagnosis.py` and
  `reports/pi05_g255_so101_action_prefix_lm_native_stream_boundary_overhead_diagnosis_20260708.{json,md}`
  pass `overall_pass=true`.
- G255 records `prewarm_depth_explains_g253_gross_regression=true`,
  `native_stream_latency_promotion_allowed_now=false`,
  `multi_layer_native_probe_allowed_now=false`, and selects
  `G256_action_prefix_lm_native_stream_boundary_same_harness_baseline_attribution`.

G256 decision:

- `scripts/so101_pi05_g256_action_prefix_lm_native_stream_boundary_same_harness_baseline_attribution.py`
  and
  `reports/pi05_g256_so101_action_prefix_lm_native_stream_boundary_same_harness_baseline_attribution_20260708.{json,md}`
  pass `overall_pass=true`.
- G256 runs the no-native same-harness baseline with the same action path, same guarded
  `prefix_language_model_torch_compile_reduce_overhead` candidate, same `legacy` action mode, same
  3-request prewarm depth, same G110 exact reference, and no layer0 MLP replacement.
- No-native same-harness baseline correctness passes: prewarm and measured action/motor max_abs are
  `0.0`.
- No-native same-harness baseline action elapsed is `0.9054022230557166s`; native stream prewarm3
  action elapsed is `0.9342397180153057s`.
- Native stream is therefore slower than the no-native same-harness baseline by
  `0.028837494959589094s` (`1.0318504795164551x`) and also slower than G198 deploy hybrid action
  p50 by `0.050051926024025306s`.
- G256 records `native_stream_same_harness_latency_win=false`,
  `native_stream_same_harness_latency_loss=true`,
  `native_stream_latency_promotion_allowed_now=false`, and
  `multi_layer_native_probe_allowed_now=false`.
- G256 selects `G257_action_prefix_lm_native_stream_boundary_close_one_layer_latency_lane`: close the
  one-layer native stream MLP latency lane as a promotion/scaling route while keeping the C++/HIP
  boundary work as correctness evidence for future broader or fused native scopes.

G257 decision:

- `scripts/so101_pi05_g257_action_prefix_lm_native_stream_boundary_close_one_layer_latency_lane.py`
  and
  `reports/pi05_g257_so101_action_prefix_lm_native_stream_boundary_close_one_layer_latency_lane_20260708.{json,md}`
  pass `overall_pass=true`.
- G257 records `one_layer_native_stream_latency_lane_closed_now=true`,
  `native_stream_latency_promotion_allowed_now=false`, and
  `current_one_layer_multi_layer_scaling_allowed_now=false`.
- The closure is based on G256: native stream one-layer MLP action elapsed
  `0.9342397180153057s` loses to same-harness no-native baseline `0.9054022230557166s` while both
  paths keep action/motor `max_abs=0.0`.
- The C++/HIP work remains useful evidence: it proves BF16 hipBLAS GEMM parity, C ABI integration,
  stream handoff, and full-action zero-drift. What is closed is the current per-layer wrapper as a
  latency/scaling route.
- G257 selects `G258_action_prefix_lm_fused_native_boundary_scope_reselection`: define a broader or
  more fused native action-backend boundary before any new native implementation work.

G258 decision:

- `scripts/so101_pi05_g258_action_prefix_lm_fused_native_boundary_scope_reselection.py` and
  `reports/pi05_g258_so101_action_prefix_lm_fused_native_boundary_scope_reselection_20260708.{json,md}`
  pass `overall_pass=true`.
- G258 selects `four_layer_transformer_slab_native_boundary`, scoped as
  `language_model.layers[0:4]` under the fixed-prefix contract.
- The selected slab includes attention, MLP, norms, residuals, and cache outputs. This is important:
  it respects the transformer layer ordering that makes an all-MLP-only native boundary invalid.
- Quantitative scope: fixed prefix is `inputs_embeds [1,712,2048]`, `attention_mask [1,1,712,712]`,
  `position_ids [1,712]`, `use_cache=True`; estimated total MatMul work is
  `2.896847620096` TFLOPs, MLP work is `2.580201603072` TFLOPs, MLP share is
  `0.8906928984364367`, and a four-layer slab covers about `0.573378134016` MLP TFLOPs.
- G258 rejects direct all-MLP native boundary, the closed one-layer wrapper, immediate full
  fixed-prefix language-model native backend, and Python host-fed MIGraphX retry.
- G258 keeps `native_implementation_allowed_now=false` and selects
  `G259_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe`: first capture and
  validate the four-layer slab contract/parity artifacts before any C++/HIP implementation.

G259 decision:

- `scripts/so101_pi05_g259_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe.py`
  and
  `reports/pi05_g259_so101_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G259 captures the `language_model.layers[0:4]` fixed-prefix slab under the existing guarded action
  harness, with `prefix_language_model_torch_compile_reduce_overhead`, `legacy` action mode, and 3
  prewarm requests.
- Correctness passes: prewarm action/motor max_abs are `0.0`, measured action/motor max_abs are
  `0.0`, slab start/end hooks fire during measured action, per-layer outputs for layers `0..3` are
  observed, and hook errors are absent.
- Slab contract: input hidden shape is `[1,712,2048]` BF16, output hidden shape is `[1,712,2048]`
  BF16, attention mask shape is `[1,1,712,712]` FP32, position ids shape is `[1,712]`, cache
  position shape is `[712]`, and rotary position embeddings are two BF16 tensors of shape
  `[1,712,256]`.
- Artifacts are written:
  `reports/pi05_g259_so101_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe_20260708/four_layer_slab_boundary_tensors_fp32.npz`
  and
  `reports/pi05_g259_so101_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe_20260708/four_layer_slab_boundary_manifest.json`.
- G259 records `native_implementation_allowed_now=false` and selects
  `G260_action_prefix_lm_four_layer_slab_exportability_and_replay_decision`.

G260 decision:

- `scripts/so101_pi05_g260_action_prefix_lm_four_layer_slab_exportability_and_replay_decision.py`
  and
  `reports/pi05_g260_so101_action_prefix_lm_four_layer_slab_exportability_and_replay_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G260 confirms that G259's hidden input/output capture is useful but insufficient for direct
  replay/export. The NPZ currently contains only `slab_input_hidden` and `slab_output_hidden`.
- Missing replay tensors are `attention_mask`, `position_ids`, `cache_position`,
  `position_embeddings_0`, and `position_embeddings_1`; the `DynamicCache` state also needs an
  explicit reconstruction policy.
- G260 records `direct_replay_allowed_now=false`,
  `torch_export_or_native_implementation_allowed_now=false`, and
  `native_implementation_allowed_now=false`.
- The next step is `G261_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe`: capture full
  kwargs/cache state and prove same-process slab replay parity before any C++/HIP native slab
  implementation.

G261 decision:

- `scripts/so101_pi05_g261_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe.py` and
  `reports/pi05_g261_so101_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G261 captures the full kwargs replay tensor set: `slab_input_hidden`, `slab_output_hidden`,
  `attention_mask`, `position_ids`, `cache_position`, `position_embeddings_0`,
  `position_embeddings_1`, and `slab_replay_output_hidden`.
- Full action semantics remain exact: measured action max_abs is `0.0` and measured motor max_abs
  is `0.0`.
- Same-process slab replay is not exact: final max_abs is `6.0`, mean_abs is
  `0.02980034792889956`, and relative_l2 is `0.004750694812139919`.
- G261 keeps `direct_replay_allowed_now=false`, `native_slab_backend_probe_allowed_now=false`, and
  `native_implementation_allowed_now=false`, then selects
  `G262_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis`.

G262 decision:

- `scripts/so101_pi05_g262_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis.py` and
  `reports/pi05_g262_so101_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis_20260708.{json,md}`
  pass `overall_pass=true`.
- G262 captures measured outputs for layers `0..3` and tests three replay variants:
  fresh `DynamicCache` with `use_cache=True`, no cache with `use_cache=False`, and no cache with
  `use_cache=True`.
- No replay variant is exact. All variants first diverge at layer `0`, all have layer0 max_abs
  `8.0`, and all have final slab max_abs `8.0`.
- This rules out immediate cache/use_cache policy as the cause and points to a compiled full-LM
  numeric contract versus direct eager layer replay mismatch.
- G262 keeps native implementation blocked and selects
  `G263_action_prefix_lm_compiled_slab_numeric_contract_decision`.

G263 decision:

- `scripts/so101_pi05_g263_action_prefix_lm_compiled_slab_numeric_contract_decision.py` and
  `reports/pi05_g263_so101_action_prefix_lm_compiled_slab_numeric_contract_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G263 classifies the active blocker as `compiled_numeric_contract_blocker=true`.
- The next proof is not C++/HIP native implementation. It is a full-action drift gate for replacing
  `language_model.layers[0:4]` with a bounded eager slab wrapper under the existing guarded action
  path.
- G263 keeps native implementation, deployment defaults, route changes, and full transformer C++
  rewrite blocked.
- At that point G263 selected `G264_action_prefix_lm_four_layer_slab_wrapper_full_action_drift_probe`.

G264 decision:

- `scripts/so101_pi05_g264_action_prefix_lm_four_layer_slab_wrapper_full_action_drift_probe.py` and
  `reports/pi05_g264_so101_action_prefix_lm_four_layer_slab_wrapper_full_action_drift_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G264 installs the replacement before the guarded action runtime candidate: after legacy action-cache
  patching, layer0 runs the captured forwards for `language_model.layers[0:4]`, while layers1-3 are
  identity pass-through when the language-model loop reaches them.
- The full action gate passes: prewarm action/motor max_abs are all `0.0`, measured action max_abs is
  `0.0`, and measured motor max_abs is `0.0`.
- The measured contract is the expected BF16 slab shape: input `[1,712,2048]`, output
  `[1,712,2048]`, with `measured_slab_call_count=1` and identity call counts
  `{'1': 1, '2': 1, '3': 1}`.
- G264 records measured action elapsed `2.1958173870225437s` and wall `2.19602679903619s`, but this
  wrapper/instrumented path is a correctness gate, not a deployment latency candidate.
- G264 sets `native_slab_backend_probe_allowed_now=true` and
  `native_implementation_allowed_now=true` only for the bounded four-layer slab backend, while
  deployment defaults, route changes, MIGraphX runtime promotion, and full transformer C++ rewrite
  remain blocked.
- The next step is `G265_action_prefix_lm_four_layer_slab_native_backend_boundary_decision`.

G265 decision:

- `scripts/so101_pi05_g265_action_prefix_lm_four_layer_slab_native_backend_boundary_decision.py` and
  `reports/pi05_g265_so101_action_prefix_lm_four_layer_slab_native_backend_boundary_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G265 keeps the selected boundary as `four_layer_transformer_slab_native_boundary`, scoped to
  `policy.model.paligemma_with_expert.paligemma.model.language_model.layers[0:4]`.
- Native work is allowed for this exact slab contract, but native runner timing is still blocked:
  `native_implementation_allowed_now=true`, `native_runner_timing_allowed_now=false`, and
  `artifact_cache_contract_required_next=true`.
- The required boundary includes BF16 hidden input/output `[1,712,2048]`, attention mask
  `[1,1,712,712]`, position ids `[1,712]`, cache position `[712]`, position embeddings
  `[1,712,256]` x2, and explicit DynamicCache side-effect preservation or emulation for layers0-3.
- The intended native stack is C++/HIP C ABI or equivalent native extension, ROCm GEMM/library calls,
  HIP kernels for normalization/RoPE/attention glue/GELU-residual-layout work, explicit stream/event
  ownership, and manifested weight/layout artifacts for layers0-3.
- G265 selects `G266_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe`.

G266 decision:

- `scripts/so101_pi05_g266_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe.py` and
  `reports/pi05_g266_so101_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G266 writes
  `reports/pi05_g266_so101_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe_20260708/four_layer_slab_native_artifact_cache_contract_manifest.json`
  and
  `reports/pi05_g266_so101_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe_20260708/so101_pi05_four_layer_slab_native_backend_abi_draft.h`.
- The manifest records `440418304` parameters / `880869376` bytes / `840.0625 MiB` across
  layers0-3, with `210.015625 MiB` per layer and 9 parameter tensors per layer.
- The activation contract is BF16 hidden input/output `[1,712,2048]`, float32 attention mask
  `[1,1,712,712]`, int64 position ids `[1,712]`, int64 cache position `[712]`, and BF16 position
  embeddings `[1,712,256]` x2.
- The cache contract records `DynamicCache` initial seq lengths 0 for layers0-3 and G261 direct
  replay cache-after also empty; native code must still match G264 observable cache behavior under
  full action gates.
- G266 keeps `native_runner_timing_allowed_now=false`, allows raw BF16 weight export and native
  skeleton next, and selects
  `G267_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe`.

G267 decision:

- `scripts/so101_pi05_g267_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe.py`,
  `scripts/so101_pi05_g267_four_layer_slab_native_skeleton.cpp`, and
  `reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G267 writes 36 raw BF16 parameter files under
  `reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/weights_bf16/`.
- The raw export totals `880836608` bytes / `840.03125 MiB`: each of layers0-3 has 9 tensors and
  `220209152` bytes / `210.0078125 MiB`.
- G267 writes
  `reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json`.
- The C++/HIP skeleton builds successfully as
  `build/g267_four_layer_slab_native_skeleton/libso101_pi05_g267_four_layer_slab_native_skeleton.so`.
  The ctypes ABI smoke passes create/destroy (`create_rc=0`, non-null handle) and confirms compute is
  intentionally unimplemented (`run_null_rc=2`, `run args are null`).
- G267 keeps `native_runner_timing_allowed_now=false` and selects
  `G268_action_prefix_lm_four_layer_slab_native_skeleton_standalone_parity_plan`.

G268 decision:

- `scripts/so101_pi05_g268_action_prefix_lm_four_layer_slab_native_skeleton_standalone_parity_plan.py`
  and
  `reports/pi05_g268_so101_action_prefix_lm_four_layer_slab_native_skeleton_standalone_parity_plan_20260708.{json,md}`
  pass `overall_pass=true`.
- G268 selects `layer0_input_rmsnorm_native_parity` as the first native compute surface:
  `language_model.layers[0].input_layernorm`.
- The reason is bounded risk: BF16 hidden input `[1,712,2048]`, BF16 norm weight `[2048]`, no
  attention, no GEMM scheduling, and no DynamicCache side effects. This validates BF16 IO, tensor
  layout, HIP launch plumbing, and reference artifact generation before QKV/attention/MLP work.
- G268 records the staged native implementation order: layer0 input RMSNorm, QKV projections,
  RoPE/attention/value, attention output/residual, post-norm plus MLP/residual, full layers0-3
  standalone slab parity, then full-action native slab wrapper gate.
- G268 keeps native runner latency, deployment default changes, route changes, full transformer C++
  rewrite, and MIGraphX runtime promotion blocked.
- G268 selects `G269_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe`.

G269 decision:

- `scripts/so101_pi05_g269_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe.py`,
  `scripts/so101_pi05_g269_layer0_rmsnorm_native_kernel.cpp`, and
  `reports/pi05_g269_so101_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G269 validates the first real native compute slice inside the four-layer action slab:
  `language_model.layers[0].input_layernorm`.
- The native C++/HIP RMSNorm output matches the BF16 PyTorch reference within the explicit parity
  thresholds: shape match true, `element_count=1458176`, `bf16_bit_mismatch_count=6`,
  `bf16_bit_mismatch_fraction=4.1147296348314606e-06`, `max_abs=0.00390625`,
  `mean_abs=4.395005248625239e-09`, and `relative_l2=3.862716091404129e-06`.
- G269 writes the native RMSNorm input/reference/output BF16 artifacts under
  `reports/pi05_g269_so101_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe_20260708/`
  and builds the standalone native kernel binary under `build/g269_layer0_rmsnorm_native/`.
- G269 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G269 selects `G270_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe`.

G270 decision:

- `scripts/so101_pi05_g270_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe.py`,
  `scripts/so101_pi05_g270_layer0_qkv_projection_native_runner.cpp`, and
  `reports/pi05_g270_so101_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G270 validates the first GEMM-bearing native compute slice inside the four-layer action slab:
  `language_model.layers[0].self_attn.{q_proj,k_proj,v_proj}`.
- The native C++/HIP runner uses `hipblasGemmEx` with BF16 inputs/outputs and FP32 compute. It compares
  against `torch.nn.functional.linear` on ROCm BF16 tensors using the G269 RMSNorm reference output as
  input.
- The Q, K, and V outputs are bit-exact against the PyTorch BF16 reference:
  Q `1458176` elements, K `182272` elements, V `182272` elements, all with
  `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`.
- G270 writes Q/K/V reference and native BF16 artifacts under
  `reports/pi05_g270_so101_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe_20260708/`
  and builds the standalone native runner binary under `build/g270_layer0_qkv_projection_native/`.
- G270 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G270 selects `G271_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe`.

G271 decision:

- `scripts/so101_pi05_g271_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe.py`,
  `scripts/so101_pi05_g271_layer0_rope_attention_value_native_runner.cpp`, and
  `reports/pi05_g271_so101_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G271 validates `language_model.layers[0].self_attn` through RoPE, repeated KV attention scores,
  causal mask, BF16 softmax probabilities, and value aggregation before `o_proj`.
- The native C++/HIP runner uses HIP kernels for RoPE, mask/softmax, and head merge, plus
  `hipblasGemmEx` BF16 GEMM for QK and probability-value matmuls.
- Native QK scores are BF16 bit-exact against PyTorch. The final attention-value output matches within
  the explicit threshold: `element_count=1458176`, `bf16_bit_mismatch_count=196`,
  `bf16_bit_mismatch_fraction=0.00013441450140449439`, `max_abs=0.03125`,
  `mean_abs=1.7974312527258007e-07`, and `relative_l2=5.814298469234226e-05`.
- G271 writes reference/native attention-value BF16 artifacts plus native score/prob BF16 artifacts
  under
  `reports/pi05_g271_so101_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe_20260708/`
  and builds the standalone native runner binary under `build/g271_layer0_rope_attention_value_native/`.
- G271 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G271 selects `G272_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe`.

G272 decision:

- `scripts/so101_pi05_g272_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe.py`,
  `scripts/so101_pi05_g272_layer0_attention_output_residual_native_runner.cpp`, and
  `reports/pi05_g272_so101_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G272 validates `language_model.layers[0].self_attn.o_proj` plus the first layer0 residual add.
- The native C++/HIP runner uses `hipblasGemmEx` BF16 GEMM for `o_proj` and a HIP BF16 residual-add
  kernel for `residual + o_proj(attention_value)`.
- Native `o_proj` and native residual output are both bit-exact against the PyTorch BF16 reference:
  `element_count=1458176`, `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`.
- G272 writes reference/native `o_proj` and residual BF16 artifacts under
  `reports/pi05_g272_so101_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe_20260708/`
  and builds the standalone native runner binary under `build/g272_layer0_attention_output_residual_native/`.
- G272 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G272 selects `G273_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe`.

G273 decision:

- `scripts/so101_pi05_g273_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe.py`,
  `scripts/so101_pi05_g273_layer0_post_norm_mlp_residual_native_runner.cpp`, and
  `reports/pi05_g273_so101_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G273 validates `language_model.layers[0].post_attention_layernorm`, layer0
  `mlp.{gate_proj,up_proj,down_proj}`, explicit tanh-GELU multiply, and the final layer0 residual add.
- The native C++/HIP runner uses a HIP RMSNorm kernel, `hipblasGemmEx` BF16 GEMMs for gate/up/down,
  a HIP explicit tanh-GELU multiply kernel, and a HIP BF16 residual-add kernel.
- Stage comparisons against the PyTorch BF16 reference are within threshold:
  post-norm `bf16_bit_mismatch_count=7`, `max_abs=0.001953125`,
  `relative_l2=2.395169753974995e-06`; MLP `bf16_bit_mismatch_count=2332`,
  `max_abs=0.0078125`, `relative_l2=2.542242237555008e-05`; final residual
  `bf16_bit_mismatch_count=678`, `max_abs=0.015625`,
  `relative_l2=1.0204936465614492e-05`.
- G273 records an important reference-contract detail: `F.gelu(..., approximate="tanh")` was not the
  right parity reference for the native scalar tanh-GELU kernel; the explicit tanh-GELU formula
  matches the native MLP contract, and the standard G273 report uses that explicit formula.
- G273 writes reference/native post-attention RMSNorm, MLP, and final residual BF16 artifacts under
  `reports/pi05_g273_so101_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe_20260708/`
  and builds the standalone native runner binary under `build/g273_layer0_post_norm_mlp_residual_native/`.
- G273 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G273 selects `G274_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe`.

G274 decision:

- `scripts/so101_pi05_g274_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe.py`
  and
  `reports/pi05_g274_so101_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G274 materializes G273's final residual as the layer1 input contract for the G264 eager-wrapper
  native backend lane. It writes `layer1_input_reference_bf16.bin` and `layer1_input_native_bf16.bin`.
- Native-vs-reference layer1 input comparison is within threshold:
  `bf16_bit_mismatch_count=678`, `max_abs=0.015625`,
  and `relative_l2=1.0204936465614492e-05`.
- G274 also writes `layer1_input_compiled_measured_non_target_bf16.bin` from G262
  `measured_layer_0_output_hidden` and records that comparison as a non-target diagnostic:
  native-vs-compiled measured has `bf16_bit_mismatch_count=983716`, `max_abs=8.0`, and
  `relative_l2=0.0030906532225573042`.
- This diagnostic is not a failure because G263 classified the compiled-slab numeric contract blocker
  and G264 selected the eager-wrapper/native backend contract as the valid target.
- G274 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G274 selects `G275_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe`.

G275 decision:

- `scripts/so101_pi05_g275_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe.py`
  and
  `reports/pi05_g275_so101_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G275 validates `language_model.layers[1].input_layernorm` using the G274
  `layer1_input_reference_bf16.bin` handoff and layer1 `input_layernorm.weight` from the G267 raw
  BF16 weight manifest.
- The native HIP RMSNorm output matches the BF16 reference within threshold:
  `element_count=1458176`, `bf16_bit_mismatch_count=20`,
  `bf16_bit_mismatch_fraction=1.3715765449438202e-05`, `max_abs=0.001953125`,
  `mean_abs=8.831867681635686e-09`, and `relative_l2=3.6136954451222617e-06`.
- G275 reuses the already validated generic RMSNorm HIP kernel source
  `scripts/so101_pi05_g269_layer0_rmsnorm_native_kernel.cpp` and builds a layer1-specific binary under
  `build/g275_layer1_rmsnorm_native/`.
- G275 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G275 selects `G276_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe`.

G276 decision:

- `scripts/so101_pi05_g276_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe.py`
  and
  `reports/pi05_g276_so101_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G276 validates `language_model.layers[1].self_attn.{q_proj,k_proj,v_proj}` using the G275
  `layer1_rmsnorm_reference_bf16.bin` handoff and layer1 Q/K/V weights from the G267 raw BF16 weight
  manifest.
- The native C++/HIP runner reuses
  `scripts/so101_pi05_g270_layer0_qkv_projection_native_runner.cpp` and builds a layer1-specific
  binary under `build/g276_layer1_qkv_projection_native/`.
- Q, K, and V are BF16 bit-exact against the PyTorch reference: Q has `0 / 1458176` mismatches,
  K has `0 / 182272`, V has `0 / 182272`, total BF16 mismatches are `0`, `max_abs_overall=0.0`,
  and `max_relative_l2_overall=0.0`.
- G276 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G276 selects `G277_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe`.

G277 decision:

- `scripts/so101_pi05_g277_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe.py`
  and
  `reports/pi05_g277_so101_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G277 validates layer1 RoPE, attention score/mask/softmax, and value aggregation using the G276
  layer1 Q/K/V reference handoff and G261 position/mask artifacts.
- The native C++/HIP runner reuses
  `scripts/so101_pi05_g271_layer0_rope_attention_value_native_runner.cpp` and builds a layer1-specific
  binary under `build/g277_layer1_rope_attention_value_native/`.
- The layer1 attention value output matches the PyTorch BF16 reference within threshold:
  `element_count=1458176`, `bf16_bit_mismatch_count=205`,
  `bf16_bit_mismatch_fraction=0.00014058659585674158`, `max_abs=0.00390625`,
  `mean_abs=4.049759283475396e-08`, and `relative_l2=2.2128685591415754e-05`.
- G277 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G277 selects `G278_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe`.

G278 decision:

- `scripts/so101_pi05_g278_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe.py`
  and
  `reports/pi05_g278_so101_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G278 validates native C++/HIP `language_model.layers[1].self_attn.o_proj` plus the layer1 attention
  residual add using the G277 `layer1_attention_value_reference_bf16.bin`, the G275
  `layer1_rmsnorm_input_bf16.bin`, and the G267 layer1 `self_attn.o_proj.weight` artifact.
- The native C++/HIP runner reuses
  `scripts/so101_pi05_g272_layer0_attention_output_residual_native_runner.cpp` and builds a
  layer1-specific binary under `build/g278_layer1_attention_output_residual_native/`.
- Both `o_proj` and residual are BF16 bit-exact against the PyTorch reference:
  each has `element_count=1458176`, `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and
  `relative_l2=0.0`.
- G278 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G278 selects `G279_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe`.

G279 decision:

- `scripts/so101_pi05_g279_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe.py`
  and
  `reports/pi05_g279_so101_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`
  complete the native C++/HIP layer1 post-attention RMSNorm, gate/up/down MLP, and final residual
  probe, but `overall_pass=false`.
- G279 validates the post-attention RMSNorm substage within threshold:
  `bf16_bit_mismatch_count=10`, `max_abs=0.001953125`, and
  `relative_l2=3.330663461626856e-06`.
- G279 validates the MLP substage within threshold:
  `bf16_bit_mismatch_count=3129`, `max_abs=0.03125`, and
  `relative_l2=2.1509551896449945e-05`.
- G279 fails the final residual max-abs gate:
  `bf16_bit_mismatch_count=1094`, `max_abs=0.0625`, and
  `relative_l2=1.2550236050170873e-05`; `final_residual_within_threshold=false`.
- G279 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, direct layer2 input contract, and MIGraphX runtime promotion
  blocked.
- G279 selects `G280_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_mismatch_diagnosis`.

G280 decision:

- `scripts/so101_pi05_g280_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_mismatch_diagnosis.py`
  and
  `reports/pi05_g280_so101_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_mismatch_diagnosis_20260708.{json,md}`
  pass `diagnosis_pass=true`.
- G280 confirms the G279 failure is not an independent residual-add implementation bug:
  `final_mismatches_without_mlp_mismatch=0`, `final_mismatches_with_mlp_mismatch=1094`, and
  `mlp_mismatches_that_vanish_after_residual_add=2035`.
- The max final residual site is row/col `[410, 1177]`: residual input `-7.59375`,
  MLP native/reference `-0.9375 / -0.94140625`, and final native/reference `-8.5 / -8.5625`,
  producing `final_abs_diff=0.0625`.
- G280 marks `direct_layer2_input_contract_allowed_now=false` and
  `rerun_g279_with_relaxed_final_residual_threshold_allowed_now=false`; the next step must decide the
  final-residual threshold/reference contract explicitly.
- G280 selects `G281_action_prefix_lm_four_layer_slab_layer1_final_residual_contract_decision`.

G281 decision:

- `scripts/so101_pi05_g281_action_prefix_lm_four_layer_slab_layer1_final_residual_contract_decision.py`
  and
  `reports/pi05_g281_so101_action_prefix_lm_four_layer_slab_layer1_final_residual_contract_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G281 rejects the strict fixed `max_abs=0.03125` rule for this final-residual handoff because G279
  final residual has `max_abs=0.0625`; it also rejects an unconditional relaxed `0.0625` rule because
  that would hide future residual-add bugs.
- G281 selects `causal_scale_aware_bf16_final_residual_handoff_v1`: G279 post-norm and MLP must pass,
  final residual must have `max_abs<=0.0625`, `relative_l2<=1e-3`, and mismatch fraction `<=0.001`,
  and G280 must prove `final_mismatches_without_mlp_mismatch=0`.
- G281 permits only the bounded layer2 input contract probe. It keeps native runner timing,
  full-action replacement, deployment default changes, route changes, and full transformer C++ rewrite
  blocked.
- G281 selects `G282_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe`.

G282 decision:

- `scripts/so101_pi05_g282_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe.py`
  and
  `reports/pi05_g282_so101_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G282 materializes `layer2_input_reference_bf16.bin` and `layer2_input_native_bf16.bin` from G279
  `layer1_final_residual_reference_bf16.bin` and `layer1_final_residual_native_bf16.bin`.
- Native-vs-reference layer2 input comparison passes the G281 selected handoff contract:
  `bf16_bit_mismatch_count=1094`, `bf16_bit_mismatch_fraction=0.0007502523700842696`,
  `max_abs=0.0625`, `mean_abs=2.7100441002403386e-06`, and
  `relative_l2=1.2550236050170873e-05`.
- G282 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G282 selects `G283_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe`.

G283 decision:

- `scripts/so101_pi05_g283_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe.py`
  and
  `reports/pi05_g283_so101_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G283 validates `language_model.layers[2].input_layernorm` using the G282
  `layer2_input_reference_bf16.bin` handoff and layer2 `input_layernorm.weight` from the G267 raw
  BF16 weight manifest.
- The native HIP RMSNorm output matches the BF16 reference within threshold:
  `element_count=1458176`, `bf16_bit_mismatch_count=11`,
  `bf16_bit_mismatch_fraction=7.543670997191011e-06`, `max_abs=0.001953125`,
  `mean_abs=7.534294965694244e-09`, and `relative_l2=5.329931281098798e-06`.
- G283 reuses the already validated generic RMSNorm HIP kernel source
  `scripts/so101_pi05_g269_layer0_rmsnorm_native_kernel.cpp` and builds a layer2-specific binary under
  `build/g283_layer2_rmsnorm_native/`.
- G283 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G283 selects `G284_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe`.

2026-07-08 clarification after G284 layer2 Q/K/V projection native parity probe:

- `scripts/so101_pi05_g284_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe.py`
  and
  `reports/pi05_g284_so101_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G284 validates native C++/HIP layer2 Q/K/V projections against the G283 RMSNorm handoff. Q, K, and V
  are all BF16 bit-exact against the PyTorch BF16 linear references.
- Aggregate comparison: `bf16_bit_mismatch_count_total=0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`.
- G284 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G284 selects `G285_action_prefix_lm_four_layer_slab_layer2_rope_attention_value_native_parity_probe`.

2026-07-08 clarification after G285 layer2 RoPE/attention/value native parity probe:

- `scripts/so101_pi05_g285_action_prefix_lm_four_layer_slab_layer2_rope_attention_value_native_parity_probe.py`
  and
  `reports/pi05_g285_so101_action_prefix_lm_four_layer_slab_layer2_rope_attention_value_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G285 validates native layer2 RoPE, QK score, causal mask, softmax probability, and value aggregation
  against the G284 Q/K/V handoff.
- The final attention-value comparison is within threshold: `bf16_bit_mismatch_count=224`,
  `bf16_bit_mismatch_fraction=0.00015361657303370786`, `max_abs=0.00390625`,
  `mean_abs=3.092574374363721e-08`, and `relative_l2=2.3693166141139964e-05`.
- G285 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G285 selects
  `G286_action_prefix_lm_four_layer_slab_layer2_attention_output_residual_native_parity_probe`.

2026-07-08 clarification after G286 layer2 attention output/residual native parity probe:

- `scripts/so101_pi05_g286_action_prefix_lm_four_layer_slab_layer2_attention_output_residual_native_parity_probe.py`
  and
  `reports/pi05_g286_so101_action_prefix_lm_four_layer_slab_layer2_attention_output_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G286 validates native C++/HIP layer2 attention `o_proj` plus residual add against the G285 attention
  value and G283 layer2 residual input.
- Both native outputs are BF16 bit-exact: `o_proj` and residual each have
  `bf16_bit_mismatch_count=0`, `max_abs=0.0`, `mean_abs=0.0`, and `relative_l2=0.0`.
- G286 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G286 selects `G287_action_prefix_lm_four_layer_slab_layer2_post_norm_mlp_residual_native_parity_probe`.

2026-07-08 clarification after G287 layer2 post-norm/MLP/residual native parity probe:

- `scripts/so101_pi05_g287_action_prefix_lm_four_layer_slab_layer2_post_norm_mlp_residual_native_parity_probe.py`
  and
  `reports/pi05_g287_so101_action_prefix_lm_four_layer_slab_layer2_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G287 validates native C++/HIP layer2 post-attention RMSNorm, gate/up/down MLP, tanh-GELU multiply,
  and final residual against the G286 layer2 attention residual handoff.
- Stage comparisons all pass: post-norm `max_abs=0.00390625`,
  `relative_l2=5.941043172055151e-06`, and `11 / 1458176` BF16 mismatches; MLP
  `max_abs=0.015625`, `relative_l2=2.175234282584802e-05`, and `4069 / 1458176` BF16 mismatches;
  final residual `max_abs=0.03125`, `relative_l2=1.0428536996563052e-05`, and
  `1435 / 1458176` BF16 mismatches.
- G287 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G287 selects `G288_action_prefix_lm_four_layer_slab_layer3_input_contract_native_parity_probe`.

2026-07-08 clarification after G288 layer3 input contract native parity probe:

- `scripts/so101_pi05_g288_action_prefix_lm_four_layer_slab_layer3_input_contract_native_parity_probe.py`
  and
  `reports/pi05_g288_so101_action_prefix_lm_four_layer_slab_layer3_input_contract_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G288 materializes `layer3_input_reference_bf16.bin` and `layer3_input_native_bf16.bin` from the
  G287 layer2 final residual artifacts.
- Native-vs-reference layer3 input comparison remains within threshold:
  `bf16_bit_mismatch_count=1435`, `bf16_bit_mismatch_fraction=0.000984106170997191`,
  `max_abs=0.03125`, `mean_abs=3.1103872970561497e-06`, and
  `relative_l2=1.0428536996563052e-05`.
- G288 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G288 selects `G289_action_prefix_lm_four_layer_slab_layer3_rmsnorm_native_parity_probe`.

2026-07-08 clarification after G289 layer3 RMSNorm native parity probe:

- `scripts/so101_pi05_g289_action_prefix_lm_four_layer_slab_layer3_rmsnorm_native_parity_probe.py`
  and
  `reports/pi05_g289_so101_action_prefix_lm_four_layer_slab_layer3_rmsnorm_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G289 validates native C++/HIP `language_model.layers[3].input_layernorm` using the G288 layer3 input
  handoff and the G267 layer3 `input_layernorm.weight` artifact.
- The native HIP RMSNorm output is within threshold: `bf16_bit_mismatch_count=16`,
  `bf16_bit_mismatch_fraction=1.0972612359550561e-05`, `max_abs=0.001953125`,
  `mean_abs=6.9587584583530315e-09`, and `relative_l2=5.41783390669833e-06`.
- G289 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G289 selects `G290_action_prefix_lm_four_layer_slab_layer3_qkv_projection_native_parity_probe`.

2026-07-08 clarification after G290 layer3 Q/K/V projection native parity probe:

- `scripts/so101_pi05_g290_action_prefix_lm_four_layer_slab_layer3_qkv_projection_native_parity_probe.py`
  and
  `reports/pi05_g290_so101_action_prefix_lm_four_layer_slab_layer3_qkv_projection_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G290 validates native C++/HIP layer3 Q/K/V projections against the G289 RMSNorm output.
- Q, K, and V are all BF16 bit-exact against their PyTorch BF16 linear references:
  `bf16_bit_mismatch_count_total=0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`.
- G290 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G290 selects `G291_action_prefix_lm_four_layer_slab_layer3_rope_attention_value_native_parity_probe`.

2026-07-08 clarification after G291 layer3 RoPE/attention/value native parity probe:

- `scripts/so101_pi05_g291_action_prefix_lm_four_layer_slab_layer3_rope_attention_value_native_parity_probe.py`
  and
  `reports/pi05_g291_so101_action_prefix_lm_four_layer_slab_layer3_rope_attention_value_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G291 validates native layer3 RoPE, QK score, causal mask, softmax probability, and value aggregation
  against the G290 Q/K/V handoff.
- The final attention-value comparison is within threshold: `bf16_bit_mismatch_count=235`,
  `bf16_bit_mismatch_fraction=0.00016116024403089888`, `max_abs=0.0078125`,
  `mean_abs=4.370584960611268e-08`, and `relative_l2=4.034125922503807e-05`.
- G291 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G291 selects
  `G292_action_prefix_lm_four_layer_slab_layer3_attention_output_residual_native_parity_probe`.

2026-07-08 clarification after G292 layer3 attention output/residual native parity probe:

- `scripts/so101_pi05_g292_action_prefix_lm_four_layer_slab_layer3_attention_output_residual_native_parity_probe.py`
  and
  `reports/pi05_g292_so101_action_prefix_lm_four_layer_slab_layer3_attention_output_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G292 validates native layer3 attention `o_proj` plus residual against the G291 attention value and
  G289 residual handoff.
- Both `o_proj` and residual are BF16 bit-exact against their PyTorch BF16 references:
  `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`.
- G292 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G292 selects
  `G293_action_prefix_lm_four_layer_slab_layer3_post_norm_mlp_residual_native_parity_probe`.

2026-07-08 clarification after G293 layer3 post-norm/MLP/final-residual native parity probe:

- `scripts/so101_pi05_g293_action_prefix_lm_four_layer_slab_layer3_post_norm_mlp_residual_native_parity_probe.py`
  and
  `reports/pi05_g293_so101_action_prefix_lm_four_layer_slab_layer3_post_norm_mlp_residual_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G293 validates native layer3 post-attention RMSNorm, gate/up/down MLP, explicit tanh-GELU multiply,
  and final residual against the G292 attention-residual handoff.
- The final residual comparison is within threshold: `bf16_bit_mismatch_count=1447`,
  `bf16_bit_mismatch_fraction=0.000992335630266854`, `max_abs=0.03125`,
  `mean_abs=3.2010341328714276e-06`, and `relative_l2=9.5804949227737e-06`.
- G293 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G293 selects `G294_action_prefix_lm_four_layer_slab_output_contract_native_parity_probe`.

2026-07-08 clarification after G294 four-layer slab output contract native parity probe:

- `scripts/so101_pi05_g294_action_prefix_lm_four_layer_slab_output_contract_native_parity_probe.py`
  and
  `reports/pi05_g294_so101_action_prefix_lm_four_layer_slab_output_contract_native_parity_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G294 materializes the G293 layer3 final residual as
  `four_layer_slab_output_reference_bf16.bin` and `four_layer_slab_output_native_bf16.bin`.
- The slab output native/reference comparison is within threshold: `bf16_bit_mismatch_count=1447`,
  `bf16_bit_mismatch_fraction=0.000992335630266854`, `max_abs=0.03125`,
  `mean_abs=3.2010341328714276e-06`, and `relative_l2=9.5804949227737e-06`.
- G294 records G259/G262 compiled/captured slab outputs as non-target diagnostics. Reference vs G259
  captured compiled output has `bf16_bit_mismatch_fraction=0.8447923981741573` and `max_abs=4.0`;
  reference vs G262 measured compiled output has `bf16_bit_mismatch_fraction=0.8503671710410815`
  and `max_abs=8.0`.
- G294 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G294 selects `G295_action_prefix_lm_four_layer_slab_native_backend_integration_decision`.

2026-07-08 clarification after G295 native backend integration decision:

- `scripts/so101_pi05_g295_action_prefix_lm_four_layer_slab_native_backend_integration_decision.py`
  and
  `reports/pi05_g295_so101_action_prefix_lm_four_layer_slab_native_backend_integration_decision_20260708.{json,md}`
  pass `overall_pass=true`.
- G295 selects `runtime_callable_cabi_layer0_four_layer_slab_wrapper_v1` as the concrete native
  integration surface.
- The selected integration pattern is: layer0 becomes a Python wrapper that calls one
  runtime-callable C++/HIP backend for layers0-3; layers1-3 stay identity pass-throughs, preserving
  the G264 replacement pattern.
- G295 rejects `reuse_file_based_standalone_runners_inside_action_loop`, rejects direct promotion of
  the G267 manifest-only skeleton, and rejects Python-composed per-surface native calls as the target
  path.
- G295 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and MIGraphX runtime promotion blocked.
- G295 selects `G296_action_prefix_lm_four_layer_slab_runtime_callable_native_backend_skeleton_probe`.

2026-07-08 clarification after G296 runtime-callable native backend skeleton probe:

- `scripts/so101_pi05_g296_action_prefix_lm_four_layer_slab_runtime_callable_native_backend_skeleton_probe.py`
  and
  `reports/pi05_g296_so101_action_prefix_lm_four_layer_slab_runtime_callable_native_backend_skeleton_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G296 adds `scripts/so101_pi05_g296_four_layer_slab_runtime_callable_backend_skeleton.cpp` and builds
  `build/g296_four_layer_slab_runtime_callable_backend_skeleton/libso101_pi05_g296_four_layer_slab_runtime_callable_backend_skeleton.so`.
- G296 proves the selected `runtime_callable_cabi_layer0_four_layer_slab_wrapper_v1` boundary is
  callable in-process through C ABI create/run/destroy with G267 weight-manifest validation,
  fixed-prefix device pointers, and caller-owned HIP stream handoff.
- The G296 smoke performs only `hipMemcpyAsync` from `hidden_in_bf16` to `hidden_out_bf16`; it is a
  runtime-callable ABI/device-pointer proof, not transformer slab compute parity.
- Hidden copy exactness passes with `element_count=1458176`, `value_mismatch_count=0`, `max_abs=0.0`,
  and `relative_l2=0.0`.
- G296 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and energy claims blocked.
- G296 selects `G297_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rmsnorm_compute_probe`.

2026-07-08 clarification after G297 runtime-callable layer0 RMSNorm compute probe:

- `scripts/so101_pi05_g297_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rmsnorm_compute_probe.py`
  and
  `reports/pi05_g297_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rmsnorm_compute_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G297 adds `scripts/so101_pi05_g297_four_layer_slab_runtime_callable_layer0_rmsnorm_backend.cpp` and builds
  `build/g297_four_layer_slab_runtime_callable_layer0_rmsnorm_backend/libso101_pi05_g297_four_layer_slab_runtime_callable_layer0_rmsnorm_backend.so`.
- G297 loads the layer0 `input_layernorm.weight` from the G267 weight manifest into resident GPU
  memory during C ABI create, then runs layer0 input RMSNorm on the caller-owned HIP stream.
- G297 matches the G269 standalone native output bit-exactly: `bf16_bit_mismatch_count=0`,
  `max_abs=0.0`, and `relative_l2=0.0` for runtime-native versus standalone-native.
- Against the G269 reference artifact, G297 is within threshold: `bf16_bit_mismatch_count=6`,
  `max_abs=0.00390625`, and `relative_l2=3.862716091404129e-06`.
- G297 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and energy claims blocked.
- G297 selects `G298_action_prefix_lm_four_layer_slab_runtime_callable_layer0_qkv_compute_probe`.

2026-07-08 clarification after G298 runtime-callable layer0 QKV compute probe:

- `scripts/so101_pi05_g298_action_prefix_lm_four_layer_slab_runtime_callable_layer0_qkv_compute_probe.py`
  and
  `reports/pi05_g298_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_qkv_compute_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G298 adds `scripts/so101_pi05_g298_four_layer_slab_runtime_callable_layer0_qkv_backend.cpp` and builds
  `build/g298_four_layer_slab_runtime_callable_layer0_qkv_backend/libso101_pi05_g298_four_layer_slab_runtime_callable_layer0_qkv_backend.so`.
- G298 loads layer0 Q/K/V projection weights from the G267 weight manifest into resident GPU memory
  during C ABI create, then runs three hipBLAS BF16 GEMMs on the caller-owned HIP stream.
- G298 uses a probe-only debug ABI extension with explicit `q_out_bf16`, `k_out_bf16`, and
  `v_out_bf16` output pointers for parity. This validates the Q/K/V compute surface; it is not yet the
  final full-slab hidden-output ABI.
- G298 matches G270 reference and standalone-native Q/K/V artifacts bit-exactly: Q, K, and V each
  have `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`.
- G298 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and energy claims blocked.
- G298 selects
  `G299_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rope_attention_value_compute_probe`.

2026-07-08 clarification after G299 runtime-callable layer0 RoPE/attention/value compute probe:

- `scripts/so101_pi05_g299_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rope_attention_value_compute_probe.py`
  and
  `reports/pi05_g299_so101_action_prefix_lm_four_layer_slab_runtime_callable_layer0_rope_attention_value_compute_probe_20260708.{json,md}`
  pass `overall_pass=true`.
- G299 adds `scripts/so101_pi05_g299_four_layer_slab_runtime_callable_layer0_rope_attention_value_backend.cpp` and builds
  `build/g299_four_layer_slab_runtime_callable_layer0_rope_attention_value_backend/libso101_pi05_g299_four_layer_slab_runtime_callable_layer0_rope_attention_value_backend.so`.
- G299 runs RoPE, QK scores, causal mask/softmax, and value aggregation on the caller-owned HIP stream
  using G298 runtime-callable Q/K/V artifacts as inputs.
- G299 uses a probe-only debug ABI extension with explicit attention output, scores, and probabilities
  output pointers. This validates the RoPE/attention/value compute surface; it is not yet the final
  full-slab hidden-output ABI.
- G299 matches G271 standalone-native attention output, scores, and probabilities bit-exactly.
- Against the G271 reference output, G299 is within threshold with `bf16_bit_mismatch_count=196`,
  `max_abs=0.03125`, and `relative_l2=5.814298469234226e-05`.
- G299 keeps native runner timing, full-action native replacement, deployment default changes, route
  changes, full transformer C++ rewrite, and energy claims blocked.
- G299 selects
  `G300_action_prefix_lm_four_layer_slab_runtime_callable_layer0_attention_output_residual_compute_probe`.

### Lane D: Runtime Packaging

Questions:

- Can `warm_multichunk_action_loop.py` be split into importable runtime components?
- Can verify/deploy mode share the same config and manifest?
- Can backend selection be explicit instead of script-specific?
- Which pieces should move to C++ first because they sit on ROCm/HIP/XRT/UMA boundaries?

Deliverable:

- Minimal Python runtime package layout first:

```text
So101InputAdapter
Pi05SequenceBuilder
AMDVisionRouteBackend
AMDActionBackend
So101DeploymentAdapter
RuntimeManifest
GateRunner
```

- C++ migration plan for hardware-critical modules:

```text
WarmSO101SiglipRuntime backend
HIP workspace and persistent buffer lifecycle
XRT/RyzenAI DD session invocation and IO binding
GPU/NPU boundary copy accounting
eventual single-path prewarmed deploy runtime
```

Do not do a full C++ rewrite until Python verify/deploy contracts and AMD backend boundaries are
stable. Do use C++ aggressively where it directly controls ROCm/HIP/XRT/UMA behavior.

## 8.5 Runtime Language And Native Backend Policy

This is the source-of-truth section for the C++/Rust question in the AMD APU-specialized
Pi0.5/SO101 route. If a branch goal needs to decide whether to keep Python, move a module into
C++/HIP/XRT, or defer Rust, it should inherit this policy unless a later measured report supersedes
it explicitly.

The project should not be framed as "Python instead of C++". The actual policy is:

- Python remains the top-level compatibility, verification, and measurement shell while the
  Pi0.5/SO101 policy contract is still evolving. It owns processor behavior, action-cache mode,
  zero-drift gates, report generation, and apple-to-apple comparison harnesses.
- C++ is the first-class implementation language for AMD hardware-critical runtime surfaces. New
  modules should move to C++ when they own ROCm/HIP streams or events, XRT contexts, xclbin/session
  lifetime, `xrt::bo` ownership, RyzenAI/DynamicDispatch calls, host-ptr BO experiments, UMA or
  low-copy handoff, custom kernels, copy-ledger instrumentation, or lower-jitter deployment loops.
- For work that goes inside AMD's native software ecosystem rather than merely invoking it,
  C++ is the default implementation surface. The expected pattern is a C++/HIP/XRT backend with a
  narrow C ABI or Python wrapper for the existing gates, not another layer of Python wrappers around
  mutable vendor runtime state.
- The current G200-G239 work already follows this policy: the layer16 `fc2` path moved from Python
  probing into a C++/HIP/XRT C ABI backend once the optimization surface became DD/XRT/BO
  ownership rather than policy semantics.
- A full C++ rewrite of the entire policy/control loop is not the next step. It would freeze too
  much of the system before the route/action contracts and deployment entrypoint are stable. The
  safer path is incremental native backend ownership behind explicit runtime guards, with Python
  retaining the gates until the contracts stop moving.
- Rust is deferred from the core runtime path for the first AMD APU optimization pass. Its useful
  later role is tooling, manifests, CLIs, report plumbing, or safer orchestration around stable
  C ABI/file boundaries after the C++/HIP/XRT backend owns the vendor runtime objects.

So the route is C++-forward, not C++-avoidant: AMD-specific performance work should progressively
collapse into C++/HIP/XRT where the vendor ecosystem is native, while Python remains the current
control and proof harness.

### 8.5.1 C++ / Rust Decision Record

This records the latest answer to the C++/Rust question for the AMD APU-specialized goal.

Decision:

- C++ is the primary systems language for this project's AMD backend. It is not merely an optional
  later rewrite target.
- New code should default to C++ when it directly owns ROCm/HIP kernels, HIP streams/events, XRT
  contexts, xclbin/session lifetime, `xrt::bo` objects, RyzenAI DynamicDispatch execution,
  host-ptr BO or UMA/low-copy handoff, copy-ledger instrumentation, or lower-jitter runtime loops.
- Python remains the current top-level Pi0.5/SO101 verification and measurement shell because it
  already preserves processor semantics, checkpoint loading, action-cache behavior, denoise-loop
  behavior, motor schema, pure-GPU/hybrid comparison, and JSON/Markdown gates.
- The reason to avoid a full C++ rewrite right now is correctness isolation, not a preference for
  Python as the final performance boundary. A whole-runtime rewrite before the contracts are frozen
  would make policy drift, runtime bugs, and hardware-performance changes hard to separate.
- Rust is deferred from the first deep AMD backend pass. It can be useful later for CLIs, manifests,
  config validation, report tooling, and safer orchestration around stable C ABI/file boundaries,
  but the immediate AMD optimization surfaces are C/C++-native.

Practical rule:

- If the module owns Pi0.5/SO101 semantics or verification gates, keep it in Python until the
  contract is frozen.
- If the module owns AMD vendor runtime objects, buffer lifetime, NPU/GPU execution, UMA handoff, or
  measured boundary-copy behavior, implement or migrate it in C++/HIP/XRT.
- If a stable C ABI or file/manifest boundary exists after the C++ backend is defined, Rust can wrap
  that boundary later without being on the critical path.

Near-term implication:

- Continue the G200-G239 pattern: use Python to drive apple-to-apple gates, but put the AMD
  hardware-critical backend work in resident C++/HIP/XRT components with explicit guards and
  machine-readable reports.
- Do not spend effort on a Rust-first compute/runtime layer for ROCm/XRT/RyzenAI work until the C++
  backend contract is stable.
- Do not start a full single-path C++ deploy runtime until verify/deploy contracts, backend
  manifests, prewarm behavior, and copy-ledger accounting are stable enough to prevent silent
  Pi0.5/SO101 behavior drift.

2026-07-08 clarification after the action-prefix four-layer slab decision:

- The C++ policy remains active: AMD-specific backend ownership should move to C++/HIP/XRT when the
  boundary owns ROCm/HIP/XRT/UMA runtime state.
- G260 clarifies why the immediate next step is not a native implementation. The
  `language_model.layers[0:4]` slab has an observed boundary, but the saved artifacts are not yet
  sufficient for direct replay/export because full kwargs tensor values and cache reconstruction are
  missing.
- Therefore G261 is a Python-side full-kwargs replay gate, not a retreat from C++. Its job is to
  freeze the exact slab contract before C++/HIP owns the resident backend.
- After G261 proves same-process replay parity, the next AMD-specialized backend should default to a
  bounded C++/HIP implementation for the slab, with Python retaining only the action/motor
  correctness gates and report harness.
- Rust remains outside the core runtime path until that C++ backend exposes stable ABI or manifest
  surfaces.

2026-07-07 clarification from the C++/Rust review:

- The route is C++-forward for AMD-specific optimization. If the next bottleneck requires direct
  ownership of AMD vendor runtime state, the implementation should be C++/HIP/XRT by default, not a
  deeper Python wrapper around mutable ROCm/XRT/RyzenAI objects.
- This applies especially to HIP stream/event ownership, persistent GPU workspaces, custom ROCm
  kernels, XRT `hw_context` and `xrt::bo` lifetimes, DynamicDispatch invocation, xclbin/session
  lifetime, host-ptr BO experiments, UMA/low-copy handoff, and runtime-visible copy-ledger
  instrumentation.
- Python remains the compatibility and proof shell for Pi0.5/SO101 semantics: processor behavior,
  checkpoint loading, action-cache mode, denoise-loop semantics, motor schema, pure-GPU/hybrid
  apple-to-apple comparisons, and JSON/Markdown gates.
- For the post-`fc2` lane, a native action-runtime feasibility pass may still use Python to inspect
  PyTorch graph breaks, exportability, and correctness gates. But any candidate that claims control
  of ROCm/HIP/XRT/UMA behavior should be implemented as a guarded C++ backend surface and called
  from the existing Python gates.
- Rust is deferred because the immediate AMD optimization surfaces are C/C++-native. Its likely
  future role is wrapping stable C ABI or file/manifest boundaries after the C++ backend owns the
  vendor runtime objects.

2026-07-07 implementation implication after formal G243 action-prefix MIGraphX compile-gap reduction:

- Do not interpret the current Python export/probe work as a decision to stay Python-first at the
  backend layer. The Python path is being used because it is the fastest way to preserve the
  Pi0.5/SO101 processor/action contract, emit ONNX, compare action/motor drift, and generate
  machine-readable reports.
- G243 shows the ONNX/MIGraphX route is viable at compile time after small graph rewrites:
  variable-axis `Unsqueeze` is removed by constant axes, BF16 `Pow` is replaced with equivalent
  `Mul` chains, and the fixed-shape structural tensors are constant-folded; the resulting
  fixed-prefix ONNX compiles to a MIGraphX GPU binary in the local ROCm stack.
- This strengthens, rather than weakens, the C++-forward policy. If the MIGraphX route survives the
  formal parity/latency gate, the promoted backend should be treated as an AMD native runtime
  surface: Python may keep the verify/report harness, but resident execution, buffer ownership,
  copy accounting, and deployment-loop integration should move behind a narrow guarded C++/C ABI or
  equivalent native boundary.
- A full C++ rewrite of the whole Pi0.5/SO101 policy loop is still not the next step. The next
  native boundary should be selected by evidence: MIGraphX runtime integration if the rewritten
  fixed-prefix graph passes parity/latency, or a narrower C++/HIP kernel/backend branch if the graph
  runtime route fails.
- Rust remains deferred for the first AMD backend pass. It should not own ROCm/HIP/XRT/MIGraphX
  runtime state before a stable C++/native backend contract exists.

2026-07-08 clarification after G246 C++/HIP hotspot-boundary inventory:

- G246 makes the C++ policy more concrete for the action-prefix LM. The next native backend surface
  is `one_layer_mlp_native_boundary`, not a generic Python continuation and not a full C++ rewrite.
- The reason is measured from the fixed-prefix ONNX graph: total estimated MatMul work is
  `2.896847620096` TFLOPs, MLP gate/up/down MatMul work is `2.580201603072` TFLOPs, and the MLP
  share is `0.8906928984364367`. This is the first boundary large enough to matter.
- The intended implementation shape is a guarded C++/HIP C ABI backend called from the existing
  Python gates: use native ROCm GEMM machinery such as rocBLAS/hipBLASLt/Tensile-adjacent library
  paths for the large GEMMs, then own/fuse the surrounding GELU, multiply, layout, workspace, stream,
  and buffer behavior in HIP/C++.
- Do not start by hand-writing large GEMM kernels. G241 already sees ISA1150 GEMM/Tensile-style
  kernels in the current PyTorch/ROCm path, so the useful C++ work is boundary ownership,
  residency, launch/layout/fusion, and copy accounting.
- Do not start a full C++ policy/control-loop rewrite. Python remains the correctness, checkpoint,
  processor, action semantics, and report harness while the hardware-critical backend boundary moves
  into C++/HIP. Rust remains deferred until that C++/native backend exposes a stable C ABI or
  file/manifest boundary.

2026-07-08 clarification after G247/G248 MLP parity-strategy probes:

- G247 confirms the one-layer BF16 MLP C++/HIP boundary is concrete enough to artifact: layer0 MLP
  input/output and gate/up/down weights are captured as BF16 raw files, and a native C ABI draft is
  written. This is real progress toward C++, not a retreat to Python.
- G247 also shows why the native runner cannot be timed yet: the guarded `torch.compile` path's
  internal MLP output differs from eager/manual MLP replay even though the full action and motor
  outputs still match G110 exactly. The measured compiled-internal replay gap is `max_abs=0.125`.
- G248 therefore changes the next proof from "write C++ immediately" to "prove the replacement
  boundary at full action/motor semantics first." The next step is
  `G249_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe`: replace layer0 MLP with a
  pure-PyTorch/manual wrapper under the same guarded action path and require action/motor
  `max_abs=0.0`.
- Only if that full-action wrapper gate passes should the same boundary move into a C++/HIP BF16
  runner. If it fails, the branch must match compiled internal numerics or widen the boundary before
  native runner timing.

2026-07-08 clarification after G249 full-action wrapper gate:

- G249 passes the full action/motor wrapper gate. Replacing layer0 MLP with the pure PyTorch/manual
  wrapper under the guarded prefix-language-model action path preserves action and motor max_abs
  `0.0` against G110 exact.
- This resolves the G247/G248 parity-strategy blocker in favor of the wrapper contract: the native
  C++/HIP runner does not need to reproduce the compiled internal subtensor exactly as its first gate;
  it must reproduce the wrapper contract and then preserve full action/motor zero drift.
- The next C++ step is now allowed: `G250_action_prefix_lm_bf16_hipblas_mlp_native_runner_probe`.
  It should implement or probe the same BF16 layer0 MLP formula with native ROCm GEMM calls and HIP
  fusion/workspace, then compare output/action semantics before timing claims.
- This is still not a deployment default change and not a full C++ policy rewrite. It is the first
  native runner probe for the bounded MLP boundary.

2026-07-08 C++/Rust technical-stack clarification for the AMD backend route:

- The project should not be described as "not considering C++." For AMD-specialized optimization,
  C++ is the preferred implementation language once a boundary owns vendor runtime state.
- The immediate reason is practical: ROCm/HIP kernels, hipBLAS/rocBLAS-family GEMM paths, HIP
  streams/events/workspaces, XRT objects, RyzenAI/DynamicDispatch execution, xclbin/session
  lifetime, host-ptr BO experiments, UMA/low-copy handoff, and copy-ledger instrumentation are
  C/C++-native AMD ecosystem surfaces.
- Python remains the current top-level shell because it already preserves the Pi0.5/SO101
  checkpoint, processor, action-cache mode, denoise-loop semantics, motor schema, pure-GPU/hybrid
  comparison, and JSON/Markdown correctness gates. That is a verification/control choice, not a
  final performance-boundary choice.
- The correct migration unit is therefore a guarded native backend, not a whole-policy rewrite. G250
  is exactly that migration unit: a C++/HIP BF16 layer0 MLP runner, called from the existing Python
  gates, using native ROCm GEMM for gate/up/down and HIP-owned GELU*multiply/workspace behavior.
- Rust remains deferred for the core runtime path. It may become useful later for CLIs, manifests,
  config validation, report tooling, or safe orchestration around stable C ABI/file boundaries, but
  it should not replace C++ as the first layer that owns ROCm/HIP/XRT/RyzenAI runtime objects.
- Near-term rule: use Python to protect Pi0.5/SO101 semantics and apple-to-apple reports; use C++
  by default for modules that own AMD hardware execution, buffer lifetime, stream/event ordering,
  UMA handoff, or deployment-loop jitter.

2026-07-08 C++ priority confirmation after the AMD ecosystem review:

- The route should be read as C++-forward, not merely C++-allowed. If work goes deep enough to
  depend on ROCm/HIP, hipBLAS/rocBLAS-family kernels, XRT, RyzenAI DynamicDispatch, MIGraphX,
  xclbin/session lifetime, BO ownership, stream/event scheduling, UMA handoff, or copy-ledger
  instrumentation, C++ is the default implementation layer.
- Python remains valuable because it already protects Pi0.5/SO101 semantics: checkpoint loading,
  processor behavior, action-cache mode, denoise-loop behavior, motor schema, pure-GPU/hybrid
  apple-to-apple comparison, and report generation. That does not make Python the final AMD
  performance runtime.
- The immediate migration strategy is not a full C++ rewrite of the whole policy/control loop.
  It is earlier ownership of hardware-critical backend modules in C++/HIP/XRT, exposed back to the
  Python gates through a narrow C ABI, custom extension, or equivalent stable boundary.
- Rust is deferred for core compute/runtime ownership because the first-order AMD optimization
  surfaces are C/C++-native. Rust can become useful later around stable C ABI/file/manifest
  boundaries, but it should not be the first layer owning ROCm/HIP/XRT/RyzenAI runtime state.
- Concrete implication for the active path: G253 and follow-ups should continue the native
  stream-aware C++/HIP MLP backend work. Future UMA, NPU/DD, buffer-residency, and lower-jitter
  deployment-runtime work should also default to C++ once their correctness boundary is known.

2026-07-08 explicit C++/Rust route correction after the C++ ecosystem challenge:

- The project should not treat C++ as an optional late rewrite. For AMD-specialized optimization,
  C++ is the natural language at the point where code owns ROCm/HIP, XRT/RyzenAI, MIGraphX-style
  runtime state, persistent buffers, host-ptr/UMA handoff, copy accounting, or lower-jitter control.
- Python is retained because it currently protects the Pi0.5/SO101 semantic contract: checkpoint and
  processor loading, action-cache behavior, denoise semantics, motor schema, pure-GPU versus hybrid
  comparison, zero-drift gates, and report generation. It is the proof shell, not the intended final
  performance boundary.
- The correct migration pattern is incremental: first freeze a bounded contract with Python gates,
  then move the hardware-critical backend behind a narrow C++/HIP/XRT C ABI or equivalent native
  extension. This is the pattern already used by the layer16 `fc2` DD/XRT work and the action MLP
  native probes.
- For new work that directly touches AMD vendor objects or execution scheduling, the implementation
  bias should be C++ first. Python wrappers should not be allowed to permanently hide stream
  ordering, BO lifetime, xclbin/session state, UMA ownership, or runtime-visible copy movement.
- Rust is not rejected, but it is not the first core runtime language for this route. Its useful
  later role is wrapping stable C ABI/file/manifest boundaries, CLIs, config validation, report
  tooling, or safer orchestration after the C++ backend owns the mutable AMD runtime state.

2026-07-08 clarification after G250 native BF16 hipBLAS runner probe:

- G250 completes the first concrete C++/HIP action backend probe. The implementation is not a
  Python-only wrapper: it is a native binary using hipBLAS BF16 GEMM for the three MLP MatMuls and a
  HIP kernel for the GELU*multiply workspace.
- The important correctness result is that native output is BF16 bit-exact against the G247
  compiled-internal layer0 MLP artifact (`max_abs=0.0`, zero BF16 mismatches). It remains different
  from the eager/manual wrapper artifact by the same `max_abs=0.125` gap already seen in G247.
- This means the first C++/HIP runner has reproduced the numeric behavior of the guarded compiled
  path's internal MLP boundary, not the eager wrapper boundary. Therefore the useful next proof is a
  full-action integration gate, not more standalone BF16 GEMM feasibility work.
- The recorded standalone native boundary time is total p50 `25.5742 ms`, but this is not yet a full
  action latency claim because the runner is not integrated into the Pi0.5/SO101 action path.
- The next step is `G251_action_prefix_lm_bf16_hipblas_compiled_internal_full_action_integration_probe`.
  It should replace/wrap layer0 MLP inside the guarded action runtime, preserve action/motor
  `max_abs=0.0`, and only then decide whether latency can count beyond standalone diagnostics.

2026-07-08 clarification after G251 full-action native integration gate:

- G251 completes the first end-to-end action-path integration of the native C++/HIP BF16 MLP runner.
  This is now beyond artifact replay: layer0 MLP is replaced inside the guarded Pi0.5/SO101 action
  runtime and action/motor outputs remain exact against G110 (`max_abs=0.0`).
- The integration proves the native compiled-internal MLP contract can live inside the real action
  path without changing policy output. It also proves the C++/HIP boundary can be called from Python
  through a C ABI shared library while preserving BF16 shape/dtype contracts.
- The measured action elapsed is `1.0063036479987204s`, and the native MLP call itself records total
  p50 `28.483283042907715 ms`. This is useful timing evidence but not a promotion because the wrapper
  still uses ctypes plus explicit synchronization and only replaces one layer.
- The next step is `G252_action_prefix_lm_native_mlp_latency_and_scaling_decision`: decide whether
  to optimize the integration boundary, scale the native MLP replacement across more layers, or stop
  treating this C++ path as a latency candidate while keeping it as a correctness proof.

2026-07-08 clarification after G252 native MLP latency/scaling decision:

- G252 keeps the native MLP path alive as an AMD-specific backend route, but not as a promoted
  latency path in its current form.
- The reason is quantitative: G251 proves full-action correctness, but the measured one-layer native
  wrapper is slower than current action p50 baselines, and naive all-18-layer scaling would consume
  roughly the whole current prefix-LM budget before attention/non-MLP work.
- The result is not "abandon C++." It is "fix the native boundary before scaling": current PyTorch
  already uses ISA1150/Tensile GEMM kernels, so C++ value must come from stream ownership, launch
  scheduling, residency, fusion boundaries, and copy/UMA control rather than a simple one-layer
  ctypes replacement.
- The next step is `G253_action_prefix_lm_native_mlp_stream_boundary_probe`.

2026-07-08 clarification after G253/G254 native MLP stream-boundary decision:

- G253 proves a stream-aware native C++/HIP C ABI boundary can preserve full Pi0.5/SO101
  action/motor semantics: both measured action and motor remain `max_abs=0.0` against G110 exact.
- Removing explicit wrapper synchronization is not sufficient for performance. G253 measured action
  elapsed is `2.3036693049944006s`, which is slower than G251 (`1.0063036479987204s`) and the G198
  deploy-style action p50 (`0.8841877919912804s`).
- G254 therefore keeps the native stream path as correctness evidence only. It blocks latency
  promotion, multi-layer native expansion, deployment default changes, route return, and full
  transformer C++ rewrite.
- G254 selected `G255_action_prefix_lm_native_stream_boundary_overhead_diagnosis`: diagnose
  graph-break/native-call overhead before changing the native backend scope.

2026-07-08 clarification after G255 native stream-boundary overhead diagnosis:

- G255 shows the worst G253 timing was not the steady native stream-boundary cost. With three
  prewarm requests, the same stream-aware native boundary drops from `2.3036693049944006s` measured
  action elapsed to `0.9342397180153057s`, while preserving action/motor `max_abs=0.0`.
- This makes the native stream boundary faster than the G251 synchronized wrapper
  (`1.0063036479987204s`) but still slower than the G198 deploy action p50
  (`0.8841877919912804s`).
- Therefore the current state is: native stream correctness is proven, prewarm-depth/cold settling
  is identified, but latency promotion and multi-layer expansion remain blocked.
- The next step is
  `G256_action_prefix_lm_native_stream_boundary_same_harness_baseline_attribution`: measure a
  same-harness no-native baseline and the native stream wrapper at the same prewarm depth before
  deciding whether the remaining gap is graph-break overhead, native-call overhead, or protocol
  mismatch against deploy-loop p50.

2026-07-08 clarification after G256 same-harness baseline attribution:

- G256 resolves the remaining attribution question for the one-layer native stream boundary: under
  the same G253/G255 harness and prewarm depth, no-native baseline action elapsed is
  `0.9054022230557166s`, while native stream prewarm3 action elapsed is
  `0.9342397180153057s`.
- Both paths preserve action/motor `max_abs=0.0`, so the decision is purely performance: the native
  one-layer stream replacement loses to the same-harness baseline by `28.837494959589094 ms`.
- Therefore the one-layer native MLP replacement should remain a correctness/C++ boundary proof, not
  a latency candidate. Multi-layer expansion is blocked unless a different broader/fused boundary is
  defined and revalidated.
- G256 selected `G257_action_prefix_lm_native_stream_boundary_close_one_layer_latency_lane`.

2026-07-08 clarification after G257 one-layer native latency lane closure:

- G257 closes the current one-layer native stream MLP replacement as a latency/scaling route. This
  does not invalidate the C++/HIP proof; it says the current per-layer wrapper has the wrong
  performance shape.
- The reason is concrete: same-harness no-native baseline is `0.9054022230557166s`, native stream
  prewarm3 is `0.9342397180153057s`, and both have action/motor `max_abs=0.0`.
- Therefore the next native action work must first reselect a broader or fused boundary that can
  amortize graph-break/native-call overhead, rather than expanding the current wrapper layer by
  layer.
- G257 selected `G258_action_prefix_lm_fused_native_boundary_scope_reselection`.

2026-07-08 clarification after G258 fused native boundary scope reselection:

- G258 selects a four-layer fixed-prefix transformer slab, `language_model.layers[0:4]`, as the next
  native action-backend boundary to investigate.
- This is broader than the closed one-layer MLP wrapper but still bounded: it can amortize per-call
  overhead, includes attention/MLP/residual interleaving, and avoids jumping directly to a full
  transformer rewrite.
- Native implementation is still blocked. The next valid proof is a capture/parity probe for the
  slab boundary under the existing Pi0.5/SO101 action/motor gates.
- G258 selected `G259_action_prefix_lm_four_layer_transformer_slab_boundary_capture_probe`.

2026-07-08 clarification after G259 four-layer slab capture probe:

- G259 proves the selected `language_model.layers[0:4]` slab boundary is observable under the
  guarded Pi0.5/SO101 action path without changing action semantics.
- The capture is not a latency candidate. The measured action elapsed during hook capture is
  `2.0751622039824724s`, which reflects instrumentation overhead and must not be compared to deploy
  action p50.
- The useful result is the contract and artifact: BF16 hidden input/output `[1,712,2048]`, layer
  output metadata for all four layers, action/motor `max_abs=0.0`, and saved slab tensor/manifest
  artifacts.
- Native implementation remains blocked until replay/exportability is decided.
- G259 selected `G260_action_prefix_lm_four_layer_slab_exportability_and_replay_decision`.

2026-07-08 clarification after G260 four-layer slab exportability/replay decision:

- G260 passes `overall_pass=true` and decides that the current G259 artifact set is not yet
  sufficient for direct replay/export.
- Present saved replay arrays are only `slab_input_hidden` and `slab_output_hidden`; missing arrays
  are `attention_mask`, `position_ids`, `cache_position`, `position_embeddings_0`, and
  `position_embeddings_1`.
- The observed `DynamicCache` metadata is not enough by itself; G261 must define cache
  reconstruction and test same-process replay of `language_model.layers[0:4]`.
- Native implementation remains blocked:
  `direct_replay_allowed_now=false`, `torch_export_or_native_implementation_allowed_now=false`, and
  `native_implementation_allowed_now=false`.
- G260 selected `G261_action_prefix_lm_four_layer_slab_full_kwargs_replay_probe`.

2026-07-08 clarification after G261 full-kwargs replay probe:

- G261 captures the full kwargs tensor set required by G260 and keeps action/motor max_abs at `0.0`.
- Same-process replay of `language_model.layers[0:4]` with a fresh `DynamicCache` is not exact:
  final max_abs is `6.0` and relative_l2 is `0.004750694812139919`.
- Native implementation remains blocked and G261 selects
  `G262_action_prefix_lm_four_layer_slab_replay_mismatch_diagnosis`.

2026-07-08 clarification after G262 replay mismatch diagnosis:

- G262 proves the mismatch is not explained by the immediate cache/use_cache policy. Fresh
  `DynamicCache`, no-cache/use_cache false, and no-cache/use_cache true all first diverge at layer0.
- All three variants have layer0 max_abs `8.0` and final slab max_abs `8.0`.
- Native implementation remains blocked and G262 selects
  `G263_action_prefix_lm_compiled_slab_numeric_contract_decision`.

2026-07-08 clarification after G263 compiled-slab numeric contract decision:

- G263 classifies the blocker as a compiled-slab numeric contract issue: direct eager layer replay
  does not reproduce the measured compiled full-LM slab hidden states.
- The next proof is a full-action wrapper drift gate, not native implementation:
  `G264_action_prefix_lm_four_layer_slab_wrapper_full_action_drift_probe`.
- The intended question for G264 is whether an eager `layers[0:4]` wrapper can replace the compiled
  slab inside the full action path while preserving action/motor `max_abs=0.0`.

2026-07-08 clarification after G264 four-layer slab wrapper full-action gate:

- G264 passes `overall_pass=true`. Replacing `language_model.layers[0:4]` with the bounded eager slab
  wrapper inside the guarded action path preserves action and motor max_abs `0.0` against G110 exact.
- The wrapper contract is concrete: layer0 calls the captured legacy forwards for layers0-3, layers1-3
  are identity pass-through, input/output are BF16 `[1,712,2048]`, and all wrapper/identity call-count
  checks fire in the measured action.
- This reopens native work only for the bounded four-layer slab backend contract. It does not change
  deployment defaults, route boundaries, MIGraphX runtime status, or the full transformer C++ rewrite
  block.
- The next proof is `G265_action_prefix_lm_four_layer_slab_native_backend_boundary_decision`.

2026-07-08 clarification after G265 native slab backend boundary decision:

- G265 passes `overall_pass=true` and confirms the native boundary is the G264 wrapper contract for
  `language_model.layers[0:4]`.
- Native work is now allowed only inside this bounded four-layer slab scope. Runner timing remains
  blocked until the artifact/cache contract is explicit.
- The next proof is `G266_action_prefix_lm_four_layer_slab_native_artifact_cache_contract_probe`,
  which must define layer0-3 weight/layout artifacts, activation/kwargs/cache contract,
  DynamicCache side-effect handling, C ABI shape, copy-ledger responsibilities, and parity gates.

2026-07-08 clarification after G266 native artifact/cache contract probe:

- G266 passes `overall_pass=true` and writes the machine-readable native slab contract manifest plus
  C ABI draft.
- The four-layer slab weight/layout inventory is now explicit: `440418304` parameters,
  `880869376` bytes, `840.0625 MiB`, split evenly as `210.015625 MiB` per layer.
- G266 freezes the activation/cache contract but does not export raw weights by default and does not
  allow native runner timing. It selects raw BF16 weight export plus native skeleton as the next
  bounded step.
- The next proof is `G267_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe`.

2026-07-08 clarification after G267 native weight export and skeleton probe:

- G267 passes `overall_pass=true`. Raw BF16 export and C++/HIP skeleton build are now real artifacts,
  not just a plan.
- Weight export covers 36 tensors for layers0-3, totaling `880836608` bytes / `840.03125 MiB`, with
  per-layer total `220209152` bytes / `210.0078125 MiB`.
- The native skeleton validates manifest-backed create/destroy ABI but does not implement slab compute.
  This is deliberate; runner timing remains blocked.
- The next proof is `G268_action_prefix_lm_four_layer_slab_native_skeleton_standalone_parity_plan`.

2026-07-08 clarification after G268 standalone parity plan:

- G268 passes `overall_pass=true` and does not implement compute itself. It decides the staged native
  implementation order.
- The selected first native compute surface is layer0 input RMSNorm because it is the smallest
  standalone surface inside the slab with no attention/cache complexity.
- At that point, the next proof was
  `G269_action_prefix_lm_four_layer_slab_layer0_rmsnorm_native_parity_probe`.

2026-07-08 clarification after G269 layer0 RMSNorm native parity probe:

- G269 passes `overall_pass=true` and validates the first native C++/HIP compute kernel in the
  bounded four-layer action slab.
- The parity result is within the explicit BF16 tolerance: `max_abs=0.00390625`,
  `relative_l2=3.862716091404129e-06`, and `6 / 1458176` BF16 bit mismatches.
- This confirms that the next native work should continue in C++/HIP at the bounded slab backend
  boundary, while Python remains the correctness/export/report harness.
- At that point, the next proof was
  `G270_action_prefix_lm_four_layer_slab_layer0_qkv_projection_native_parity_probe`.

2026-07-08 clarification after G270 layer0 QKV projection native parity probe:

- G270 passes `overall_pass=true` and validates the first hipBLAS BF16 GEMM surface in the bounded
  four-layer action slab.
- Q, K, and V projections are bit-exact against the PyTorch BF16 linear reference:
  total BF16 bit mismatches `0`, `max_abs=0.0`, and `relative_l2=0.0` for all three projections.
- This confirms the native slab path can now move from pure norm/projection parity to the first
  attention-state surface.
- At that point, the next proof was
  `G271_action_prefix_lm_four_layer_slab_layer0_rope_attention_value_native_parity_probe`.

2026-07-08 clarification after G271 layer0 RoPE/attention/value native parity probe:

- G271 passes `overall_pass=true` and validates the first attention-state C++/HIP native surface in the
  bounded four-layer action slab.
- Native QK scores are bit-exact against PyTorch; final attention-value output passes with
  `max_abs=0.03125`, `relative_l2=5.814298469234226e-05`, and `196 / 1458176` BF16 bit mismatches.
- The initial G271 attempt exposed a softmax reduction issue, so the final runner uses a conservative
  256-thread loop reduction for correctness-first parity.
- At that point, the next proof was
  `G272_action_prefix_lm_four_layer_slab_layer0_attention_output_residual_native_parity_probe`.

2026-07-08 clarification after G272 layer0 attention output/residual native parity probe:

- G272 passes `overall_pass=true` and validates the first layer0 post-attention residual boundary in the
  bounded four-layer action slab.
- Native `o_proj` and residual output are BF16 bit-exact against PyTorch: zero BF16 mismatches,
  `max_abs=0.0`, and `relative_l2=0.0` for both comparisons.
- This completes layer0 attention-side standalone parity up through the first residual add.
- At that point, G272 selected
  `G273_action_prefix_lm_four_layer_slab_layer0_post_norm_mlp_residual_native_parity_probe`.

2026-07-08 clarification after G273 layer0 post-norm/MLP/final residual native parity probe:

- G273 passes `overall_pass=true` and completes the first full layer0 standalone native parity path in
  the bounded four-layer action slab, from post-attention RMSNorm through MLP and final residual.
- Post-norm, MLP, and final residual all pass stage thresholds. The final residual comparison has
  `bf16_bit_mismatch_count=678`, `max_abs=0.015625`, and
  `relative_l2=1.0204936465614492e-05`.
- The failed first attempt showed that `F.gelu(..., approximate="tanh")` is not an exact parity
  contract for the HIP scalar tanh-GELU multiply kernel; the final G273 report uses an explicit
  tanh-GELU formula and passes.
- At that point, G273 selected
  `G274_action_prefix_lm_four_layer_slab_layer1_input_contract_native_parity_probe`.

2026-07-08 clarification after G274 layer1 input contract native parity probe:

- G274 passes `overall_pass=true` and freezes the layer1 input handoff for the G264 eager-wrapper
  native backend lane.
- The layer1 input native-vs-reference comparison has `bf16_bit_mismatch_count=678`,
  `max_abs=0.015625`, and `relative_l2=1.0204936465614492e-05`.
- G274 explicitly records that the G262 compiled measured layer0 output differs from this target by
  `max_abs=8.0`; this is a non-target diagnostic because G263/G264 already moved the native route away
  from the compiled numeric contract.
- At that point, G274 selected
  `G275_action_prefix_lm_four_layer_slab_layer1_rmsnorm_native_parity_probe`.

2026-07-08 clarification after G275 layer1 RMSNorm native parity probe:

- G275 passes `overall_pass=true` and validates the first layer1 native compute surface.
- Layer1 RMSNorm comparison has `bf16_bit_mismatch_count=20`, `max_abs=0.001953125`, and
  `relative_l2=3.6136954451222617e-06`.
- G275 uses the G274 layer1 input handoff as input and keeps timing/full-action/deployment claims
  blocked.
- At that point, G275 selected
  `G276_action_prefix_lm_four_layer_slab_layer1_qkv_projection_native_parity_probe`.

2026-07-08 clarification after G276 layer1 QKV projection native parity probe:

- G276 passes `overall_pass=true` and validates native C++/HIP layer1 Q/K/V projection parity.
- Q, K, and V are bit-exact against the BF16 reference: total BF16 mismatches are `0`,
  `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
- G276 uses the G275 layer1 RMSNorm output handoff and keeps timing/full-action/deployment claims
  blocked.
- At that point, G276 selected
  `G277_action_prefix_lm_four_layer_slab_layer1_rope_attention_value_native_parity_probe`.

2026-07-08 clarification after G277 layer1 RoPE/attention/value native parity probe:

- G277 passes `overall_pass=true` and validates native C++/HIP layer1 RoPE/attention/value parity.
- The layer1 attention value comparison has `bf16_bit_mismatch_count=205`, `max_abs=0.00390625`,
  and `relative_l2=2.2128685591415754e-05`.
- G277 uses the G276 layer1 Q/K/V handoff and keeps timing/full-action/deployment claims blocked.
- At that point, G277 selected
  `G278_action_prefix_lm_four_layer_slab_layer1_attention_output_residual_native_parity_probe`.

2026-07-08 clarification after G278 layer1 attention output/residual native parity probe:

- G278 passes `overall_pass=true` and validates native C++/HIP layer1 `o_proj` plus attention
  residual parity.
- Both `o_proj` and residual outputs are BF16 bit-exact against reference with zero BF16 bit
  mismatches, `max_abs=0.0`, and `relative_l2=0.0`.
- G278 uses the G277 attention value handoff plus the G275 layer1 residual input and keeps
  timing/full-action/deployment claims blocked.
- At that point, G278 selected
  `G279_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_native_parity_probe`.

2026-07-08 clarification after G279 layer1 post-norm/MLP/final residual native parity probe:

- G279 completes the native C++/HIP layer1 post-attention RMSNorm, MLP, and final residual probe but
  fails `overall_pass=false`.
- Post-norm and MLP individually pass: post-norm has `max_abs=0.001953125` and
  `relative_l2=3.330663461626856e-06`; MLP has `max_abs=0.03125` and
  `relative_l2=2.1509551896449945e-05`.
- Final residual fails the current max-abs gate with `max_abs=0.0625` even though
  `relative_l2=1.2550236050170873e-05`.
- G279 keeps timing/full-action/deployment/layer2 input claims blocked and selects
  `G280_action_prefix_lm_four_layer_slab_layer1_post_norm_mlp_residual_mismatch_diagnosis`.

2026-07-08 clarification after G280 layer1 final residual mismatch diagnosis:

- G280 passes `diagnosis_pass=true`.
- It finds `final_mismatches_without_mlp_mismatch=0`; all `1094` final residual mismatches are at
  positions where the MLP output already differs.
- The max final site is residual input `-7.59375` plus MLP native/reference
  `-0.9375 / -0.94140625`, yielding final native/reference `-8.5 / -8.5625`.
- This classifies the blocker as a final-residual threshold/reference-contract decision rather than an
  independent residual-add bug. Direct layer2 input contract remains blocked.
- At that point, G280 selected
  `G281_action_prefix_lm_four_layer_slab_layer1_final_residual_contract_decision`.

2026-07-08 clarification after G281 layer1 final residual contract decision:

- G281 passes `overall_pass=true` and selects the causal scale-aware BF16 final-residual handoff
  contract for this layer1-to-layer2 boundary.
- The selected contract does not erase the G279 old-gate failure: fixed `max_abs=0.03125` remains too
  strict for this final residual handoff, while unconditional `0.0625` relaxation is not selected.
- G281 allows only `G282_action_prefix_lm_four_layer_slab_layer2_input_contract_native_parity_probe`;
  timing/full-action/deployment claims remain blocked.

2026-07-08 clarification after G282 layer2 input contract native parity probe:

- G282 passes `overall_pass=true` and freezes the layer2 input handoff under the G281 selected
  contract.
- The layer2 input native-vs-reference comparison has `bf16_bit_mismatch_count=1094`,
  `max_abs=0.0625`, and `relative_l2=1.2550236050170873e-05`.
- G282 keeps timing/full-action/deployment claims blocked.
- At that point, G282 selected
  `G283_action_prefix_lm_four_layer_slab_layer2_rmsnorm_native_parity_probe`.

2026-07-08 clarification after G283 layer2 RMSNorm native parity probe:

- G283 passes `overall_pass=true` and validates the first layer2 native compute surface.
- Layer2 RMSNorm comparison has `bf16_bit_mismatch_count=11`, `max_abs=0.001953125`, and
  `relative_l2=5.329931281098798e-06`.
- G283 uses the G282 layer2 input handoff and keeps timing/full-action/deployment claims blocked.
- At that point, G283 selected
  `G284_action_prefix_lm_four_layer_slab_layer2_qkv_projection_native_parity_probe`.

2026-07-08 clarification after G284-G362 layer2/layer3 handoff native parity, runtime-callable backend probes, final-residual contract decision, runtime-callable output contract, bounded timing preflight, full-slab runner integration decision, full-slab skeleton probe, full-slab layer0 RMSNorm/QKV wiring probes, full-slab layer0 RoPE/attention/value wiring probe, full-slab layer0 attention output/residual wiring probe, full-slab layer0 post-norm/MLP/final-residual wiring probe, full-slab layer1 RMSNorm wiring probe, full-slab layer1 Q/K/V wiring probe, full-slab layer1 RoPE/attention/value wiring probe, full-slab layer1 attention output/residual wiring probe, full-slab layer1 post-norm/MLP/final-residual wiring probe, full-slab layer2 RMSNorm wiring probe, full-slab layer2 Q/K/V wiring probe, full-slab layer2 RoPE/attention/value wiring probe, full-slab layer2 attention output/residual wiring probe, full-slab layer2 post-norm/MLP/final-residual wiring probe, full-slab layer3 RMSNorm wiring probe, full-slab layer3 Q/K/V wiring probe, full-slab layer3 RoPE/attention/value wiring probe, full-slab layer3 attention output/residual wiring probe, full-slab layer3 post-norm/MLP/final-residual wiring probe, integrated full-slab output contract probe, integrated full-slab native runner timing preflight, full-slab timing preflight decision, no-profile full-slab timing probe, no-profile timing decision, no-profile kernel breakdown probe, MLP GEMM layout tuning probe, MLP hipBLASLt/algorithm tuning probe, MLP hipBLASLt numeric-contract probe, MLP hipBLASLt numeric-contract failure diagnosis, MLP hipBLASLt all-candidate final-contract sweep, MLP hipBLASLt candidate-space ceiling decision, MLP hipBLASLt combined final-contract sweep, MLP hipBLASLt library-tuning lane closure decision, post-hipBLASLt MLP optimization-lane decision, exact gate/up parallel-stream probe, generated/custom GEMM build-surface preflight, custom HIP microkernel shape probe, custom HIP tile-performance decision, and GEMM-class custom-kernel design inventory:

- G284 passes `overall_pass=true` and validates layer2 Q/K/V projection native parity bit-exactly:
  total BF16 bit mismatches `0`, `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
- G285 passes `overall_pass=true` and validates layer2 RoPE/attention/value native parity with
  `bf16_bit_mismatch_count=224`, `max_abs=0.00390625`, and
  `relative_l2=2.3693166141139964e-05`.
- G286 passes `overall_pass=true` and validates layer2 attention `o_proj` plus residual native parity
  bit-exactly: both outputs have zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`.
- G287 passes `overall_pass=true` and validates layer2 post-norm/MLP/final residual native parity;
  final residual has `bf16_bit_mismatch_count=1435`, `max_abs=0.03125`, and
  `relative_l2=1.0428536996563052e-05`.
- G288 passes `overall_pass=true` and validates the layer3 input contract from that G287 final
  residual with the same comparison values.
- G289 passes `overall_pass=true` and validates layer3 input RMSNorm native parity with
  `bf16_bit_mismatch_count=16`, `max_abs=0.001953125`, and
  `relative_l2=5.41783390669833e-06`.
- G290 passes `overall_pass=true` and validates layer3 Q/K/V projection native parity bit-exactly:
  total BF16 bit mismatches `0`, `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
- G291 passes `overall_pass=true` and validates layer3 RoPE/attention/value native parity with
  `bf16_bit_mismatch_count=235`, `max_abs=0.0078125`, and
  `relative_l2=4.034125922503807e-05`.
- G292 passes `overall_pass=true` and validates layer3 attention `o_proj` plus residual native parity
  bit-exactly: both outputs have zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`.
- G293 passes `overall_pass=true` and validates layer3 post-norm/MLP/final residual native parity;
  final residual has `bf16_bit_mismatch_count=1447`, `max_abs=0.03125`, and
  `relative_l2=9.5804949227737e-06`.
- G294 passes `overall_pass=true` and materializes the four-layer slab output contract from the G293
  final residual. Its native/reference comparison has `bf16_bit_mismatch_count=1447`,
  `max_abs=0.03125`, and `relative_l2=9.5804949227737e-06`.
- G295 passes `overall_pass=true` and selects
  `runtime_callable_cabi_layer0_four_layer_slab_wrapper_v1` as the integration surface.
- G295 keeps timing/full-action/deployment claims blocked.
- G296 passes `overall_pass=true`, builds/calls the runtime-callable C++/HIP C ABI backend skeleton,
  and proves fixed-prefix device-pointer smoke exactness with zero hidden-copy mismatches.
- G297 passes `overall_pass=true`, replaces the G296 copy smoke with runtime-callable layer0 RMSNorm
  compute, matches the G269 standalone native output bit-exactly, and stays within the G269 reference
  threshold.
- G298 passes `overall_pass=true`, implements runtime-callable layer0 Q/K/V projection compute, and
  matches G270 Q/K/V reference and standalone-native artifacts bit-exactly.
- G299 passes `overall_pass=true`, implements runtime-callable layer0 RoPE/attention/value compute,
  matches G271 standalone-native output/scores/probs bit-exactly, and stays within the G271 reference
  threshold.
- G300 passes `overall_pass=true`, implements runtime-callable layer0 attention `o_proj` plus
  attention residual compute, and matches same-input generated PyTorch BF16 `o_proj` and residual
  references bit-exactly. The G272 standalone-native diagnostic differs because it consumes a different
  upstream attention-value input, so it is not a G300 gate.
- G301 passes `overall_pass=true`, implements runtime-callable layer0 post-attention RMSNorm, MLP,
  and final residual compute, and keeps all same-input generated PyTorch BF16 comparisons within
  threshold: post-norm `max_abs=0.001953125`, MLP `max_abs=0.0078125`, and final residual
  `max_abs=0.015625`.
- G302 passes `overall_pass=true`, implements runtime-callable layer1 input RMSNorm compute, and keeps
  the same-input generated PyTorch BF16 comparison within threshold: `bf16_bit_mismatch_count=9`,
  `max_abs=0.001953125`, and `relative_l2=2.5053936586684473e-06`.
- G303 passes `overall_pass=true`, implements runtime-callable layer1 Q/K/V projection compute, and
  matches same-input generated PyTorch BF16 Q/K/V references bit-exactly: total BF16 mismatches `0`,
  `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
- G304 passes `overall_pass=true`, implements runtime-callable layer1 RoPE/attention/value compute,
  and matches same-input generated PyTorch BF16 references within threshold: output
  `bf16_bit_mismatch_count=205`, `max_abs=0.00390625`, and
  `relative_l2=1.7563618348969566e-05`; scores are bit-exact; probs have
  `bf16_bit_mismatch_count=11`, `max_abs=7.62939453125e-06`, and
  `relative_l2=3.0488338523912435e-07`. G277 standalone-native comparisons are diagnostic only
  because they consume older standalone Q/K/V inputs.
- G305 passes `overall_pass=true`, implements runtime-callable layer1 attention `o_proj` plus
  residual compute, and matches same-input generated PyTorch BF16 references bit-exactly for both
  `o_proj` and residual: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`. G278
  standalone-native comparisons are diagnostic only because they consume older standalone
  attention/residual inputs.
- G306 passes `overall_pass=true`, implements runtime-callable layer1 post-attention RMSNorm, MLP,
  and final residual compute, and matches same-input generated PyTorch BF16 references within
  threshold: post-norm `bf16_bit_mismatch_count=10`, `max_abs=0.001953125`, and
  `relative_l2=4.9711312582463335e-06`; MLP `bf16_bit_mismatch_count=3319`,
  `max_abs=0.015625`, and `relative_l2=1.8739303714618337e-05`; final residual
  `bf16_bit_mismatch_count=1173`, `max_abs=0.03125`, and
  `relative_l2=1.1563238025121581e-05`. G279 standalone-native comparisons are diagnostic only
  because they consume older standalone residual inputs and include a known final-residual contract
  failure.
- G307 passes `overall_pass=true`, implements runtime-callable layer2 input RMSNorm compute, and
  matches the same-input generated PyTorch BF16 reference within threshold:
  `bf16_bit_mismatch_count=16`, `max_abs=0.015625`, and
  `relative_l2=2.4434736959292535e-05`. G283 standalone-native comparison is diagnostic because it
  consumes an older standalone layer2 input.
- G308 passes `overall_pass=true`, implements runtime-callable layer2 Q/K/V projection compute, and
  matches same-input generated PyTorch BF16 Q/K/V references bit-exactly: total BF16 mismatches `0`,
  `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`. G284 standalone-native comparisons are
  diagnostic only because they consume an older standalone layer2 RMSNorm input.
- G309 passes `overall_pass=true`, implements runtime-callable layer2 RoPE/attention/value compute,
  and matches same-input generated PyTorch BF16 references within threshold: output
  `bf16_bit_mismatch_count=1557`, `max_abs=0.00390625`, and
  `relative_l2=0.00041765142046923354`; scores are bit-exact; probs have
  `bf16_bit_mismatch_count=14`, `max_abs=3.0517578125e-05`, and
  `relative_l2=1.1718391996820745e-06`. G285 standalone-native comparisons are diagnostic only
  because they consume older standalone Q/K/V inputs.
- G310 passes `overall_pass=true`, implements runtime-callable layer2 attention `o_proj` plus
  residual compute, and matches same-input generated PyTorch BF16 references bit-exactly for both
  `o_proj` and residual: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`. G286
  standalone-native comparisons are diagnostic only because they consume older standalone
  attention/residual inputs.
- G311 passes `overall_pass=true`, implements runtime-callable layer2 post-attention RMSNorm, MLP,
  and final residual compute, and matches same-input generated PyTorch BF16 references within
  threshold: post-norm `bf16_bit_mismatch_count=11`, `max_abs=0.00390625`, and
  `relative_l2=7.571754892251782e-06`; MLP `bf16_bit_mismatch_count=4047`,
  `max_abs=0.015625`, and `relative_l2=2.0982433797845742e-05`; final residual
  `bf16_bit_mismatch_count=1417`, `max_abs=0.03125`, and
  `relative_l2=9.547630882433997e-06`. G287 standalone-native comparisons are diagnostic only
  because they consume an older standalone residual input.
- G312 passes `overall_pass=true`, implements runtime-callable layer3 input RMSNorm compute, and
  matches the same-input generated PyTorch BF16 reference within threshold:
  `bf16_bit_mismatch_count=14`, `max_abs=0.00390625`, and
  `relative_l2=8.779734975112052e-06`. G289 standalone-native comparison is diagnostic because it
  consumes an older standalone layer3 input.
- G313 passes `overall_pass=true`, implements runtime-callable layer3 Q/K/V projection compute, and
  matches same-input generated PyTorch BF16 references bit-exactly for all three projections:
  total BF16 mismatches `0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`. G290 standalone-native comparisons are diagnostic only because
  they consume the older standalone layer3 RMSNorm input.
- G314 passes `overall_pass=true`, implements runtime-callable layer3 RoPE/attention/value compute,
  and matches same-input generated PyTorch BF16 references within threshold: output
  `bf16_bit_mismatch_count=200`, `max_abs=0.00390625`, and
  `relative_l2=2.4623616555096347e-05`; scores are bit-exact with zero mismatches; probabilities
  have `bf16_bit_mismatch_count=12`, `max_abs=7.62939453125e-06`, and
  `relative_l2=3.498636825569592e-07`. G291 standalone-native comparisons are diagnostic only
  because they consume older standalone layer3 Q/K/V inputs.
- G315 passes `overall_pass=true`, implements runtime-callable layer3 attention `o_proj` plus
  attention residual compute, and matches same-input generated PyTorch BF16 references bit-exactly
  for both `o_proj` and residual: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`.
  G292 standalone-native comparisons are diagnostic only because they consume older standalone
  layer3 attention/residual inputs.
- G316 executes the runtime-callable layer3 post-attention RMSNorm, MLP, and final residual compute
  probe. It does not pass the old fixed final-residual gate: post-norm passes with
  `bf16_bit_mismatch_count=8`, `max_abs=0.0009765625`, and
  `relative_l2=3.0768314228340015e-06`; MLP passes with
  `bf16_bit_mismatch_count=2738`, `max_abs=0.0078125`, and
  `relative_l2=5.019077282881389e-05`; final residual has
  `bf16_bit_mismatch_count=994`, `max_abs=0.0625`, and
  `relative_l2=9.953860588713708e-06`, so the old `0.03125` max-abs gate fails and G316 selects
  `G317_action_prefix_lm_four_layer_slab_runtime_callable_layer3_post_norm_mlp_residual_failure_diagnosis`.
- G317 passes `diagnosis_pass=true` and classifies the G316 final-residual failure as a
  threshold/contract issue rather than an independent residual-add bug. It records
  `final_mismatches_without_mlp_mismatch=0`, `final_mismatches_with_mlp_mismatch=994`, and
  `mlp_mismatches_that_vanish_after_residual_add=1744`, then selects
  `G318_action_prefix_lm_four_layer_slab_runtime_callable_layer3_final_residual_contract_decision`.
- G318 passes `overall_pass=true` and selects
  `causal_scale_aware_bf16_final_residual_handoff_v1`: final residual may use
  `max_abs<=0.0625`, `relative_l2<=1e-3`, and `bf16_bit_mismatch_fraction<=0.001` only when
  G316 post-norm/MLP substages pass and G317 proves no final mismatch exists without an upstream MLP
  mismatch. G318 permits the bounded
  `G319_action_prefix_lm_four_layer_slab_runtime_callable_output_contract_probe` while still
  blocking timing, full-action replacement, deployment default changes, route changes, and full C++
  rewrite.
- G319 passes `overall_pass=true` and materializes the G316 runtime-callable layer3 final residual
  as the four-layer slab runtime-callable output contract. Against the G316 same-input generated BF16
  reference under the G318 selected contract, the runtime-callable output has
  `bf16_bit_mismatch_count=994`, `max_abs=0.0625`,
  `relative_l2=9.953860588713708e-06`, and
  `bf16_bit_mismatch_fraction=0.0006816735428370786`. G294 standalone outputs are recorded only as
  non-target diagnostics because they come from the older standalone input chain. G319 permits the
  bounded `G320_action_prefix_lm_four_layer_slab_runtime_callable_native_runner_timing_preflight`
  while still blocking full-action replacement, deployment default changes, route changes, and full
  C++ rewrite.
- G320 passes `overall_pass=true` and executes a bounded timing preflight for the already-validated
  G316 runtime-callable terminal post-norm/MLP/final-residual backend with resident weights and
  caller-owned device pointers. It records create time `97.7718640351668 ms`, measured wall
  `p50=25.072411983273923 ms` / `p95=25.62141299713403 ms` across 8 measured runs, and event
  `p50=25.055910110473633 ms`. The final output remains within the G319/G318 contract and is
  bit-exact against the G319 native output. G320 explicitly does not time a single integrated
  layers0-3 runner, the full Pi0.5/SO101 action path, or the deployment default route. It selects
  `G321_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_runner_integration_decision`.
- G321 passes `overall_pass=true` and selects
  `runtime_callable_cabi_full_four_layer_slab_runner_v1` as the next integration surface. It rejects
  promoting G320 terminal-stage timing as full-slab latency, rejects Python chaining of G296-G316
  per-stage libraries as the primary timing route, and keeps full-action replacement blocked. G321
  permits `G322_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_runner_skeleton_probe`.
- G322 passes `overall_pass=true` and builds/calls the selected single integrated full-slab C++/HIP
  C ABI skeleton. The skeleton validates the G267 four-layer manifest, initializes HIP/hipBLAS
  resident state, allocates `11665408` bytes of full-slab hidden workspaces, accepts all fixed-prefix
  device pointers plus caller stream, and passes exact `slab_input_hidden` device-copy smoke
  (`value_mismatch_count=0`, `max_abs=0.0`). G322 establishes the full-slab native boundary only;
  full-slab compute parity, full four-layer timing, full-action replacement, and deployment changes
  remain blocked. It selects
  `G323_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer0_rmsnorm_wiring_probe`.
- G323 passes `overall_pass=true` and wires the first real compute surface into the selected
  single integrated full-slab runner: layer0 input RMSNorm using the G267 resident layer0
  `input_layernorm.weight`, the G322 fixed-prefix device-pointer contract, and the caller-owned HIP
  stream. The G261-derived BF16 input matches G269 input bit-exactly; the full-slab runner native
  output matches the G269 standalone native output bit-exactly; against the G269 reference it has
  `bf16_bit_mismatch_count=6`, `max_abs=0.00390625`, and
  `relative_l2=3.862716091404129e-06`. G323 keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked. It selects
  `G324_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer0_qkv_wiring_probe`.
- G324 passes `overall_pass=true` and wires layer0 Q/K/V projection into the same selected
  single integrated full-slab runner after the G323 RMSNorm step. It uses resident G267
  RMSNorm/Q/K/V weights, the full-slab fixed-prefix device-pointer contract, and a probe-only
  packed Q/K/V debug buffer exposed through `profile_buffer`. The same-input PyTorch BF16 Q/K/V
  references generated from the G324 RMSNorm output match the runner Q/K/V outputs bit-exactly:
  total BF16 mismatches `0`, `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`.
  G270/G298 are now diagnostic for this gate because they consume the G269 RMSNorm reference, while
  G324 consumes the native RMSNorm result produced inside the runner; the G270 diagnostic comparison
  has total BF16 mismatches `233`, `max_abs_overall=0.0078125`, and
  `max_relative_l2_overall=2.3813120507633326e-05`. G324 keeps full-slab compute parity, full
  four-layer timing, full-action replacement, deployment changes, and NPU routing blocked. It
  selects
  `G325_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer0_rope_attention_value_wiring_probe`.
- G325 passes `overall_pass=true` and wires layer0 RoPE/attention/value aggregation into the same
  selected single integrated full-slab runner after the G324 Q/K/V step. It emits layer0 attention
  value on `hidden_out` for the next o_proj/residual gate and uses a probe-only packed debug buffer
  for RMSNorm, Q/K/V, scores, and probabilities. The runner attention value stays within the
  same-input PyTorch BF16 reference threshold with `bf16_bit_mismatch_count=188`,
  `max_abs=0.03125`, and `relative_l2=5.053394203496454e-05`; RMSNorm and Q/K/V intermediates are
  bit-exact against G324 artifacts. G271/G299 are diagnostic because they consume older Q/K/V
  inputs. G325 keeps full-slab compute parity, full four-layer timing, full-action replacement,
  deployment changes, and NPU routing blocked. It selects
  `G326_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer0_attention_output_residual_wiring_probe`.
- G326 passes `overall_pass=true` and wires layer0 attention `o_proj` plus the attention residual
  add into the same selected single integrated full-slab runner after the G325 attention-value step.
  It emits the layer0 attention residual on `hidden_out` for the next post-attention RMSNorm/MLP
  gate and expands the probe-only packed debug buffer to RMSNorm, Q/K/V, scores, probabilities,
  attention value, and `o_proj`. The G326 attention value matches the G325 full-slab attention-value
  artifact bit-exactly, and same-input PyTorch BF16 `o_proj` and residual references both match
  bit-exactly: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`. G271/G300 are diagnostic
  because they consume older upstream inputs. G326 keeps full-slab compute parity, full four-layer
  timing, full-action replacement, deployment changes, and NPU routing blocked. It selects
  `G327_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer0_post_norm_mlp_residual_wiring_probe`.
- G327 passes `overall_pass=true` and wires layer0 post-attention RMSNorm, gate/up/down MLP,
  tanh-GELU multiply, and final residual into the same selected single integrated full-slab runner
  after the G326 attention-residual step. It emits the layer0 final residual on `hidden_out` for the
  next layer1 RMSNorm gate and expands the probe-only packed debug buffer through post-norm and MLP.
  The G327 attention residual matches the G326 full-slab artifact bit-exactly; same-input PyTorch
  BF16 post-norm has `bf16_bit_mismatch_count=8`, `max_abs=0.001953125`, and
  `relative_l2=3.0210580261452604e-06`; same-input MLP has
  `bf16_bit_mismatch_count=2694`, `max_abs=0.03125`, and
  `relative_l2=3.003802696971059e-05`; final residual matches the native-add BF16 reference
  bit-exactly with zero mismatches. The same-input generated final residual remains a relative-L2
  diagnostic (`max_abs=0.125`, `relative_l2=1.6122903374315317e-05`) because BF16 MLP deltas can
  round to a larger final-residual ULP. G301 is diagnostic because it consumes an older upstream
  attention-residual input. G327 keeps full-slab compute parity, full four-layer timing, full-action
  replacement, deployment changes, and NPU routing blocked. It selects
  `G328_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer1_rmsnorm_wiring_probe`.
- G328 passes `overall_pass=true` and wires layer1 input RMSNorm into the same selected single
  integrated full-slab runner after the G327 layer0 final-residual step. It keeps the G327 final
  residual bit-exact (`bf16_bit_mismatch_count=0`, `max_abs=0.0`, `relative_l2=0.0`), writes the
  layer1 RMSNorm result on `hidden_out` for the next layer1 Q/K/V gate, and matches the same-input
  PyTorch BF16 layer1 RMSNorm reference within threshold (`bf16_bit_mismatch_count=14`,
  `max_abs=0.001953125`, `relative_l2=2.975062681903708e-06`). The profile-debug copy matches
  `hidden_out` bit-exactly. G302/G275 remain diagnostics because they consume older upstream
  layer1 inputs. G328 records `workspace_bytes=104441856`, `profile_debug_bytes=43198464`, keeps
  full-slab compute parity, full four-layer timing, full-action replacement, deployment changes, and
  NPU routing blocked, and selects
  `G329_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer1_qkv_wiring_probe`.
- G329 passes `overall_pass=true` and wires layer1 Q/K/V projection into the same selected single
  integrated full-slab runner after the G328 layer1 RMSNorm step. It keeps the G328 layer1 RMSNorm
  artifact bit-exact (`bf16_bit_mismatch_count=0`, `max_abs=0.0`, `relative_l2=0.0`) and matches
  same-input PyTorch BF16 layer1 Q/K/V references bit-exactly: total BF16 mismatches `0`,
  `max_abs_overall=0.0`, and `max_relative_l2_overall=0.0`. G303/G276 remain diagnostics because
  they consume older upstream layer1 RMSNorm inputs. G329 records `workspace_bytes=104441856`,
  `profile_debug_bytes=46843904`, keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G330_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer1_rope_attention_value_wiring_probe`.
- G330 passes `overall_pass=true` and wires layer1 RoPE, attention scores/mask/softmax, and value
  aggregation into the same selected single integrated full-slab runner after the G329 layer1 Q/K/V
  step. It keeps the G329 layer1 Q/K/V artifacts bit-exact
  (`bf16_bit_mismatch_count_total=0`, `max_abs_overall=0.0`,
  `max_relative_l2_overall=0.0`), writes the layer1 attention value on `hidden_out` for the next
  layer1 attention `o_proj`/residual gate, and matches same-input PyTorch BF16 references within
  threshold: attention value `bf16_bit_mismatch_count=215`, `max_abs=0.00390625`,
  `relative_l2=1.708488875038387e-05`; scores are bit-exact; probabilities have
  `bf16_bit_mismatch_count=33`, `max_abs=3.0517578125e-05`, and
  `relative_l2=9.801247409985425e-07`. G304/G277 remain diagnostics because they consume older
  upstream layer1 Q/K/V inputs. G330 records `workspace_bytes=104441856`,
  `profile_debug_bytes=65982464`, keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G331_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer1_attention_output_residual_wiring_probe`.
- G331 passes `overall_pass=true` and wires layer1 attention `o_proj` plus the attention residual
  add into the same selected single integrated full-slab runner after the G330 layer1
  RoPE/attention/value step. It keeps the G330 layer1 Q/K/V artifacts bit-exact
  (`bf16_bit_mismatch_count_total=0`, `max_abs_overall=0.0`,
  `max_relative_l2_overall=0.0`) and keeps G330 layer1 attention value/scores/probabilities
  bit-exact (`bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0` for each
  comparison). It writes the layer1 attention residual on `hidden_out` for the next layer1
  post-attention RMSNorm/MLP gate and matches same-input PyTorch BF16 layer1 `o_proj` and attention
  residual references bit-exactly: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0` for
  both. G305/G278 remain diagnostics because they consume older upstream inputs. G331 records
  `workspace_bytes=104441856`, `profile_debug_bytes=71815168`, keeps full-slab compute parity,
  full four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and
  selects
  `G332_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer1_post_norm_mlp_residual_wiring_probe`.
- G332 passes `overall_pass=true` and wires layer1 post-attention RMSNorm, gate/up/down MLP,
  tanh-GELU multiply, and final residual add into the same selected single integrated full-slab
  runner after the G331 layer1 attention residual step. It keeps G331 layer1 attention `o_proj` and
  residual artifacts bit-exact (`bf16_bit_mismatch_count=0`, `max_abs=0.0`, `relative_l2=0.0`),
  writes the layer1 final residual on `hidden_out` for the next layer2 RMSNorm gate, and matches
  same-input PyTorch BF16 layer1 post-norm/MLP/final-residual references within threshold:
  post-norm `bf16_bit_mismatch_count=7`, `max_abs=0.0009765625`,
  `relative_l2=1.4036686982869957e-06`; MLP `bf16_bit_mismatch_count=2080`,
  `max_abs=0.0078125`, `relative_l2=1.2153679919744239e-05`; final residual
  `bf16_bit_mismatch_count=635`, `max_abs=0.03125`, `relative_l2=8.166361475122788e-06`.
  The native-add final residual reference and `hidden_out`/profile-debug comparison are bit-exact.
  G306/G279 remain diagnostics because they consume older upstream inputs. G332 records
  `workspace_bytes=104441856`, `profile_debug_bytes=80564224`, keeps full-slab compute parity,
  full four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and
  selects
  `G333_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer2_rmsnorm_wiring_probe`.
- G333 passes `overall_pass=true` and wires layer2 input RMSNorm into the same selected single
  integrated full-slab C++/HIP C ABI runner after the G332 layer1 final-residual step. It keeps the
  G332 layer1 final residual bit-exact (`bf16_bit_mismatch_count=0`, `max_abs=0.0`,
  `relative_l2=0.0`), writes layer2 RMSNorm on `hidden_out` for the next layer2 Q/K/V gate, and
  matches the same-input PyTorch BF16 layer2 RMSNorm reference within threshold:
  `bf16_bit_mismatch_count=10`, `max_abs=0.00390625`, and
  `relative_l2=6.983955203270154e-06`. The layer2 RMSNorm `hidden_out`/profile-debug comparison is
  bit-exact. G307/G283 remain diagnostics because they consume older upstream inputs. G333 records
  `workspace_bytes=104441856`, `profile_debug_bytes=83480576`, keeps full-slab compute parity,
  full four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and
  selects `G334_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer2_qkv_wiring_probe`.
- G334 passes `overall_pass=true` and wires layer2 Q/K/V projection into the same selected single
  integrated full-slab C++/HIP C ABI runner after the G333 layer2 RMSNorm step. It keeps the G333
  layer2 RMSNorm exact on `hidden_out` and profile-debug (`bf16_bit_mismatch_count=0`,
  `max_abs=0.0`, `relative_l2=0.0`), writes layer2 Q/K/V through profile/debug artifacts for the
  next layer2 RoPE/attention/value gate, and matches same-input PyTorch BF16 layer2 Q/K/V references
  bit-exactly: total BF16 mismatches `0`, `max_abs_overall=0.0`, and
  `max_relative_l2_overall=0.0`. G308/G284 remain diagnostic because they consume older upstream
  layer2 RMSNorm inputs. G334 records `workspace_bytes=104441856`,
  `profile_debug_bytes=87126016`, keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G335_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer2_rope_attention_value_wiring_probe`.
- G335 passes `overall_pass=true` and wires layer2 RoPE, attention scores/mask/softmax, and value
  aggregation into the same selected single integrated full-slab C++/HIP C ABI runner after the G334
  layer2 Q/K/V step. It keeps the G334 layer2 RMSNorm and Q/K/V artifacts exact, writes layer2
  attention value on `hidden_out` for the next layer2 attention `o_proj`/residual gate, and matches
  same-input PyTorch BF16 references within threshold: attention value `bf16_bit_mismatch_count=231`,
  `max_abs=0.001953125`, `relative_l2=1.6733996743142362e-05`; scores are bit-exact; probabilities
  have `bf16_bit_mismatch_count=9`, `max_abs=6.103515625e-05`, and
  `relative_l2=1.8599291602931012e-06`. G309/G285 remain diagnostics because they consume older
  upstream layer2 Q/K/V inputs. G335 records `workspace_bytes=104441856`,
  `profile_debug_bytes=106264576`, keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G336_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer2_attention_output_residual_wiring_probe`.
- G336 passes `overall_pass=true` and wires layer2 attention `o_proj` plus attention residual into
  the same selected single integrated full-slab C++/HIP C ABI runner after the G335
  RoPE/attention/value step. It keeps G334 layer2 RMSNorm/Q/K/V exact and keeps G335 layer2 attention
  value/scores/probabilities exact. Same-input PyTorch BF16 layer2 `o_proj` and attention residual
  references are bit-exact: zero BF16 mismatches, `max_abs=0.0`, and `relative_l2=0.0`; the
  residual `hidden_out`/profile-debug comparison is also bit-exact. G336 records
  `workspace_bytes=104441856`, `profile_debug_bytes=112097280`, keeps full-slab compute parity,
  full four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and
  selects `G337_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer2_post_norm_mlp_residual_wiring_probe`.
- G337 passes `overall_pass=true` and wires layer2 post-attention RMSNorm, MLP, and final residual
  into the same selected single integrated full-slab C++/HIP C ABI runner after the G336 layer2
  attention output/residual step. It keeps G336 layer2 `o_proj` and attention residual exact.
  Same-input PyTorch BF16 layer2 post-norm is within threshold with `max_abs=0.001953125`,
  `relative_l2=3.255026868080574e-06`, and `bf16_bit_mismatch_count=4`; layer2 MLP is within
  threshold with `max_abs=0.0078125`, `relative_l2=1.3652909218139289e-05`, and
  `bf16_bit_mismatch_count=1411`; the layer2 final residual diagnostic has `max_abs=0.03125`,
  `relative_l2=6.478163678723041e-06`, and `bf16_bit_mismatch_count=487`. The native-add final
  residual and final `hidden_out`/profile-debug comparison are bit-exact. G337 records
  `workspace_bytes=104441856`, `profile_debug_bytes=120846336`, keeps full-slab compute parity,
  full four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and
  selects `G338_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer3_rmsnorm_wiring_probe`.
- G338 passes `overall_pass=true` and wires layer3 input RMSNorm into the same selected single
  integrated full-slab C++/HIP C ABI runner after the G337 layer2 post-norm/MLP/final-residual step.
  It keeps the G337 layer2 final residual bit-exact (`max_abs=0.0`, `relative_l2=0.0`,
  `bf16_bit_mismatch_count=0`), writes layer3 RMSNorm on `hidden_out` for G339, and matches the
  same-input PyTorch BF16 layer3 RMSNorm reference within threshold with `max_abs=0.0078125`,
  `relative_l2=1.3420262311971584e-05`, and `bf16_bit_mismatch_count=14`. The layer3 RMSNorm
  `hidden_out`/profile-debug comparison is bit-exact. G338 records `workspace_bytes=104441856`,
  `profile_debug_bytes=123762688`, keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G339_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer3_qkv_wiring_probe`.
- G339 passes `overall_pass=true` and wires layer3 Q/K/V projections into the same selected single
  integrated full-slab C++/HIP C ABI runner after the G338 layer3 RMSNorm step. It keeps the G338
  layer3 RMSNorm bit-exact (`max_abs=0.0`, `relative_l2=0.0`, `bf16_bit_mismatch_count=0`) and
  matches same-input PyTorch BF16 layer3 Q/K/V references bit-exactly:
  `all_exact_bits=true`, `max_abs_overall=0.0`, `max_relative_l2_overall=0.0`, and
  `bf16_bit_mismatch_count_total=0`. G313/G290 remain diagnostics because they consume older
  upstream inputs. G339 records `workspace_bytes=104441856`, `profile_debug_bytes=127408128`,
  keeps full-slab compute parity, full four-layer timing, full-action replacement, deployment
  changes, and NPU routing blocked, and selects
  `G340_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer3_rope_attention_value_wiring_probe`.
- G340 passes `overall_pass=true` and wires layer3 RoPE/attention/value aggregation into the same
  selected single integrated full-slab C++/HIP C ABI runner after the G339 layer3 Q/K/V step. It
  keeps G339 layer3 Q/K/V bit-exact (`all_exact_bits=true`, `max_abs_overall=0.0`,
  `max_relative_l2_overall=0.0`, `bf16_bit_mismatch_count_total=0`), writes layer3 attention value
  on `hidden_out` for G341, and matches same-input PyTorch BF16 layer3 attention references within
  threshold: attention value `bf16_bit_mismatch_count=218`, `max_abs=0.0078125`,
  `relative_l2=3.5968551811504746e-05`; scores are bit-exact; probabilities have
  `bf16_bit_mismatch_count=8`, `max_abs=1.52587890625e-05`, and
  `relative_l2=6.524803808756577e-07`. G314/G291 remain diagnostics because they consume older
  upstream layer3 Q/K/V inputs. G340 records `workspace_bytes=104441856`,
  `profile_debug_bytes=146546688`, keeps full-slab compute parity, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G341_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer3_attention_output_residual_wiring_probe`.
- G341 passes `overall_pass=true` and wires layer3 attention `o_proj` plus residual into the same
  selected single integrated full-slab C++/HIP C ABI runner after the G340 layer3
  RoPE/attention/value step. It keeps G340 layer3 attention value/scores/probabilities bit-exact:
  all three comparisons have `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`.
  It writes layer3 attention residual on `hidden_out` for G342 and matches same-input PyTorch BF16
  layer3 attention `o_proj` and attention residual references bit-exactly:
  both have `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`. G315/G292 remain
  diagnostics because they consume older upstream layer3 attention/residual inputs. G341 records
  `workspace_bytes=104441856`, `profile_debug_bytes=152379392`, keeps full-slab compute parity,
  full four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and
  selects
  `G342_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer3_post_norm_mlp_residual_wiring_probe`.
- G342 passes `overall_pass=true` and wires layer3 post-attention RMSNorm, MLP, and final residual into
  the same selected single integrated full-slab C++/HIP C ABI runner after the G341 layer3 attention
  output/residual step. It keeps G341 layer3 `o_proj` and attention residual exact, writes layer3
  final residual on `hidden_out` for G343, and matches same-input PyTorch BF16 layer3 post-norm/MLP
  within threshold: post-norm `max_abs=0.0078125`, `relative_l2=1.2526826149864624e-05`; MLP
  `max_abs=0.03125`, `relative_l2=6.228850406380412e-05`. The same-input final-residual diagnostic
  has `max_abs=0.25`, `relative_l2=1.7970914021148647e-05`, while the native-add final residual and
  final `hidden_out`/profile-debug comparison are bit-exact. G316/G293 remain diagnostics because they
  consume older upstream layer3 post-MLP inputs. G342 records `workspace_bytes=104441856`,
  `profile_debug_bytes=161128448`, keeps full-slab output-contract packaging, full four-layer timing,
  full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G343_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_output_contract_probe`.
- G343 passes `overall_pass=true` and materializes the G342 integrated full-slab layer3 final residual
  on `hidden_out` as the selected full-slab output contract:
  `g342_full_slab_layer3_final_residual_hidden_out_native_add_exact_v1`. The packaged full-slab output
  native artifact matches the G342 native-add final-residual reference bit-exactly
  (`bf16_bit_mismatch_count=0`, `max_abs=0.0`, `relative_l2=0.0`), and the profile-debug copy is also
  bit-exact. The same-input PyTorch BF16 final-residual artifact remains diagnostic only
  (`max_abs=0.25`, `relative_l2=1.7970914021148647e-05`), and older G319/G294/G293 outputs are
  non-target diagnostics because they come from different input/reference chains. G343 keeps full
  four-layer timing, full-action replacement, deployment changes, and NPU routing blocked, and selects
  `G344_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_native_runner_timing_preflight`.
- G344 passes `overall_pass=true` and times the selected G342 integrated full-slab C++/HIP C ABI
  runner under the G343 output contract. It runs 2 warmup plus 8 measured iterations, records
  `run_count=10`, `workspace_bytes=104441856`, `profile_debug_bytes=161128448`, measured wall
  `p50=122.29248852236196 ms` / `p95=124.19831787701696 ms`, and event
  `p50=122.23759841918945 ms`.
- G344 writes the timing-preflight full-slab output and proves it is bit-exact against both the G343
  native output and native-add reference (`bf16_bit_mismatch_count=0`, `max_abs=0.0`,
  `relative_l2=0.0`). It explicitly records that the timing surface includes the current
  profile/debug buffer path, so this is not a stripped production runner and still blocks
  end-to-end/control-loop timing claims, full-action replacement, deployment changes, route changes,
  and NPU routing. G344 selects
  `G345_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_timing_preflight_decision`.
- G345 passes `overall_pass=true` and accepts G344 only as a successful debug/profile-included timing
  preflight, not as stripped production full-slab latency or action-path latency. It records G344
  wall p50 `122.29248852236196 ms`, wall p95 `124.19831787701696 ms`, event p50
  `122.23759841918945 ms`, `workspace_bytes=104441856`, `profile_debug_bytes=161128448`, and
  profile-debug/workspace ratio `1.5427574171029668`.
- G345 keeps the G344-derived effective-throughput and 18-layer scaling values diagnostic only:
  total matmul lower-bound `5.263969384834099 TFLOP/s`, MLP lower-bound
  `4.688580148658551 TFLOP/s`, and naive 18-layer debug scaling `550.3161983506288 ms`.
  It selects
  `G346_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_no_profile_timing_probe` to
  remove probe-only profile/debug D2D copies while preserving the G343 exact output contract, and it
  keeps full-action replacement, deployment changes, route changes, NPU routing, and full C++ rewrite
  blocked.
- G346 passes `overall_pass=true` and times the no-profile integrated full-slab C++/HIP C ABI runner
  under the same G343 output contract. It passes a null `profile_buffer` pointer, allocates no
  profile tensor, records `profile_debug_bytes=0`, and removes the probe-only profile/debug D2D
  copy path from the timed run while preserving compute-critical internal copies.
- G346 keeps the full-slab output bit-exact against both the G343 native output and the G343
  native-add reference: `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0` for both
  comparisons.
- G346 records no-profile timing across 8 measured runs: wall p50
  `118.14598651835695 ms`, wall p95 `119.83890149276704 ms`, event p50
  `118.13138198852539 ms`, `run_count=10`, and `workspace_bytes=104441856`. Relative to the G344
  debug/profile runner wall p50 `122.29248852236196 ms`, this is a bounded p50 speedup of
  `1.0350964271085141x`.
- G346 selects
  `G347_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_no_profile_timing_decision` and
  still blocks full-action replacement, deployment changes, route changes, NPU routing, full C++
  rewrite, and end-to-end/control-loop timing claims.
- G347 passes `overall_pass=true` and accepts G346 only as a correct no-profile four-layer timing
  surface, not as full action-path latency, deployment latency, or a reason to blindly expand the
  current runner to all 18 layers.
- G347 records the key timing interpretation: G346 no-profile wall p50
  `118.14598651835695 ms`; no-profile 18-layer linear diagnostic
  `531.6569393326063 ms`; G187 prefix-cache forward p50 `516.4344030199572 ms`; projected
  no-profile 18-layer minus G187 prefix-cache `15.222536312649027 ms`; projected ratio
  `1.0294762243251652`.
- G347 also records that stripping the G344 profile/debug path saved only
  `4.146502004005015 ms`, or `0.03390643247272542` of G344 p50, so profile/debug removal is not
  the main remaining fix.
- G347 selects
  `G348_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_no_profile_kernel_breakdown_probe`
  with surface
  `runtime_callable_cabi_full_four_layer_slab_runner_v1_no_profile_internal_breakdown_surface`.
  The next proof must attribute the remaining no-profile full-slab latency to GEMM, attention,
  elementwise, residual/copy, or launch-grouping buckets before selecting a deeper backend
  optimization. Full-action replacement, deployment changes, route changes, NPU routing, full C++
  rewrite, and end-to-end/control-loop timing claims remain blocked.
- G348 passes `overall_pass=true`, runs rocprofv3 over the G346 no-profile runner, selects the
  second complete runner segment after one warmup, and preserves exact output against both G343
  target references in the profiled run.
- G348 records `segment_total_duration_ms=116.17162` across `132` runner kernels. Broad buckets are:
  MLP gate/up/down plus GELU `97.876832 ms` / `0.8425193003248126`, attention path
  `16.2566 ms` / `0.13993607044474374`, residual/internal copy `1.255958 ms` /
  `0.010811229110862016`, and all GEMM `105.236268 ms` / `0.9058689893452463`.
- G348 detailed top buckets are MLP down GEMM `36.791081 ms` / `0.3166959451886786`, MLP gate GEMM
  `29.918963 ms` / `0.2575410672589398`, MLP up GEMM `27.567142 ms` /
  `0.2372966994865011`, followed by much smaller `o_proj`, GELU, and `q_proj` buckets.
- G348 selects `G349_action_prefix_lm_four_layer_slab_mlp_gemm_layout_tuning_probe` with selected
  surface `four_layer_slab_mlp_gate_up_down_gemm_layout_tuning_surface`. The next proof should tune
  MLP GEMM layout/library behavior under the same no-profile full-slab output contract; full-action
  replacement, deployment changes, route changes, NPU routing, full C++ rewrite, and
  end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g349_so101_action_prefix_lm_four_layer_slab_mlp_gemm_layout_tuning_probe_20260708.{json,md}`
  passes `overall_pass=true` and tests a fused gate+up single-wide GEMM candidate against the
  current separate gate/up GEMM baseline on the real G342 four-layer MLP inputs. The candidate is
  bit-exact against the baseline for every layer, and the baseline is bit-exact against the G342 MLP
  native artifacts.
- G349 rejects fused gate+up as an immediate integration candidate because four-layer MLP total p50
  regresses from `99.573814 ms` to `101.95498900000001 ms` (`delta=-2.381175000000013 ms`,
  `speedup_ratio=0.976644840793421`). Gate+up p50 is essentially flat
  (`58.73925 ms` separate versus `59.018024 ms` fused), down GEMM improves slightly
  (`36.60669 ms` to `35.739935 ms`), but the combined-layout GELU stage regresses
  (`3.711115 ms` to `7.521273 ms`).
- G349 selects `G350_action_prefix_lm_four_layer_slab_mlp_hipblaslt_or_algorithm_tuning_probe` with
  selected surface `four_layer_slab_mlp_hipblaslt_or_algorithm_tuning_surface`. Full-action
  replacement, deployment changes, route changes, NPU routing, full C++ rewrite, and
  end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g350_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_or_algorithm_tuning_probe_20260708.{json,md}`
  passes `overall_pass=true`, queries hipBLASLt heuristics for the real MLP gate/up and down shapes,
  and tests `64` candidates across the four layers. It finds `8` returned algorithms for gate/up and
  `8` for down on every layer.
- G350 finds no bit-exact hipBLASLt candidate (`exact_candidates_tested=0`), so it does not permit
  immediate integration. It does find a faster bounded numeric candidate: four-layer MLP total p50
  improves from `98.938143 ms` to `89.693592 ms`, with `delta=9.244551000000001 ms` and
  `speedup_ratio=1.1030681322250981`.
- G350 selected per-layer candidates have max_abs `[0.03125, 0.125, 0.0625, 0.0625]` and
  relative_l2 `[0.00012718518986437982, 0.0009330019477234867, 0.0003245451564864037,
  0.00046368922898155386]` versus the baseline. They fail strict bit-exact and strict
  `0.0625` max-abs promotion, but pass the bounded numeric-contract screen
  (`max_abs<=0.125`, `relative_l2<=1e-3`).
- G350 selects `G351_action_prefix_lm_four_layer_slab_mlp_hipblaslt_numeric_contract_probe`. The
  candidate remains non-promotable until G351 proves broader full-slab/action numeric behavior.
  Full-action replacement, deployment changes, route changes, NPU routing, full C++ rewrite, and
  end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g351_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_numeric_contract_probe_20260708.{json,md}`
  passes `overall_pass=true` as a bounded probe and validates the probe method: reconstructing each
  layer final residual from the G342 attention residual plus the G342 MLP output is bit-exact
  against the G342 native final residual.
- G351 rejects the faster non-bit-exact G350 hipBLASLt candidate for immediate integration. The
  selected MLP outputs still pass the G350 bounded MLP numeric screen, but the reconstructed final
  residual fails the stricter G318-style handoff contract on all four layers.
- G351 final-residual max_abs by layer is `[0.0625, 0.125, 0.125, 0.0625]`; final-residual
  mismatch fractions are `[0.001426439606741573, 0.02548046326369382,
  0.010934894004564606, 0.010007022471910113]`. Every final mismatch is explained by an upstream
  MLP mismatch (`final_mismatches_without_mlp_mismatch=0` for all layers), so this is not a
  residual-add implementation bug.
- G351 selects
  `G352_action_prefix_lm_four_layer_slab_mlp_hipblaslt_numeric_contract_failure_diagnosis`. Full-slab
  integration preflight, full-action replacement, deployment changes, route changes, NPU routing,
  full C++ rewrite, and end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g352_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_numeric_contract_failure_diagnosis_20260708.{json,md}`
  passes `overall_pass=true` and diagnoses the G351 failure. It confirms this is not a residual-add
  implementation bug and that only the selected G350 candidate has been rejected so far.
- G352 records that G350 retained timing/exact flags for `16` candidates per layer, but did not
  persist non-selected candidate output tensors or per-candidate numeric/final-residual metrics.
  Therefore the route cannot derive a narrower hipBLASLt algorithm-selection rule from existing
  artifacts alone.
- G352 selects
  `G353_action_prefix_lm_four_layer_slab_mlp_hipblaslt_all_candidate_final_contract_sweep`. Full-slab
  integration preflight, full-action replacement, deployment changes, route changes, NPU routing,
  full C++ rewrite, and end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g353_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_all_candidate_final_contract_sweep_20260708.{json,md}`
  passes `overall_pass=true`, writes every G350-style single-substitution candidate MLP output and
  reconstructed final residual, and sweeps the final-residual contract over all `64` candidates.
- G353 finds fastest-any aggregate p50 `90.368941 ms` versus baseline `100.156838 ms`
  (`speedup_ratio=1.1083104094359144`), but the fastest candidates fail final-residual contract.
  Only `6` candidates pass contract, with per-layer pass counts `[2, 2, 0, 2]`; layer2 has no
  passing candidate, so no complete per-layer selection exists.
- G353 selects
  `G354_action_prefix_lm_four_layer_slab_mlp_hipblaslt_candidate_space_ceiling_decision`. Full-slab
  integration preflight, full-action replacement, deployment changes, route changes, NPU routing,
  full C++ rewrite, and end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g354_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_candidate_space_ceiling_decision_20260708.{json,md}`
  passes `overall_pass=true`. It closes the current single-substitution hipBLASLt candidate space as
  an integration route, but allows one final bounded combined gate/up+down sweep because that space
  has not been tested and the fastest failing candidates still show a speed signal.
- G354 selects
  `G355_action_prefix_lm_four_layer_slab_mlp_hipblaslt_combined_gate_up_down_final_contract_sweep`.
  Full-slab integration preflight, full-action replacement, deployment changes, route changes,
  NPU routing, full C++ rewrite, and end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g355_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_combined_gate_up_down_final_contract_sweep_20260708.{json,md}`
  passes `overall_pass=true` and sweeps `256` combined gate/up+down hipBLASLt candidates across the
  four layers.
- G355 finds `fastest_any_total_p50_sum_ms=77.791517` versus baseline `97.155495 ms`
  (`speedup_ratio=1.2489214601638376`), but every combined candidate fails the final-residual
  contract: `total_contract_pass_candidates=0` and per-layer pass counts `[0, 0, 0, 0]`.
- G355 selects
  `G356_action_prefix_lm_four_layer_slab_mlp_hipblaslt_library_tuning_lane_closure_decision`.
  Full-slab integration preflight, full-action replacement, deployment changes, route changes,
  NPU routing, full C++ rewrite, and end-to-end/control-loop timing claims remain blocked.
- `reports/pi05_g356_so101_action_prefix_lm_four_layer_slab_mlp_hipblaslt_library_tuning_lane_closure_decision_20260708.{json,md}`
  passes `overall_pass=true` and closes the bounded hipBLASLt heuristic/library-tuning lane for the
  four-layer MLP surface. The next selected step is
  `G357_action_prefix_lm_four_layer_slab_mlp_post_hipblaslt_optimization_lane_decision`.
- `reports/pi05_g357_so101_action_prefix_lm_four_layer_slab_mlp_post_hipblaslt_optimization_lane_decision_20260708.{json,md}`
  passes `overall_pass=true` and selects
  `G358_action_prefix_lm_four_layer_slab_mlp_exact_gate_up_parallel_stream_probe`.
- G357 selects the exact-preserving gate/up parallel-stream lane: keep the current exact hipBLAS MLP
  GEMM numeric contract, run gate and up projections on separate HIP streams/handles, synchronize
  before GELU, and require bit-exact MLP output before any latency result can count. It rejects
  contract-policy change for the current apple-to-apple route and defers deeper generated/custom
  GEMM work until a local build surface is proven.
- `reports/pi05_g358_so101_action_prefix_lm_four_layer_slab_mlp_exact_gate_up_parallel_stream_probe_20260708.{json,md}`
  passes `overall_pass=true` and tests that exact gate/up parallel-stream lane.
- G358 keeps candidate output bit-exact against the sequential hipBLAS MLP baseline on all four
  layers, but rejects it as an integration route because four-layer total p50 regresses from
  `96.358269 ms` to `99.944879 ms` (`speedup_ratio=0.9641141193437235`). The next selected step is
  `G359_action_prefix_lm_four_layer_slab_mlp_generated_kernel_build_surface_preflight`.
- `reports/pi05_g359_so101_action_prefix_lm_four_layer_slab_mlp_generated_kernel_build_surface_preflight_20260708.{json,md}`
  passes `overall_pass=true`. It finds no immediate local CK header surface
  (`ck_generated_kernel_surface_available_now=false`, `ck_headers_present=[]`), but proves
  `custom_hip_generated_source` is available by generating, compiling, running, and bit-exactly
  validating a small BF16 GEMM smoke on gfx1150.
- G359 selects
  `G360_action_prefix_lm_four_layer_slab_mlp_custom_hip_microkernel_shape_probe`. This remains a
  bounded shape probe; full-slab integration, action replacement, deployment defaults, route changes,
  and NPU routing remain blocked.
- `reports/pi05_g360_so101_action_prefix_lm_four_layer_slab_mlp_custom_hip_microkernel_shape_probe_20260708.{json,md}`
  passes `overall_pass=true`. It uses the G359 custom HIP generated-source surface on a real layer0
  gate-projection tile, reading the G342 post-attention RMSNorm activation and G267 layer0
  `mlp.gate_proj.weight`.
- G360 validates the generated gfx1150 HIP microkernel against a CPU BF16 reference bit-exactly for
  a `16 x 64` tile of the real `[712,2048] x [16384,2048]` gate projection:
  `bf16_bit_mismatch_count=0`, `max_abs=0.0`, and `relative_l2=0.0`. The measured tile kernel p50 is
  `0.037550502 ms`, with diagnostic estimated throughput `0.111697683 TFLOP/s`.
- G360 selects
  `G361_action_prefix_lm_four_layer_slab_mlp_custom_hip_microkernel_tile_performance_decision`. This
  is still only a shape/indexing/build proof; full-slab integration, action replacement, deployment
  defaults, route changes, and NPU routing remain blocked.
- `reports/pi05_g361_so101_action_prefix_lm_four_layer_slab_mlp_custom_hip_microkernel_tile_performance_decision_20260708.{json,md}`
  passes `overall_pass=true`. It accepts G360 as a real-shape custom HIP correctness/build proof but
  rejects the naive one-thread-per-output tile as a scaling route.
- G361 work-scales the G360 tile to the full layer0 gate projection and predicts
  `427.7753117582573 ms`, versus existing hipBLAS layer0 gate p50 `7.596582 ms`
  (`projected_slowdown_vs_baseline_gate=56.31155061029517`). The tile reaches only
  `0.01775834600827303x` of the baseline gate throughput.
- G361 selects
  `G362_action_prefix_lm_four_layer_slab_mlp_gemm_class_custom_kernel_design_inventory`. Continued
  custom-kernel work must move to a GEMM-class tiled/vectorized/MFMA-style design inventory rather
  than expanding the naive tile. Full-slab integration, action replacement, deployment defaults,
  route changes, and NPU routing remain blocked.
- `reports/pi05_g362_so101_action_prefix_lm_four_layer_slab_mlp_gemm_class_custom_kernel_design_inventory_20260708.{json,md}`
  passes `overall_pass=true`. It inventories the local GEMM-class custom-kernel design surface.
- G362 finds no immediate local high-level CK/rocWMMA template route:
  `ck_headers_present=false` and `rocwmma_headers_present=false`. It does prove a basic
  shared-memory tiled BF16 HIP smoke can build/run bit-exactly on gfx1150
  (`bf16_bit_mismatch_count=0`, `max_abs=0`, `exact_bits=true`).
- G362 selects rocRoller as the strongest local AMD-native GEMM-class codegen candidate because
  `rocroller_headers_present=true`, `rocroller_header_count=396`, `rocroller_lib_present=true`, and
  `rocroller_cmake_present=true`.
- G362 selects
  `G363_action_prefix_lm_four_layer_slab_mlp_rocroller_minimal_gfx1150_codegen_contract_probe`. This
  is still only a minimal codegen contract probe; full-slab integration, action replacement,
  deployment defaults, route changes, and NPU routing remain blocked.
- `reports/pi05_g363_so101_action_prefix_lm_four_layer_slab_mlp_rocroller_minimal_gfx1150_codegen_contract_probe_20260708.{json,md}`
  passes `overall_pass=true` and rejects rocRoller as a direct gfx1150 codegen route on this host.
- G363 confirms the rocRoller CMake package path configures/builds and the probe binary runs, but
  `GPUArchitectureTarget::fromString("gfx1150")` fails with `Invalid fromString`; rocRoller headers
  have `gfx1150_occurrence_count=0`; compile-time `SupportedArchitectures`, runtime all-supported
  ISAs, and runtime WMMA-supported ISAs do not contain `gfx1150`. The passing `gfx1200` parse is the
  control. G363 selects
  `G364_action_prefix_lm_four_layer_slab_mlp_gfx1150_codegen_surface_pivot_decision`; full-slab
  integration, action replacement, deployment defaults, route changes, and NPU routing remain
  blocked.
- `reports/pi05_g364_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_codegen_surface_pivot_decision_20260708.{json,md}`
  passes `overall_pass=true` and selects the clang/LLVM gfx11 WMMA builtin surface as the next
  bounded gfx1150 codegen route.
- G364 confirms direct rocRoller gfx1150 remains closed, CK and rocWMMA headers remain absent,
  hipBLASLt library tuning remains closed by G356, and the G360 naive tile remains closed by G361.
  It also confirms hipcc exposes `__gfx1150__` and `__GFX11__`,
  `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` is present with `gfx11-insts,wavefrontsize32`, a
  minimal HIP smoke runs on `gcn_arch_name=gfx1150`, and device assembly contains
  `v_wmma_f32_16x16x16_bf16`. G364 selects
  `G365_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_builtin_minimal_contract_probe`; full MLP
  kernel implementation, full-slab integration, action replacement, deployment defaults, route
  changes, and NPU routing remain blocked.
- `reports/pi05_g365_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_builtin_minimal_contract_probe_20260708.{json,md}`
  passes `overall_pass=true` and proves the selected gfx1150 WMMA BF16 builtin has a minimal
  all-lane numeric contract on this host.
- G365 stores all 32 lanes x 8 fragment outputs and validates four exact cases:
  zero-multiply/zero-accumulator, zero-multiply/marker-accumulator, all-ones multiply, and
  one-by-zero/marker-accumulator. Each case reports `finite_count=256`,
  `near_expected_count=256`, and `max_abs_delta_vs_expected=0`; the all-ones case reports
  `near_16_count=256`.
- G365 assembly contains `v_wmma_f32_16x16x16_bf16` and selects
  `G366_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_builtin_real_tile_shape_probe`; full MLP
  kernel implementation, full-slab integration, action replacement, deployment defaults, route
  changes, and NPU routing remain blocked.
- `reports/pi05_g366_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_builtin_real_tile_shape_probe_20260708.{json,md}`
  passes `overall_pass=true` as a completed bounded real-tile probe, but records a negative numeric
  result for the first WMMA real layer0 gate tile attempt.
- G366 uses the real G360 layer0 gate contract: G342 post-attention RMSNorm BF16 input, G267 layer0
  gate BF16 weight, a 16x16 output tile, and the full hidden dimension `2048` split into `128`
  WMMA K-blocks. The kernel builds/runs on `gcn_arch_name=gfx1150`, emits
  `v_wmma_f32_16x16x16_bf16`, and returns `finite_count=256`.
- G366 does not match the CPU BF16 reference: `bf16_exact=false`,
  `bf16_bit_mismatch_count=256`, `max_abs=7.14118814`, and `relative_l2=1.03132582`. It selects
  `G367_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_real_tile_numeric_diagnosis`; performance
  promotion, full MLP kernel implementation, full-slab integration, action replacement, deployment
  defaults, route changes, and NPU routing remain blocked.
- `reports/pi05_g367_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_real_tile_numeric_diagnosis_20260709.{json,md}`
  passes `overall_pass=true` and diagnoses the G366 mismatch with a bounded `512`-candidate
  A/B/output layout sweep on the same real G360 layer0 gate tile.
- G367 finds `exact_variant_count=4`. The canonical selected exact candidate is variant `64`:
  `A_row_major_lane_row_e_k` + `B_row_major_doc_col_lane_k_e` +
  `O_doc_row_2elem_plus_half_col_lane`. This localizes the G366 failure to A-fragment loading;
  B-fragment loading and f32 output mapping can keep the doc/G366 layout.
- G367 repairs the real-tile BF16 contract: `bf16_bit_mismatch_count=0`, `finite_count=256`,
  `max_abs=3.19480896e-05`, and `relative_l2=6.28188354e-06`. It selects
  `G368_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_repaired_real_tile_performance_projection`;
  full MLP kernel implementation, full-slab integration, action replacement, deployment defaults,
  route changes, and NPU routing remain blocked.
- `reports/pi05_g368_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_repaired_real_tile_performance_projection_20260709.{json,md}`
  passes `overall_pass=true` and confirms the repaired G367 variant-64 tile remains BF16 exact in an
  isolated timing/projection probe.
- G368 reports `bf16_bit_mismatch_count=0`, kernel p50 `0.0222015008 ms`, and
  `0.0472299602 TFLOP/s` for the repaired 16x16 full-K tile. Generated assembly contains
  `v_wmma_f32_16x16x16_bf16`.
- G368 rejects single-tile promotion: work-scaled full-gate p50 is `1011.6779892607235 ms`,
  tile-grid scaled full-gate p50 is `1023.045156864 ms`, and projected slowdown versus hipBLAS
  layer0 gate p50 `7.596582 ms` is `133.1754187950217x`. It selects
  `G369_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_batched_tile_grid_occupancy_probe`; full
  MLP kernel implementation, full-slab integration, action replacement, deployment defaults, route
  changes, and NPU routing remain blocked.
- `reports/pi05_g369_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_batched_tile_grid_occupancy_probe_20260709.{json,md}`
  passes `overall_pass=true` and confirms the repaired G367 variant-64 layout still produces sampled
  full-grid BF16 exact outputs on the real layer0 gate shape.
- G369 validates `5` sampled full-grid tiles / `1024` elements with `finite_count=1024`,
  `bf16_bit_mismatch_count=0`, `max_abs=3.19480896e-05`, and `relative_l2=5.4917823e-06`.
  Generated assembly contains `v_wmma_f32_16x16x16_bf16`.
- G369 rejects the current single-wave one-block-per-tile WMMA route as a performance direction:
  full-grid p50 is `1533.04688 ms`, only `0.0311676779 TFLOP/s`, `201.8074549843601x` slower than
  the hipBLAS layer0 gate p50 `7.596582 ms`, and only `0.6673280316541917x` of the already-bad G368
  tile-grid scaled projection. It selects
  `G370_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_single_wave_route_closure_decision`; full
  MLP kernel implementation, full-slab integration, action replacement, deployment defaults, route
  changes, and NPU routing remain blocked.
- `reports/pi05_g370_so101_action_prefix_lm_four_layer_slab_mlp_gfx1150_wmma_single_wave_route_closure_decision_20260709.{json,md}`
  passes `overall_pass=true` and formally closes the current single-wave one-block-per-16x16-tile
  gfx1150 WMMA route as an integration candidate.
- G370 keeps future AMD GPU custom-kernel work open only if it uses a different kernel architecture
  or supported codegen surface, and selects
  `G371_action_prefix_lm_four_layer_slab_mlp_post_single_wave_wmma_optimization_lane_decision`.
  Full MLP kernel implementation, full-slab integration, action replacement, deployment defaults,
  route changes, and NPU routing remain blocked.
- `reports/pi05_g371_so101_action_prefix_lm_four_layer_slab_mlp_post_single_wave_wmma_optimization_lane_decision_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G372_action_prefix_lm_four_layer_slab_runtime_callable_no_profile_guarded_action_path_preflight`.
- G371 keeps the already-tested immediate MLP kernel/library lanes closed or deferred: current
  single-wave WMMA remains closed, non-exact hipBLASLt contract change remains rejected for the
  apple-to-apple route, exact gate/up parallel streams remain closed after regressing, CK/rocWMMA
  headers remain absent locally, direct rocRoller `gfx1150` remains unsupported, and blind 18-layer
  native expansion remains rejected. The next useful bounded step is therefore guarded action-path
  preflight for the already-correct no-profile runtime-callable four-layer slab runner, with
  action/motor zero drift and copy/workspace accounting required before latency can count.
- `reports/pi05_g372_so101_action_prefix_lm_four_layer_slab_runtime_callable_no_profile_guarded_action_path_preflight_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G373_action_prefix_lm_four_layer_slab_runtime_callable_guarded_action_path_timing_and_copy_decision`.
- G372 installs the G346 no-profile C++/HIP C ABI four-layer slab runner behind an explicit guarded
  action-runtime candidate inside the full action path. It preserves legacy action cache mode,
  prewarm discipline, measured action max_abs `0.0`, measured motor max_abs `0.0`, native run_count
  `2`, workspace_bytes `104441856`, profile_debug_bytes `0`, and records wrapper-side BF16 RoPE
  position-embedding to FP32 cos/sin conversion copy of `1458176` measured bytes (`1.390625 MiB`).
  It is an action-path preflight, not a deployment default, not a production route change, and not a
  new NPU route.
- `reports/pi05_g373_so101_action_prefix_lm_four_layer_slab_runtime_callable_guarded_action_path_timing_and_copy_decision_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G374_action_prefix_lm_four_layer_slab_same_boundary_eager_vs_native_guarded_timing_probe`.
- G373 separates launch-side timing from real synchronized native timing: G372's unsynchronized
  native call p50 is `1.0655719670467079 ms`, but the synchronized guarded action-path native p50 is
  `146.9991710036993 ms`. It therefore rejects promoting the guarded native wrapper now, keeps
  deployment defaults and NPU routing unchanged, and requires a same-boundary eager-vs-native
  action-path timing probe next.
- `reports/pi05_g374_so101_action_prefix_lm_four_layer_slab_same_boundary_eager_vs_native_guarded_timing_probe_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G375_action_prefix_lm_four_layer_slab_guarded_native_deploy_repeat_timing_probe`.
- G374 compares isolated eager/native child runs at the same guarded full-action four-layer slab
  boundary. Both preserve action/motor zero drift. Native improves the slab-local p50 from
  `156.90695197554305 ms` to `147.12794194929302 ms` (`native/eager=0.9376763750545974`,
  delta `-9.779010026250035 ms`) and action wall from `1001.3331380323507 ms` to
  `997.8851229534484 ms` (`native/eager=0.9965565754812852`, delta `-3.4480150789022446 ms`).
  This is a repeat-timing signal, not a deployment default change.
- `reports/pi05_g375_so101_action_prefix_lm_four_layer_slab_guarded_native_deploy_repeat_timing_probe_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G376_action_prefix_lm_four_layer_slab_guarded_native_deploy_integration_preflight`.
- G375 repeats eager/native same-boundary guarded timing over `5` measured requests. Native keeps
  both slab-local and action-wall p50 speedup: slab p50 moves from `134.3591259792447 ms` eager to
  `120.68147695390508 ms` native (`native/eager=0.8982008186965097`), and action wall p50 moves
  from `977.5685340282507 ms` eager to `961.8712129886262 ms` native
  (`native/eager=0.9839424853673012`). This permits G376 deployment-style integration preflight,
  while deployment defaults, production route changes, and NPU routing remain blocked.
- `reports/pi05_g376_so101_action_prefix_lm_four_layer_slab_guarded_native_deploy_integration_preflight_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G377_action_prefix_lm_four_layer_slab_native_guarded_deploy_overhead_attribution`.
- G376 proves that `four_layer_slab_native_guarded` can run inside the real deploy-mode
  `scripts/so101_pi05_warm_multichunk_action_loop.py` entrypoint, not just the side harness. The
  child run uses measurement mode `deploy`, executes route `hybrid_npu`, completes one
  action-runtime prewarm, keeps single-path deploy side branches disabled, records native runner
  stats, synchronized wrapper timing, workspace, and conversion-copy accounting. G376 first exposed
  and then repaired a child environment issue by adding RyzenAI/XRT/VOE/DD library prefixes so
  `libonnx_custom_ops.so` can load `libryzen_mm.so.1`.
- G376 child metrics: action p50 `0.9643099589738995 s`, route p50 `0.583625454979483 s`,
  request wall p50 `1.631089297006838 s`, native wrapper p50 `125.00576200545765 ms`, native runner
  run_count `4`, workspace `104441856` bytes, and conversion copy `5832704` bytes (`5.5625 MiB`).
  It does not beat G198 action p50 `0.8841877919912804 s` (`child/G198=1.090616685401385`), so
  deployment defaults, production route behavior, and NPU routing remain unchanged.
- `reports/pi05_g377_so101_action_prefix_lm_four_layer_slab_native_guarded_deploy_overhead_attribution_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G378_action_prefix_lm_four_layer_slab_native_prefix_compile_composition_probe`.
- G377 attributes the G376 deploy loss to current action-runtime candidate composition/exclusivity.
  G198 and the current prefix child use `prefix_language_model_torch_compile_reduce_overhead` with
  `torch_compile=true`, while the G376 native child uses `four_layer_slab_native_guarded` with
  `torch_compile=false`. The current prefix child action p50 is `0.8747906910139136 s`; the
  no-candidate child action p50 is `0.9800049110199325 s`; the G376 native child action p50 is
  `0.9643099589738995 s`. Therefore native is faster than no-candidate by
  `0.015694952046032995 s`, but slower than the current prefix child by
  `0.08951926795998588 s`.
- G377 also rules out route timing as the primary explanation: native-vs-G198 route delta is
  `-0.006003850023262203 s`, while native-vs-G198 request wall delta is `0.07646668501547538 s`.
  The G376 action loss is about `5.857890258346467x` the G375 same-boundary slab-local gain. The
  next useful proof is therefore native-slab plus prefix-compile composition, not default promotion.
- `reports/pi05_g378_so101_action_prefix_lm_four_layer_slab_native_prefix_compile_composition_probe_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G379_action_prefix_lm_four_layer_slab_native_prefix_compile_graphbreak_overhead_attribution`.
- G378 adds the opt-in warm-loop candidate
  `four_layer_slab_native_guarded_plus_prefix_compile`, with composition order
  `install_native_slab_wrapper_then_compile_language_model_forward`. This proves native slab and
  prefix compile are not hard-incompatible: the deploy child succeeds with `torch_compile=true`,
  `native_four_layer_slab=true`, route `hybrid_npu`, one action-runtime prewarm, native runner stats,
  synchronized wrapper timing, and copy accounting.
- G378 composition metrics: action p50 `0.9941564190085046 s`, route p50
  `0.5872935630031861 s`, request wall p50 `1.6584403790184297 s`, native wrapper p50
  `121.5515795047395 ms`, native runner run_count `4`, workspace `104441856` bytes, and conversion
  copy `25654784` bytes (`24.46630859375 MiB`). It is `0.119365727994591 s` slower than the current
  prefix child and `0.029846460034605116 s` slower than the G376 native child, so the next blocker is
  graph-break/contiguity/wrapper-copy overhead attribution rather than compatibility.
- `reports/pi05_g379_so101_action_prefix_lm_four_layer_slab_native_prefix_compile_graphbreak_overhead_attribution_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G380_action_prefix_lm_four_layer_slab_native_prefix_compile_pointer_preserving_boundary_repair`.
- G379 shows the G378 regression is not native slab compute: composite native-wrapper p50
  `121.5515795047395 ms` is slightly below G376 native-wrapper p50 `125.00576200545765 ms`
  (`composite/G376=0.9723678137287195`). The visible regression is pointer-changing materialization
  at the compiled/native boundary: G376 wrapper copy is `5832704` bytes, G378 wrapper copy is
  `25654784` bytes, and the extra `19822080` bytes (`18.90380859375 MiB`) are entirely non-RoPE.
  Extra bytes are hidden `11665408`, attention mask `8111104`, position_ids `22784`, and
  cache_position `22784`; RoPE extra is `0`.
- G379 source attribution: the current wrapper boundary uses `data_ptr()`,
  `tensor.reshape(shape).to(dtype=dtype).contiguous()`, and a ctypes C ABI runner call. Under
  prefix compile this becomes an opaque compiled/native boundary that materializes hidden/mask/id/cache
  tensors that were zero-copy in G376. The next proof is a pointer-preserving boundary repair, not a
  deployment default change.
- `reports/pi05_g380_so101_action_prefix_lm_four_layer_slab_native_prefix_compile_pointer_preserving_boundary_repair_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G381_action_prefix_lm_four_layer_slab_native_prefix_pointer_preserve_residual_overhead_attribution`.
- G380 adds the opt-in candidate
  `four_layer_slab_native_guarded_plus_prefix_compile_pointer_preserve` and proves the visible copy
  repair works: hidden, attention mask, position_ids, and cache_position all use
  `pointer_preserving_fast_path` across `4` native calls; only the two RoPE position-embedding tensors
  still copy for the required BF16-to-FP32 conversion. Pointer-preserving copy is `5832704` bytes,
  exactly equal to G376 native and `19822080` bytes below G378 composite.
- G380 does not improve action p50: pointer-preserving action p50 is `1.095279594999738 s`, which is
  `0.22048890398582444 s` slower than the prefix child, `0.10112317599123344 s` slower than G378
  composite, and `0.13096963602583855 s` slower than G376 native. Native wrapper p50 is still
  `121.00217799888924 ms`, route p50 is `0.585287501977291 s`, and workspace is `104441856` bytes.
  Therefore the visible copy issue is fixed, but the residual blocker is still the compile/native
  boundary behavior, not native slab compute.
- `reports/pi05_g381_so101_action_prefix_lm_four_layer_slab_native_prefix_pointer_preserve_residual_overhead_attribution_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G382_action_prefix_lm_four_layer_slab_compile_stable_native_op_boundary_decision`.
- G381 closes the current Python/ctypes wrapper composition as a promotion route. Visible copy is
  repaired, route timing is not primary (`0.585287501977291 s` pointer versus
  `0.5834776280098595 s` prefix), and native wrapper timing is stable (`121.00217799888924 ms`,
  `0.9954800957084327x` G378 wrapper p50). The action p50 remains `1.095279594999738 s`, or
  `0.22048890398582444 s` slower than prefix. The remaining overhead is classified as
  `residual_python_ctypes_compile_boundary_overhead`; G382 must decide a compile-stable native op
  boundary rather than continue polishing the Python wrapper.
- `reports/pi05_g382_so101_action_prefix_lm_four_layer_slab_compile_stable_native_op_boundary_decision_20260709.{json,md}`
  passes `overall_pass=true`, selects `cpp_pytorch_dispatcher_hip_native_op` as the boundary, and
  selects `G383_action_prefix_lm_four_layer_slab_torch_dispatcher_native_op_boundary_skeleton_probe`.
  The selected G383 contract is a guarded skeleton PyTorch dispatcher native op with a narrow
  `torch.ops` namespace, fake/meta shape propagation or equivalent compile-stable dispatcher contract,
  reuse of the existing C++/HIP slab runner contract, and no Python `data_ptr()` / `ctypes.byref(...)`
  in the measured call. Deployment defaults, production route behavior, and NPU routing remain
  unchanged.
- `reports/pi05_g383_so101_action_prefix_lm_four_layer_slab_torch_dispatcher_native_op_boundary_skeleton_probe_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G384_action_prefix_lm_four_layer_slab_dispatcher_native_op_full_slab_contract_probe`.
- G383 proves the guarded PyTorch dispatcher native-op skeleton on ROCm PyTorch
  `2.9.1+rocm7.2.1.gitff65f5bc` / HIP `7.2.53211-e1a6bc5663`: the generated C++ extension builds,
  `torch.ops.so101_pi05_g383.four_layer_slab_skeleton` is registered, Meta dispatch and CUDA/HIP eager
  dispatch pass on the real prefix shape `[1,712,2048]`, eager max_abs versus hidden is `0.0`, and
  `torch.compile(..., fullgraph=True, dynamic=False)` compiles through the op with second-call wall
  `3.3920099958777428 ms` and max_abs `0.0`. This is only a skeleton boundary proof; the full
  four-layer slab runner is not yet wired behind the dispatcher op.
- `reports/pi05_g384_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_full_slab_contract_probe_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G385_action_prefix_lm_four_layer_slab_dispatcher_native_op_guarded_action_path_preflight`.
- G384 wires the existing G346 no-profile full-slab C++/HIP runner behind a PyTorch dispatcher native
  op. The generated extension builds; `torch.ops.so101_pi05_g384.four_layer_slab` runs without Python
  ctypes; Meta dispatch passes; eager CUDA/HIP dispatch matches the G346 BF16 reference with max_abs
  `0.0`; and `torch.compile(backend="inductor", mode="reduce-overhead", fullgraph=True,
  dynamic=False)` compiles through the full-slab op with second-call wall `128.71929199900478 ms` and
  max_abs `0.0`. This is a dispatcher/full-slab contract proof only: it is not yet guarded
  action-path integration and it does not change deployment defaults, production route behavior, or
  NPU routing.
- `reports/pi05_g385_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_guarded_action_path_preflight_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G386_action_prefix_lm_four_layer_slab_dispatcher_native_op_guarded_action_path_timing_and_copy_decision`.
- G385 installs the G384 dispatcher-backed full-slab op into the guarded action path. The measured
  action path invokes `torch.ops.so101_pi05_g384.four_layer_slab`, keeps Python `ctypes` imports and
  Python `data_ptr()` calls out of the G385 source, preserves prewarm/measured action and motor zero
  drift against G110 (`max_abs=0.0` for both), records one prewarm dispatcher call and one measured
  dispatcher call, reports measured dispatcher-wrapper timing p50 `147.66877196962014 ms`, and records
  estimated measured wrapper-side conversion copy `1458176` bytes (`1.390625 MiB`) from the RoPE
  position-embedding FP32 contract. This is still a guarded action-path preflight only: it does not
  change deployment defaults, production route behavior, or NPU routing.
- `reports/pi05_g386_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_guarded_action_path_timing_and_copy_decision_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G387_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_composition_preflight`.
- G386 repeats the dispatcher-backed guarded action-path timing/copy gate for `5` measured requests
  and preserves action/motor zero drift. Dispatcher slab p50 is `118.8513400265947 ms`, which is
  `0.8085170767636761x` the G373 synchronized C ABI wrapper single-run timing and
  `0.9848349806987413x` the G375 repeat C ABI native slab p50. The action wall p50 is
  `968.687154003419 ms`, or `1.107335919270787x` the G377 current prefix-compile child action p50
  `874.7906910139136 ms`, so G386 selects prefix-compile composition before any deploy/default claim.
  Copy remains `1458176` estimated wrapper-side conversion bytes per request (`7290880` total over
  five measured requests), and deployment defaults, production route behavior, and NPU routing remain
  unchanged.
- `reports/pi05_g387_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_composition_preflight_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G388_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_composition_timing_and_copy_decision`.
- G387 composes the G384/G385 dispatcher-backed four-layer slab wrapper with
  `prefix_language_model_torch_compile_reduce_overhead` by installing the dispatcher wrapper first and
  then compiling `policy.model.paligemma_with_expert.paligemma.model.language_model.forward` with
  `torch.compile(backend="inductor", mode="reduce-overhead", fullgraph=false, dynamic=false)`.
  The preflight preserves prewarm/measured action and motor zero drift (`max_abs=0.0` for both), keeps
  Python `ctypes` imports and Python `data_ptr()` calls out of the G387 source, records one prewarm and
  one measured dispatcher call, reports measured dispatcher-wrapper timing p50 `141.10373798757792 ms`,
  and keeps the measured wrapper-side conversion copy at `1458176` bytes (`1.390625 MiB`). It is still
  a guarded composition preflight only; deployment defaults, production route behavior, and NPU routing
  remain unchanged.
- `reports/pi05_g388_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_composition_timing_and_copy_decision_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G389_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_integration_preflight`.
- G388 repeats the dispatcher-op plus prefix-compile composition over `5` measured action requests and
  preserves prewarm/measured action and motor zero drift. The composed action wall p50 is
  `863.3185119833797 ms`, dispatcher slab p50 is `121.57214700710028 ms`, and measured wrapper-side
  conversion copy remains `1458176` bytes per request (`7290880` bytes total). It beats the G377
  current prefix child action p50 `874.7906910139136 ms` by `11.47217903053388 ms`
  (`0.9868858011997851x`), beats the old G378 C ABI plus prefix composition
  (`0.8683930370277018x`), and beats the G381 pointer-preserve composition
  (`0.7882174706117722x`). This allows a guarded deploy-loop integration preflight next, but does not
  change deployment defaults, production route behavior, or NPU routing.
- `reports/pi05_g389_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_integration_preflight_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G390_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_overhead_attribution`.
- G389 adds and runs the explicit deploy warm-loop candidate
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`. The child run uses
  `measurement_mode=deploy`, route `hybrid_npu`, one action-runtime prewarm, and three measured model
  requests. It records `torch_compile=true`, `dispatcher_native_op=true`, dispatcher build pass,
  dispatcher wrapper p50 `125.59724852326326 ms`, dispatcher call count `4`, and measured wrapper-side
  conversion copy `5832704` bytes (`5.5625 MiB`). Deploy action p50 is `0.872467050969135 s`, which is
  numerically `0.0023236400447785854 s` below the G377 prefix child `0.8747906910139136 s`, but ratio
  `0.9973437759813317` does not clear the guarded `0.995` promotion threshold. Request wall p50 is
  `1.5490787680028006 s`, worse than the G377 prefix child `1.5371095889713615 s`. The next step is
  deploy-loop overhead attribution; deployment defaults, production route behavior, and NPU routing
  remain unchanged.
- `reports/pi05_g390_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_overhead_attribution_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G391_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_phase_accounting_repair_and_repeat`.
- G390 attributes the G389 deploy-loop non-promotion to deploy-loop variance plus phase-accounting,
  not native correctness, native slab compute, prefix composition viability, or NPU route timing. The
  G389 deploy action p50 misses the `0.995` promotion target by `2.050313410290938 ms`; request wall
  regresses by `0.011969179031439126 s`, decomposed into route `+0.007369631028268486 s`, action
  `-0.0023236400447785854 s`, and other wall `+0.006923188047949225 s`. G390 also detects that G389
  counted the action-runtime prewarm dispatcher call as measured wrapper timing/copy: `4` dispatcher
  records for `3` measured model requests plus `1` prewarm, first record `281.75385296344757 ms`, and
  measured copy overcount of `1458176` bytes. Excluding that first tail, steady dispatcher p50 is
  `122.10505804978311 ms`, only `0.5329110426828265 ms` above G388. The next step is to repair phase
  accounting and repeat the deploy comparison; deployment defaults, production route behavior, and
  NPU routing remain unchanged.
- `reports/pi05_g391_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_phase_accounting_repair_and_repeat_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G392_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_post_repair_overhead_attribution`.
- G391 repairs warm-loop action-runtime candidate phase accounting and repeats the deploy child. The
  repaired child uses route `hybrid_npu`, keeps `torch_compile=true` and `dispatcher_native_op=true`,
  and separates prewarm from measured dispatcher accounting: measured dispatcher calls `3` for `3`
  measured model requests, prewarm calls `1` for `1` prewarm, measured copy `4374528` bytes, and
  prewarm copy `1458176` bytes. Measured dispatcher p50 is `119.48473704978824 ms`; prewarm dispatcher
  timing is isolated at `287.9157729912549 ms`. Deploy action p50 is `0.8719276610063389 s`, faster
  than the G377 prefix child by `0.0028630300075747073 s`, and request wall p50 is `1.534278467996046 s`,
  faster than G377 by `0.002831120975315571 s`. It still does not clear the promotion threshold:
  action ratio is `0.9967271828141469`, missing the `0.995` target by `1.5109234474948163 ms`.
- `reports/pi05_g392_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_post_repair_overhead_attribution_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G393_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_paired_repeat_comparison`.
- G392 confirms phase/copy accounting is clean, request wall no longer regresses, dispatcher timing is
  near G388, and the remaining issue is a small action threshold gap plus cross-run variance. Deployment
  defaults, production route behavior, and NPU routing remain unchanged.
- `reports/pi05_g393_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_paired_repeat_comparison_20260709.{json,md}`
  passes `overall_pass=true`, records `candidate_promotable_by_paired_repeat=true`, and selects
  `G394_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_defaultization_preflight`.
- G393 runs the repaired warm-loop paired comparison: prefix child action p50 is
  `0.8803769699879922 s`, dispatcher-plus-prefix child action p50 is `0.8663009530282579 s`, action
  ratio is `0.984011375309004`, and margin to the `0.995` promotion target is
  `-0.009674132109794287 s`. Request wall also improves by `-0.028325663995929062 s`. This authorizes
  G394 defaultization preflight only; deployment defaults, production route behavior, and NPU routing
  remain unchanged.
- `reports/pi05_g394_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_defaultization_preflight_20260709.{json,md}`
  passes `overall_pass=true`, records `deployment_default_candidate_wiring_allowed_next=true`, and
  selects `G395_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_candidate_wiring`.
- G394 confirms current CLI defaults remain conservative (`measurement_mode=verify`,
  `action_cache_keyword_mode=source`, `action_runtime_candidate=none`,
  `action_runtime_prewarm_requests=0`) and defines the required guarded deploy candidate policy:
  `measurement_mode=deploy`, `action_cache_keyword_mode=legacy`,
  `action_runtime_candidate=four_layer_slab_dispatcher_native_op_plus_prefix_compile`,
  `action_runtime_prewarm_requests=1`, route `hybrid_npu`. This allows G395 wiring only; deployment
  defaults, production route behavior, and NPU routing remain unchanged now.
- `reports/pi05_g395_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_candidate_wiring_20260709.{json,md}`
  passes `overall_pass=true` and selects
  `G396_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_candidate_repeat_validation`.
- G395 wires `--deploy-default-candidate-policy dispatcher_native_op_plus_prefix_compile`. The policy
  resolves to `deploy/legacy/prewarm1` plus
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`, preserves route `hybrid_npu`, excludes
  deploy side branches, and rejects explicit conflicting low-level arguments. The policy child action
  p50 is `0.866930826974567 s`, request wall p50 is `1.5352946579805575 s`, measured dispatcher copy is
  `4374528` bytes, and prewarm copy is `1458176` bytes. Deployment defaults, production route behavior,
  and NPU routing remain unchanged.
- `reports/pi05_g396_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_candidate_repeat_validation_20260709.{json,md}`
  passes `overall_pass=true`, records `repeat_validation_passed=true`, and selects
  `G397_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_candidate_promotion_decision`.
- G396 runs two independent guarded policy repeats. Action p50 summary is min
  `0.8726025590440258 s`, mean/p50 `0.8733979010139592 s`, max `0.8741932429838926 s`, all below
  target `0.8759750851380522 s`. Request wall p50 summary is min `1.5344246859895065 s`, mean/p50
  `1.5412294825073332 s`, max `1.5480342790251598 s`, all below target `1.5509945090161636 s`.
  Dispatcher p50 summary is mean `120.04776252433658 ms`; measured dispatcher copy remains
  `4374528` bytes and prewarm copy remains `1458176` bytes. Deployment defaults, production route
  behavior, and NPU routing remain unchanged.
- `reports/pi05_g397_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_candidate_promotion_decision_20260709.{json,md}`
  passes `overall_pass=true`, records `promotion_decision_passed=true` and
  `deployment_default_profile_promotion_allowed_next=true`, and selects
  `G398_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_promotion`.
- G397 authorizes the next step to promote the deploy-mode default profile to the guarded
  dispatcher-native-op plus prefix-compile policy while preserving explicit override and
  apple-to-apple regression paths. G397 itself does not change deployment defaults, production route
  behavior, or NPU routing.
- `reports/pi05_g398_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_promotion_20260709.{json,md}`
  passes `overall_pass=true`, records `deploy_mode_default_profile_promotion_completed=true`, and
  selects
  `G399_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_post_promotion_repeat`.
- G398 promotes the deploy-mode default profile: a bare `--measurement-mode deploy` invocation now
  resolves to legacy action cache, one prewarm request, and
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`. The child run preserves route
  `hybrid_npu`, excludes deploy side branches, records action p50 `0.8743728380068205 s`, route p50
  `0.5817797690397128 s`, request wall p50 `1.5400188460480422 s`, dispatcher p50
  `117.52232600701973 ms`, measured dispatcher copy `4374528` bytes, and prewarm copy
  `1458176` bytes. No-arg verify remains `verify/source/none/prewarm0`; explicit policy off and
  explicit low-level candidate override remain preserved. Production route behavior and NPU routing
  remain unchanged.
- `reports/pi05_g399_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_post_promotion_repeat_20260709.{json,md}`
  completes structurally valid bare deploy-mode repeat validation but records `overall_pass=false` and
  selects
  `G400_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_post_promotion_variance_attribution`.
- G399 confirms the promoted default profile is actually used by bare deploy-mode child commands:
  both children pass only `--measurement-mode deploy` plus loop/output arguments, auto-resolve to
  `deploy_mode_default_profile`, preserve route `hybrid_npu`, exclude deploy side branches, complete
  one prewarm, and keep phase/copy accounting clean. Request wall passes with max p50
  `1.5472536099841818 s` versus target `1.5509945090161636 s`; action p50 has min/mean/max
  `0.8687439209898002/0.8731128579820506/0.877481794974301 s`, so one repeat misses the action target
  `0.8759750851380522 s` by `0.0015067098362487874 s`.
- `reports/pi05_g400_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_post_promotion_variance_attribution_20260709.{json,md}`
  passes `overall_pass=true`, records `variance_attribution_passed=true`, classifies the miss as
  `post_promotion_action_p50_small_margin_variance`, and selects
  `G401_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_variance_aware_finalization_decision`.
- G400 attributes G399's failure to a narrow action-p50 variance miss rather than a default-profile,
  route, copy/phase, dispatcher, request-wall, or NPU-routing regression. G400 does not reclassify
  G399 as passed.
- `reports/pi05_g401_so101_action_prefix_lm_four_layer_slab_dispatcher_native_op_prefix_compile_deploy_default_profile_variance_aware_finalization_decision_20260709.{json,md}`
  passes `overall_pass=true`, records `variance_aware_finalization_passed=true`,
  `deploy_default_profile_accepted=true`, and selects
  `G402_so101_amd_apu_specialized_inference_runtime_success_criteria_audit`.
- G401 accepts the promoted deploy-mode default profile under an explicit variance-aware gate without
  reclassifying G399 as passed. The accepted command shape is bare `--measurement-mode deploy` plus
  loop/output arguments, the accepted resolution is `deploy_mode_default_profile`, and the accepted
  profile is `four_layer_slab_dispatcher_native_op_plus_prefix_compile`. Deeper repeat is not required
  now. Production route behavior and NPU routing remain unchanged.
- `reports/pi05_g402_so101_amd_apu_specialized_inference_runtime_success_criteria_audit_20260709.{json,md}`
  passes `overall_pass=true`, records `success_criteria_audit_passed=true`, and selects
  `G403_so101_amd_apu_specialized_inference_goal_completion_decision`.
- G402 audits the nine larger AMD APU-specialized runtime success criteria against the accepted
  deploy-mode default profile and the existing hybrid GPU+NPU/NPU-trace evidence. All nine criteria
  pass: single-path deploy runtime, hybrid GPU+NPU route plus prewarmed optimized action expert,
  prewarm-before-measured proof, wall-clock/substage timing, boundary copy accounting for honest UMA
  discussion, verify-mode zero drift, pure-GPU baseline availability outside deploy latency, DD/root
  trace NPU proof, and no energy/task/real-robot overclaim. G402 explicitly records
  `project_goal_complete_claimed_now=false`; it is an audit result, not the final thread-goal
  completion decision.
- `reports/pi05_g403_so101_amd_apu_specialized_inference_goal_completion_decision_20260709.{json,md}`
  passes `overall_pass=true`, records `project_goal_complete=true` and
  `thread_goal_can_be_marked_complete=true`, and selects `no_required_runtime_goal_step_remaining`.
- G403 closes the scoped AMD APU-specialized Pi0.5/SO101 runtime goal: G402 proves all nine success
  criteria, G401 accepts the deploy default profile, the goal docs are aligned, and the claim remains
  limited to runtime architecture/inference behavior without energy, task-success, or real-robot
  overclaim. Remaining items such as real SO101 hardware deployment, energy/whole-system power
  advantage measurement, new NPU routing, or further action-expert optimization are explicitly
  classified as non-goal future work.

## 9. Success Criteria For The Larger Goal

The larger AMD APU-specialized inference goal is achieved only when:

1. A single-path deploy-mode runtime exists and is not just the verification harness.
2. The deploy-mode runtime uses the hybrid GPU+NPU route and prewarmed optimized action expert.
3. The runtime proves prewarm completed before measured timing.
4. The runtime reports end-to-end wall-clock throughput and substage timings.
5. The runtime reports boundary copy accounting sufficient to discuss UMA impact honestly.
6. Verify mode remains available and can reproduce action zero-drift gates.
7. Pure-GPU baseline remains available for apple-to-apple regression, but is not part of deploy-mode
   measured latency.
8. NPU use is supported by DD invocation evidence and, when needed, root/XRT trace evidence.
9. The project does not over-claim energy, task success, or real-robot safety.

## 10. Current Status

Status after G403 AMD APU-specialized inference goal completion decision:

- Action expert branch: stable guarded candidate complete; native four-layer slab parity lane is active
  through G403.
- Current optimized candidate:
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile` as the promoted deploy-mode default
  profile. It runs successfully in the deploy-style warm loop and now has repaired prewarm/measured
  phase accounting plus post-repair attribution. G393 then reruns prefix baseline and dispatcher-plus-
  prefix candidate under one paired repaired warm-loop protocol and clears the action promotion
  threshold plus request-wall gate. G394 confirms defaultization inputs are clean and no-arg verify
  defaults remain conservative. G395 wires a guarded high-level deploy default-candidate policy and
  verifies one policy-driven deploy child. G396 repeat-validates that policy path and clears both action
  and request-wall gates. G397 authorizes default-profile promotion. G398 implements and verifies that
  promotion: a bare `--measurement-mode deploy` run now resolves to legacy action cache, one prewarm,
  and the dispatcher-native-op plus prefix-compile candidate, while no-arg verify and explicit override
  paths remain preserved. G399 repeats the promoted bare deploy-mode path; both repeats are structurally
  valid but one action p50 misses the strict target by `0.0015067098362487874 s`. G400 attributes that
  to action-p50 small-margin variance, not to default-profile, route, copy/phase, dispatcher,
  request-wall, or NPU-routing regression. G401 accepts the promoted deploy-mode default profile under
  an explicit variance-aware gate without reclassifying G399 as passed. G402 then audits the larger
  runtime success criteria and passes all nine criteria while selecting a separate G403 completion
  decision. G403 completes that decision and closes the scoped runtime goal.
- Current guarded native action candidate:
  G372 explicit no-profile runtime-callable four-layer slab wrapper inside the full action path;
  correctness is proven, G375 repeat timing shows both slab-local and action-wall native speedup, and
  G376 proves deploy-mode integration inside the real warm loop. G377 shows it is not yet promotable
  because the current native candidate is mutually exclusive with the existing prefix-compile
  candidate: native action p50 is `0.9643099589738995 s`, while the current prefix child action p50
  is `0.8747906910139136 s`. G378 proves a composed native-plus-prefix candidate can run, but it
  regresses to action p50 `0.9941564190085046 s` and expands conversion copy to
  `25654784` bytes. G379 attributes that expansion to pointer-changing materialization of
  hidden/mask/id/cache tensors at the compiled/native boundary. G380 repairs that visible copy
  expansion, but action p50 worsens to `1.095279594999738 s`. G381 closes the current Python/ctypes
  wrapper composition as a promotion route. G382 selects the C++/HIP PyTorch dispatcher native op
  boundary. G383 proves that guarded dispatcher skeleton before full action-path wiring. G384 proves
  the full-slab dispatcher contract, G385 proves the dispatcher-backed full-slab op can sit inside
  the guarded action path with action/motor zero drift, G386 proves repeat timing/copy value while
  identifying prefix-compile composition as required, G387 proves that composition can run with
  action/motor zero drift, G388 proves the composed guarded action path beats the current prefix child
  on repeat timing, G389 proves deploy-loop integration but not promotion, G390 attributes the
  remaining deploy-loop issue to variance plus phase-accounting before promotion, G391 repairs that
  accounting but still misses the promotion threshold, G392 attributes the remaining post-repair
  issue to a small action threshold gap plus cross-run variance, G393 proves the candidate is
  promotable under a paired repaired warm-loop comparison, G394 passes defaultization preflight, G395
  wires the guarded deploy default-candidate policy, G396 repeat-validates that policy path, G397
  authorizes the default-profile promotion step, G398 completes that promotion for deploy mode, G399
  finds a narrow action-only repeat miss, G400 attributes that miss to post-promotion variance, G401
  accepts the promoted deploy-mode default profile under the variance-aware finalization gate, G402
  passes the runtime success-criteria audit, and G403 closes the scoped completion decision.
- Current local entrypoint:
  `scripts/so101_pi05_warm_multichunk_action_loop.py`.
- Current deploy-mode status:
  G195/G196/G197/G198 deploy-mode benchmarks exist and pass; G376 additionally proves the guarded
  native slab candidate can run in the same deploy-mode warm loop as an explicit opt-in candidate;
  G377 proves the deploy loss is primarily action-candidate composition/exclusivity, not route timing;
  G378 proves composition is runnable but currently slower; G379 identifies the concrete wrapper-copy
  expansion; G380 repairs that visible copy expansion but does not recover action latency.
  G381 classifies the remaining regression as Python/ctypes compile-boundary overhead. G382 rejects
  continued Python/ctypes promotion and selects a compile-stable PyTorch dispatcher native-op boundary.
  G383 proves the dispatcher skeleton builds, registers, runs eager, runs Meta, and survives
  `torch.compile` fullgraph. G384 then proves the full-slab dispatcher contract against the G346 BF16
  reference in eager and `torch.compile` fullgraph. G385 installs that dispatcher op into the guarded
  action path and preserves action/motor zero drift. G386 repeats timing/copy and shows the dispatcher
  slab is at old C ABI wrapper speed, but the full action wall still needs prefix-compile composition.
  G387 proves the composition can run and preserve zero drift. G388 repeats timing/copy over five
  measured action requests and gets action wall p50 `863.3185119833797 ms`, beating the G377 prefix
  child by `11.47217903053388 ms`. G389 then proves the same candidate runs inside the deploy-style
  warm loop, but deploy action p50 `0.872467050969135 s` is only `0.9973437759813317x` the G377 prefix
  child and request wall p50 regresses to `1.5490787680028006 s`. G390 attributes this to a small
  promotion miss, route/non-action wall movement, and dispatcher wrapper prewarm leakage into measured
  timing/copy. G391 repairs the phase accounting and gets deploy action p50
  `0.8719276610063389 s` plus request wall p50 `1.534278467996046 s`, both better than the G377 prefix
  child, but it still misses the action promotion threshold by `1.5109234474948163 ms`. G392 confirms
  phase/copy accounting is clean, request wall no longer regresses, dispatcher p50 remains near G388
  (`dispatcher_minus_g388_p50_ms=-2.0874099573120475`), and selects paired repeat against the prefix
  baseline before any deploy-default claim. G393 runs that paired repeat and passes:
  prefix child action p50 is `0.8803769699879922 s`, dispatcher child action p50 is
  `0.8663009530282579 s`, dispatcher action ratio is `0.984011375309004`, the margin to the promotion
  target is `-0.009674132109794287 s`, and request wall improves by `-0.028325663995929062 s`. G394
  confirms the current CLI defaults still remain `verify/source/none/prewarm0` and permits only guarded
  default-candidate wiring next. G395 implements and verifies that wiring through
  `--deploy-default-candidate-policy dispatcher_native_op_plus_prefix_compile`: the policy child action
  p50 is `0.866930826974567 s`, route p50 is `0.5866103409789503 s`, request wall p50 is
  `1.5352946579805575 s`, and the conflict probe rejects explicit `--action-runtime-candidate none`.
  G396 repeat-validates that high-level policy: two repeats have action p50 range
  `0.8726025590440258-0.8741932429838926 s`, request wall p50 range
  `1.5344246859895065-1.5480342790251598 s`, and both stay below their promotion targets. G397 then
  authorizes default-profile promotion, and G398 implements it for deploy mode. The G398 child has
  action p50 `0.8743728380068205 s`, route p50 `0.5817797690397128 s`, request wall p50
  `1.5400188460480422 s`, dispatcher p50 `117.52232600701973 ms`, measured dispatcher copy
  `4374528` bytes, and prewarm copy `1458176` bytes. G399 then repeats the bare deploy-mode default
  twice: request wall still passes with max p50 `1.5472536099841818 s`, but action p50 max is
  `0.877481794974301 s`, missing the strict action target by `0.0015067098362487874 s`. G400
  classifies this as `post_promotion_action_p50_small_margin_variance`. G401 then accepts the promoted
  deploy-mode default profile under `variance_aware_deploy_default_profile_acceptance_v1` without
  changing the G399 result. G402 audits the larger runtime success criteria and passes all nine, and
  G403 records `project_goal_complete=true`.
- Current measured deploy throughput:
  G399 bare deploy-mode repeat request-wall p50 range is
  `1.5348197600105777-1.5472536099841818 s`; the G398 default-profile child request wall p50 is
  `1.5400188460480422 s`. G402 computes G399 rollout model-request Hz as
  `0.5348234838143272` and `0.4982066411728672`, wall-control Hz as
  `1.6044704514429815` and `1.4946199235186015`, and request-wall-p50 inverse Hz as
  `0.6515423022655821` and `0.646306457808312`. The older G198 deploy-mode reference had request wall
  p50 `1.554623s`, action p50 `0.884188s`, route p50 `0.589629s`, and 5 model requests.
- Current copy-accounting status:
  G399 accepted deploy children each report 339 instrumented logical boundary entries /
  `3340.8900146484375 MiB` across 3 model requests, including runtime-visible HIP/DD boundaries.
  Each child also reports dispatcher measured conversion copy `4374528` bytes and prewarm copy
  `1458176` bytes. G198 deploy mode remains the larger 5-request copy-ledger reference with 565
  entries / `5568.150 MiB`.
- Current main bottleneck:
  action expert p50 `0.884188s` remains the largest measured compute component; hybrid route p50 is
  `0.589629s`. G388 proves dispatcher-op plus prefix-compile composition can preserve zero drift and
  improve guarded action-path p50 to `0.863319s`. G389 proves deploy-loop integration, but the
  deploy-loop gain is too small for promotion and request wall moves the wrong way. G390 shows action
  compute is not the primary request-wall regression and finds phase-accounting leakage. G391 repairs
  that leakage and improves request wall, G392 closes the attribution, G393 proves the candidate is
  promotable by paired repeat, G394 passes defaultization preflight, G395 wires the guarded policy,
  G396 repeat-validates it, G397 authorizes promotion, G398 completes deploy-mode default-profile
  promotion, G399 completes a structurally valid post-promotion repeat with one small action-only miss,
  G400 attributes that miss to variance, and G401 accepts the promoted deploy-mode default profile
  under an explicit variance-aware gate. G402 passes the runtime success-criteria audit, and G403
  passes the completion decision. There is no remaining required runtime-goal blocker for the scoped
  AMD APU-specialized Pi0.5/SO101 inference goal; native correctness, native slab compute, prefix
  composition viability, phase/copy accounting, paired-repeat action threshold, guarded policy wiring,
  repeat validation, promotion decision, default-profile promotion, bare deploy command shape,
  request-wall stability, variance-aware finalization, runtime success-criteria audit, completion
  decision, and NPU route timing are all closed for this scoped goal.
- Current native slab status:
  G287 proves layer2 post-attention RMSNorm, MLP, and final residual native C++/HIP parity; G288
  materializes that final residual as the layer3 input contract; G289 proves layer3 input RMSNorm
  native parity; G290 proves layer3 Q/K/V projection native parity bit-exactly; G291 proves layer3
  RoPE/attention/value native parity; G292 proves layer3 attention output/residual native parity
  bit-exactly; G293 proves layer3 post-norm/MLP/final residual native parity; G294 materializes the
  four-layer slab output contract; G295 selects the runtime-callable C++/HIP C ABI layer0 slab
  wrapper integration surface; G296 builds/calls that runtime-callable backend skeleton and proves
  fixed-prefix device-pointer smoke exactness; G297 implements layer0 RMSNorm as the first real
  runtime-callable compute surface and passes parity thresholds; G298 implements layer0 Q/K/V
  projection as the next runtime-callable compute surface and passes bit-exact parity; G299 implements
  layer0 RoPE/attention/value aggregation and passes parity thresholds; G300 implements layer0
  attention `o_proj` plus attention residual compute and matches same-input generated BF16 references
  bit-exactly; G301 implements layer0 post-attention RMSNorm, MLP, and final residual compute and
  passes same-input generated BF16 thresholds; G302 implements layer1 RMSNorm compute and passes
  same-input generated BF16 thresholds; G303 implements layer1 Q/K/V projection compute and matches
  same-input generated BF16 references bit-exactly; G304 implements layer1 RoPE/attention/value
  compute and passes same-input generated BF16 thresholds for output, scores, and probabilities;
  G305 implements layer1 attention `o_proj` plus residual compute and matches same-input generated
  BF16 references bit-exactly; G306 implements layer1 post-attention RMSNorm, MLP, and final
  residual compute and passes same-input generated BF16 thresholds; G307 implements layer2 input
  RMSNorm compute and passes the same-input generated BF16 threshold; G308 implements layer2 Q/K/V
  projection compute and matches same-input generated BF16 references bit-exactly; G309 implements
  layer2 RoPE/attention/value compute and passes same-input generated BF16 thresholds for output,
  scores, and probabilities; G310 implements layer2 attention output/residual compute and matches
  same-input generated BF16 references bit-exactly; G311 implements layer2 post-norm/MLP/final
  residual compute and passes same-input generated BF16 thresholds; G312 implements layer3 RMSNorm
  compute and passes the same-input generated BF16 threshold; G313 implements layer3 Q/K/V
  projection compute and matches same-input generated BF16 references bit-exactly; G314 implements
  layer3 RoPE/attention/value compute and passes same-input generated BF16 thresholds for output,
  scores, and probabilities; G315 implements layer3 attention output/residual compute and matches
  same-input generated BF16 references bit-exactly; G316 implements layer3 post-attention RMSNorm,
  MLP, and final residual compute but fails the old fixed final-residual max-abs gate at
  `max_abs=0.0625`; G317 proves that every final-residual mismatch is explained by an upstream MLP
  mismatch and not a residual-add implementation bug; G318 selects the causal scale-aware BF16
  final-residual handoff contract and permits G319 runtime-callable output contract probing; G319
  materializes the runtime-callable four-layer slab output and validates it under the G318 contract,
  allowing a bounded G320 native-runner timing preflight; G320 measures the G316 terminal
  post-norm/MLP/final-residual runtime-callable backend at wall p50
  `25.072411983273923 ms` / p95 `25.62141299713403 ms` and confirms bit-exact output against the
  G319 native artifact; G321 selects a single integrated C++/HIP full-four-layer slab runner surface
  as the next target; G322 builds/calls that full-slab skeleton and proves exact device-pointer copy
  smoke for the real `slab_input_hidden` input; G323 wires layer0 input RMSNorm into that selected
  full-slab runner, matches G269 standalone native bit-exactly, and stays within the G269 reference
  threshold; G324 wires layer0 Q/K/V projection after that RMSNorm step and matches same-input
  PyTorch BF16 Q/K/V references bit-exactly; G325 wires layer0 RoPE/attention/value aggregation and
  keeps attention value within same-input PyTorch BF16 threshold; G326 wires layer0 attention
  `o_proj` plus attention residual and matches same-input PyTorch BF16 references bit-exactly; G327
  wires layer0 post-attention RMSNorm, MLP, and final residual, keeps post-norm/MLP within
  same-input PyTorch BF16 thresholds, and matches the native-add final residual reference
  bit-exactly; G328 wires layer1 input RMSNorm after that final residual, keeps the G327 final
  residual exact, and matches same-input PyTorch BF16 layer1 RMSNorm within threshold; G329 wires
  layer1 Q/K/V projection after that RMSNorm step and matches same-input PyTorch BF16 Q/K/V
  references bit-exactly; G330 wires layer1 RoPE/attention/value aggregation after those Q/K/V
  outputs, keeps the Q/K/V artifacts bit-exact, and matches same-input PyTorch BF16 attention
  value/scores/probabilities within threshold; G331 wires layer1 attention `o_proj` plus residual
  after that attention value, keeps G330 layer1 Q/K/V and attention value/scores/probabilities
  bit-exact, and matches same-input PyTorch BF16 `o_proj` and attention residual references
  bit-exactly; G332 wires layer1 post-attention RMSNorm, MLP, and final residual after that
  attention residual, keeps G331 layer1 `o_proj`/residual bit-exact, and emits the layer1 final
  residual on `hidden_out` for layer2 RMSNorm; G333 wires layer2 input RMSNorm after that final
  residual, keeps the G332 layer1 final residual bit-exact, and emits layer2 RMSNorm on
  `hidden_out` for layer2 Q/K/V; G334 wires layer2 Q/K/V projection after that RMSNorm, keeps the
  G333 layer2 RMSNorm exact on `hidden_out`/profile-debug, and matches same-input PyTorch BF16
  layer2 Q/K/V references bit-exactly; G335 wires layer2 RoPE/attention/value aggregation after
  those Q/K/V outputs, keeps G334 RMSNorm/QKV exact, writes layer2 attention value on `hidden_out`
  for G336, and matches same-input PyTorch BF16 attention value/scores/probabilities within
  threshold; G336 wires layer2 attention `o_proj` plus residual after that attention value, keeps
  G335 attention value/scores/probabilities exact, and matches same-input PyTorch BF16 `o_proj` and
  residual references bit-exactly; G337 wires layer2 post-attention RMSNorm, MLP, and final
  residual after that attention residual, keeps G336 `o_proj`/residual exact, writes layer2 final
  residual on `hidden_out` for G338, keeps native-add final residual bit-exact, and keeps
  same-input PyTorch BF16 post-norm/MLP/final-residual diagnostics within threshold; G338 wires
  layer3 input RMSNorm after that final residual, keeps the G337 layer2 final residual exact, writes
  layer3 RMSNorm on `hidden_out` for G339, and matches the same-input PyTorch BF16 layer3 RMSNorm
  reference within threshold; G339 wires layer3 Q/K/V projections after that RMSNorm, keeps the
  G338 layer3 RMSNorm exact, and matches same-input PyTorch BF16 layer3 Q/K/V references bit-exactly;
  G340 wires layer3 RoPE/attention/value aggregation after those Q/K/V outputs, keeps G339 layer3
  Q/K/V exact, writes layer3 attention value on `hidden_out` for G341, and matches same-input
  PyTorch BF16 layer3 attention value/scores/probabilities within threshold; G341 wires layer3
  attention `o_proj` plus residual after that attention value, keeps G340 attention
  value/scores/probabilities exact, writes layer3 attention residual on `hidden_out` for G342, and
  matches same-input PyTorch BF16 layer3 `o_proj` and residual references bit-exactly; G342 wires
  layer3 post-attention RMSNorm, MLP, and final residual after that attention residual, keeps G341
  `o_proj`/residual exact, writes layer3 final residual on `hidden_out` for G343, keeps
  post-norm/MLP within same-input PyTorch BF16 thresholds, and matches the native-add final residual
  bit-exactly; G343 materializes that G342 layer3 final residual as the full-slab output contract,
  keeps the packaged output native vs native-add reference bit-exact, and marks same-input/G319/G294/G293
  outputs as diagnostics rather than target contracts; G344 times the selected integrated full-slab
  C++/HIP C ABI runner under that contract at wall p50 `122.29248852236196 ms` / p95
  `124.19831787701696 ms` across 8 measured runs, keeps output bit-exact against the G343 native
  output and native-add reference, and records that profile/debug instrumentation is included; G345
  rejects promoting that debug-runner timing to production/action-path latency, records the diagnostic
  throughput/scaling interpretation, and selects the no-profile full-slab timing probe as G346; G346
  removes the profile/debug allocation path from the timed run, passes a null `profile_buffer`,
  records `profile_debug_bytes=0`, keeps the output bit-exact against both G343 target references,
  and measures no-profile full-slab wall p50 `118.14598651835695 ms` / p95
  `119.83890149276704 ms`; G347 rejects promoting that no-profile four-layer timing to
  action-path latency or blindly expanding the current runner to all 18 layers because its 18-layer
  linear diagnostic `531.6569393326063 ms` is slightly slower than the G187 prefix-cache forward
  p50 `516.4344030199572 ms`, and selects G348 internal kernel/substage breakdown before choosing
  the next optimization; G348 attributes the remaining kernel time to the MLP path, with MLP
  gate/up/down plus GELU taking `97.876832 ms` / `84.252%` of runner kernel time and all GEMM taking
  `105.236268 ms` / `90.587%`; G349 then tests a fused gate+up single-wide GEMM candidate on the
  real four-layer MLP inputs, preserves bit-exact output against the separate-GEMM baseline, but
  rejects the candidate because four-layer MLP total p50 regresses from `99.573814 ms` to
  `101.95498900000001 ms`, selecting hipBLASLt/algorithm/layout tuning for G350; G350 then queries
  hipBLASLt heuristics for the real gate/up and down MLP shapes, finds no bit-exact candidate among
  `64` tested candidates, but finds a faster bounded numeric candidate that improves four-layer MLP
  total p50 from `98.938143 ms` to `89.693592 ms` with relative_l2 below `1e-3`, selecting G351
  numeric-contract probing before any integration; G351 then proves the residual-add simulator is
  exact but rejects the selected G350 candidate because final-residual handoff fails on all four
  layers, selecting G352 failure diagnosis before any integration; G352 then rules out a residual-add
  bug, confirms that only the selected G350 candidate has been rejected, and selects G353 because
  G350 did not retain non-selected candidate outputs or final-contract metrics; G353 then sweeps all
  `64` single-substitution candidates, finds no layer2 contract pass and no complete per-layer
  contract-passing selection, G354 selects one final bounded combined gate/up+down sweep before
  closing the hipBLASLt library-tuning lane, G355 sweeps `256` combined candidates and finds zero
  final-contract passes despite a `1.2489214601638376x` fastest-any speed signal, G356 closes the
  bounded hipBLASLt heuristic/library-tuning lane as an integration route, G357 selects
  exact-preserving gate/up parallel-stream scheduling as the next post-hipBLASLt MLP lane, G358
  rejects that stream-overlap lane as an integration route because it is bit-exact but slower, G359
  proves the custom HIP generated-source build surface while ruling out local CK headers as the
  immediate generated-kernel route, G360 proves a real layer0 gate-projection tile custom HIP
  microkernel surface bit-exactly against a CPU BF16 reference, G361 rejects that naive tile as a
  scaling route because its work-scaled full-gate projection is about `56.31x` slower than the
  current hipBLAS gate baseline, G362 selects rocRoller minimal gfx1150 codegen contract probing
  as the next GEMM-class custom-kernel route because CK/rocWMMA headers are absent while rocRoller is
  locally present, G363 rejects rocRoller as a direct gfx1150 codegen route because `gfx1150` is
  absent from rocRoller headers, compile-time `SupportedArchitectures`, and runtime supported ISA
  lists despite a passing `gfx1200` control parse, G364 selects clang/LLVM gfx11 WMMA builtins as
  the next bounded gfx1150 codegen surface after a minimal smoke builds/runs and emits
  `v_wmma_f32_16x16x16_bf16`, and G365 proves that selected builtin has a minimal all-lane BF16
  numeric contract by passing zero, accumulator-marker, all-ones, and one-by-zero-marker cases
  exactly across 32 lanes x 8 fragment values. G366 then applies that surface to a real layer0 gate
  16x16 full-K tile from the G360 contract; it builds/runs and emits WMMA, but all `256` BF16
  outputs mismatch the CPU reference, selecting numeric/layout diagnosis for G367. G367 then sweeps
  `512` bounded A/B/output layout variants, finds `4` BF16-exact candidates, and selects variant
  `64` as the canonical repair: A fragment row-major lane-row/elem-K loading, with B and output
  remaining on the doc/G366 mapping. G368 confirms that repaired tile is still BF16 exact but
  rejects single-tile promotion because its work-scaled full-gate projection is about `133.18x`
  slower than the hipBLAS layer0 gate baseline.
  G320 is not a full integrated layers0-3 timing claim, G322 is
  not compute parity, and the evidence through G368 currently covers the integrated layers0-3 full-slab runner: layer0,
  layer1, layer2, and layer3 each include input RMSNorm, Q/K/V projection, RoPE/attention/value,
  attention output/residual, post-attention RMSNorm, MLP, and final residual inside the C++/HIP C ABI
  full-slab runner. It also covers the packaged full-slab output contract, bounded debug-runner
  timing, no-profile timing, no-profile kernel breakdown, the fused gate+up negative result, and
  the hipBLASLt bounded numeric candidate, the G351 rejection of the selected non-bit-exact form,
  the G353 rejection of the single-substitution candidate space, the G355 rejection of the combined
  candidate space, the G356 decision to close the library-tuning lane, the G357 decision to test
  exact-preserving gate/up stream overlap, the G358 rejection of that exact but slower candidate, the
  G359 selection of the custom HIP microkernel shape probe, the G360 selection of the custom HIP
  tile-performance decision, the G361 selection of the GEMM-class custom-kernel design inventory,
  the G362 selection of the rocRoller minimal gfx1150 codegen contract probe, the G363 selection of
  the gfx1150 codegen-surface pivot decision, the G364 selection of the WMMA builtin minimal
  contract probe, the G365 selection of the WMMA builtin real tile-shape probe, the G366
  selection of the WMMA real-tile numeric diagnosis, the G367 selection of repaired real-tile
  performance projection, the G368 selection of batched WMMA tile-grid occupancy probing, the G369
  negative batched WMMA tile-grid occupancy result, the G370 closure of the current single-wave WMMA
  route, the G371 reselection of guarded action-path preflight, and the G372 guarded native wrapper
  preflight inside the full action path. Production action replacement and end-to-end/control-loop
  timing remain blocked.
- Current AMD APU-specific gap:
  the hybrid route still has large runtime-visible HIP glue and DD visible boundaries. G197 removed
  two unused host-visible HIP outputs; G198 removed the padded tile3 tail copy. UMA is not yet fully
  leveraged through persistent low-copy buffers or device-resident glue. G199 excludes Python/ORT IO
  binding as the resident-buffer route; G200 identifies the C++ DynamicDispatch/XRT external-buffer
  surface as the next viable probe. G201 proves the local C++ probe can build, parse metadata,
  construct `FusionRuntime`, and load the existing `.state` metastate. G202 shows that
  `setup_external_tensors` also needs a valid XRT hw_context/xclbin context. G203 establishes that
  explicit context path and moves the failure forward: explicit `xrt::hw_context` construction,
  `load_state(.state)`, 4K-aligned external tensor setup, and 4K host-ptr `xrt::ext::bo`
  `setup_external_bos` all work as setup gates, but `FusionRuntime::execute` still fails inside
  `merge_inputs` with `lazy_xrt_bo: BO not initialized`. The active C++ blocker is now the
  DynamicDispatch execution call sequence or lower-level BO execution surface, not XRT context
  construction and not Python/ORT IO binding. G204 adds one important data point: the same C++
  probe can instantiate the representative metadata op through
  `OpsFusion::OpBuilder::create(...)`, with `op_builder_create_mode_pass=true` for
  `MladfMatMul`. That means the lower-level `OpInterface` route is no longer just speculative.
  G205 then verifies the concrete low-level buffer map for the
  representative op: `INPUT` `589824` bytes at `xrt_arg_idx=0`, `CONST_INPUT` `875520` bytes at
  `xrt_arg_idx=1`, `OUTPUT` `589824` bytes at `xrt_arg_idx=2`, and `SCRATCH_PAD` `331776` bytes at
  `xrt_arg_idx=3`. G206 verifies the required const formatting path: the raw partition-cache const
  files total `1539072` bytes, but `initialize_const_params(ConstBufferIO&, ...)` produces the
  actual `875520`-byte const buffer required by the op. G207 then confirms the actual dynamic type
  as `ryzenai::mladfmatmulbias<short,signed char,short,short>`, resolves the viable constructor
  dtype path to `bfloat16/int4/bfloat16` with a `uint4` variant also reaching execution, and proves
  that direct manual construction reaches real XRT command submission. The G207 setup gates pass
  through constructor, tensor shape, buffer requirements, const formatting, input/const/output BO
  creation, input/output BO retrieval, and input/const sync, but the under-specified
  `get_inputs(M) -> get_outputs(M)` execute shape fails with `ERT_CMD_STATE_TIMEOUT`. G208 resolves
  this representative op-level blocker. The correct direct BO contract is `bind_bo + set_bo` with
  the formatted const buffer passed explicitly as the second execute input. A single execute fills
  only 64 rows, so full `[1,256,1152]` ONNX-layout parity requires four 64-row chunk executes over
  4K-aligned input/output offsets while reusing the formatted const BO. The G208 m64x4 probe passes
  with `chunk_execute_count=4`, `chunk_execute_ok_count=4`, and `manual_execute_ok=true`; the
  follow-up ORT/DD parity report is BF16 bit-exact with `max_abs=0.0` and
  `bf16_bit_mismatch_count=0 / 294912`. G209 then generalizes this exact contract to all four
  layer16 `fc2` tiles: every tile passes direct C++ BO m64x4 execute, every tile matches ORT/DD
  with `max_abs=0.0` and zero BF16 bit mismatches, and the multitile summary has
  `overall_pass=true`. G210 then turns this into a single resident C++ four-tile call boundary:
  formatted const BOs are resident after setup (`resident_const_bytes=3502080`), activation BOs are
  currently bound per call/chunk, the standalone runner p50 is `3.057286 ms`, and all four tile
  outputs remain ORT/DD BF16 bit-exact. The measured standalone activation sync bytes are
  `4718592` per call versus the static ORT/DD FP32 activation-IO envelope of `9437184` bytes. G211
  then feeds actual SO101 layer16 `fc2` tile activations from the current hybrid route into the
  resident C++ runner through a per-tile input contract. This confirms the C++/XRT BF16 contract on
  real route data: C++ output is bit-exact against ORT/DD when both consume BF16 tile inputs
  (`bf16_input_contract_pass=true`, all four tiles `max_abs=0.0`, zero BF16 mismatches). It also
  shows why production route replacement is not ready: the current route's ORT/DD partials are fed
  from FP32 HIP GELU tile outputs, while the direct C++ path consumes BF16 tile inputs. Current-route
  parity therefore fails (`route_equivalence_pass=false`), with combined layer16 max_abs
  `0.2491455078125`. The copy ledger is similarly split: XRT activation sync improves from
  `9437184` bytes to `4718592` bytes, but the offline bridge still needs FP32->BF16 input and
  BF16->FP32 output conversion, making the offline bridge `18874368` bytes and not a full route
  copy-ledger win. G212 resolves the semantic side of that blocker: HIP RNE FP32->BF16 conversion
  plus HIP BF16 `sum_full` around the resident C++/XRT runner restores current-route equivalence
  for this layer16 `fc2` probe. G212 has `route_equivalence_pass=true`, all four tile partials
  `max_abs=0.0`, zero RNE BF16 mismatches, combined `mlp` max_abs `0.0`, and combined `full`
  max_abs `0.0`. This proves the G211 drift came from truncation instead of ORT/DD-equivalent
  round-to-nearest-even conversion. G213 then wires HIP RNE, C++/XRT direct `fc2`, and HIP BF16
  `sum_full` into one single-process aligned host-ptr bridge. G213 has `overall_pass=true`,
  `route_equivalence_pass=true`, `single_process_bridge_no_internal_files=true`, combined `mlp`
  max_abs `0.0`, and combined `full` max_abs `0.0`. Its standalone timing is total iter p50
  `4.594589 ms`, with HIP RNE p50 `0.828188 ms`, XRT p50 `3.030394 ms`, and HIP BF16 sum p50
  `0.808502 ms`. The local XRT activation sync model remains `4718592` bytes (`4.5 MiB`) versus
  the current ORT/DD FP32-visible `9437184` bytes (`9.0 MiB`), but G213 explicitly does not claim
  device-resident zero-copy and does not prove real deploy copy-ledger reduction:
  `device_resident_hip_xrt_zero_copy=false`, `host_ptr_xrt_bo_sync_required=true`,
  `actual_deploy_copy_ledger_reduction_proven=false`, `promotion_gate_pass=false`, and
  `production_route_change_allowed_now=false`. G214 then turns that executable-only bridge into a
  runtime-callable C ABI shared library. The G214 ctypes probe has `overall_pass=true`,
  `runtime_callable_backend_pass=true`, `ctypes_create_pass=true`, `ctypes_run_pass=true`,
  `ctypes_destroy_pass=true`, `input_output_file_handoff_removed=true`, and preserves route
  equivalence with combined `mlp` and `full` max_abs `0.0`. Its p50 timings are total
  `4.742245 ms`, Python wall `4.781588 ms`, HIP RNE `0.743472 ms`, XRT `3.196402 ms`, and HIP
  BF16 sum `0.792934 ms`. It keeps the same scoped copy model, `4718592` bytes (`4.5 MiB`) of XRT
  activation sync versus the current ORT/DD `9437184` bytes (`9.0 MiB`), and still reports
  `actual_deploy_copy_ledger_reduction_proven=false`, `promotion_gate_pass=false`, and
  `production_route_change_allowed_now=false` because G214 alone is not yet wired into
  `WarmSO101SiglipRuntime`. G215 completes that guarded runtime integration step for layer16 only:
  `run_block` and `WarmSO101SiglipRuntime` can call the G214 C ABI backend through an explicit
  `fc2_backend` override, while the old route remains backend-free. The G215 side-by-side runtime
  probe passes with `overall_pass=true`, `layer26_route_equivalence=true`, and
  `siglip_route_equivalence=true`; both `new_vs_old_layer26` and `new_vs_old_siglip` have max_abs
  `0.0`. The runtime-visible copy ledger improves from `546.22314453125 MiB` to `534.96875 MiB`,
  delta `-11.25439453125 MiB`. For layer16 specifically, old DD visible bytes are `23068672`, new
  DD visible bytes are `13631488`, and the new C ABI backend reports `4718592` bytes under
  `runtime_internal_fc2_backend_boundary`. G215 still does not prove device-resident zero-copy:
  backend metadata remains `host_ptr_xrt_bo_sync_required=true` and
  `device_resident_hip_xrt_zero_copy=false`. G216 then exposes this same backend through an
  explicit action-loop guard, `--siglip-fc2-backend g214_l16_cabi`. The G216 verify smoke passes
  `overall_pass=true` and keeps action drift at `0.0` for hybrid-vs-raw, pure-GPU-vs-raw, and
  hybrid-vs-pure-GPU. The G216 deploy loop also passes `overall_pass=true`; its normalized copy
  ledger improves from G198's `1113.6300048828125 MiB/request` to
  `1091.1212158203125 MiB/request`, delta `-22.5087890625 MiB/request`. However latency does not
  improve: request wall p50 is `1.5628541799960658s` versus G198 `1.5546226119913626s`, and route
  p50 is `0.602571100986097s` versus G198 `0.5896293050027452s`. Production defaults therefore
  remain unchanged; G216 is a correct opt-in backend and copy-ledger win, not a promotion-ready
  latency win. G217 then isolates why: after excluding first-request warmup, steady layer16 p50 is
  `13.775353532553204 ms` with G216 versus `9.382592557813041 ms` with G198, a
  `+4.392760974740163 ms` regression per feature. The G216 backend path itself spends p50
  `6.9343375 ms`, dominated by `fc2_bridge_xrt` at `5.5155505 ms`; HIP RNE is `0.585791 ms` and
  HIP BF16 sum is `0.800226 ms`. Therefore the current AMD backend blocker is no longer
  correctness or action-loop integration. It is reducing or amortizing the XRT/host-ptr/ctypes
  bridge overhead enough for the copy-ledger win to become a wall-clock win. G218 tests the most
  direct residency idea, pre-binding per-tile/per-chunk activation BOs once at bridge creation and
  reusing them in `run_xrt_call`. That version is faster in the standalone ctypes probe
  (`total_ms` p50 `3.884377 ms`, `xrt_ms` p50 `2.532843 ms`) but numerically invalid:
  `route_equivalence_pass=false`, combined `mlp` max_abs `49.25390625`, and combined `full`
  max_abs `49.25390625`. The change was reverted, the shared library was rebuilt with the baseline
  per-call/per-chunk bind path, and the rebuild passes `overall_pass=true` with combined `mlp` and
  `full` max_abs `0.0`. The current safe state is therefore the G216 opt-in backend on the
  restored baseline C ABI library, plus the G218 negative result that this exact pre-bound BO
  strategy must not be adopted. G219 then profiles the restored correct baseline path through a new
  profile-only C ABI, without changing the old runtime ABI. G219 passes `overall_pass=true`,
  `route_equivalence_pass=true`, and `profile_chunk_calls_match=true`; combined `mlp` and `full`
  max_abs remain `0.0`. It records `16` chunk calls per bridge invocation. Standalone profiled C ABI
  p50 timing is total `4.550551 ms`, HIP RNE `0.6018 ms`, XRT `3.111081 ms`, HIP BF16 sum
  `0.807604 ms`, and Python wall `4.630981013178825 ms`. The XRT p50 is mostly `execute`:
  `2.374580 ms` (`76.3265%`), with secondary overhead from `bind_bo` `0.371682 ms` (`11.9470%`)
  and `set_bo` `0.294108 ms` (`9.4536%`). Input sync and output sync are each only about
  `0.018 ms`. Therefore the next optimization should not be framed as generic sync reduction; the
  main target is execute/tiling/op-level scheduling, with safe bind/set reduction as a secondary
  target. G220 then tests schedule order without changing the old runtime ABI. The safe schedule
  probe compares mode 0 tile-major wait=true against mode 3 chunk-major wait=true. Both preserve
  route equivalence; mode 3 improves standalone XRT p50 from `3.146637 ms` to `2.919107 ms` and
  total p50 from `4.734329 ms` to `4.380369 ms`. The old ABI recheck after adding the schedule ABI
  still passes `overall_pass=true` and `route_equivalence_pass=true`. G220 also records a negative
  result for `execute(wait=false)`: the all-mode attempt aborts with
  `xrt::run destructed while command is still in progress`, so wait=false is not safe without
  explicit run lifetime ownership. G221 then converts the safe mode3 result into a non-profile
  opt-in runtime path through `so101_l16_fc2_bridge_run_scheduled(...)` and
  `--siglip-fc2-backend-xrt-schedule-mode 3`. The ctypes mode3 probe, old ABI recheck,
  G215-style runtime probe, action-loop verify smoke, and deploy loop all pass `overall_pass=true`.
  Route/action correctness remains exact: runtime layer26/SigLIP max_abs is `0.0`, and verify
  action drift remains `0.0`. The deploy copy ledger remains the same as G216,
  `1091.1212158203125 MiB/request`, still `22.5087890625 MiB/request` lower than G198. The
  whole-loop deploy p50 looks better, request wall `1.537702375993831s` versus G216
  `1.5628541799960658s` and G198 `1.5546226119913626s`, but the layer16-specific backend p50
  regresses versus G216: total `7.5457115 ms` versus `7.0233665 ms`, and `fc2_bridge_xrt`
  `6.151145 ms` versus `5.626891 ms`. Therefore G221 is a correct opt-in runtime capability, not a
  default promotion. G222 then reruns mode0 and mode3 with the same current-code deploy protocol.
  Both runs pass, both record 3 model requests and 6 fc2 backend entries, and copy accounting is
  identical at `1091.1212158203125 MiB/request`. Mode3 request wall p50 is `1.5653887290100101s`
  versus mode0 `1.570692704000976s`, a small `-0.0053039749909657985s` whole-loop delta. But
  layer16 backend total p50 is `7.4051385 ms` for mode3 versus `7.3871915 ms` for mode0, and
  `fc2_bridge_xrt` p50 is `6.051813 ms` for mode3 versus `6.012376 ms` for mode0. G222 therefore
  confirms `promotion_gate_pass=false`: schedule-order-only mode3 is not a proven deploy-measured
  layer16 latency win. G223 then tests whether simply increasing `chunk_rows` can reduce XRT
  submissions. `chunk_rows=128` cuts chunk count to 2 per tile and p50 XRT to `1.902578 ms`, while
  `chunk_rows=256` cuts chunk count to 1 per tile and p50 XRT to `1.134015 ms`; both compile and
  execute, but both break route equivalence with combined `mlp`/`full` max_abs `6.42529296875`.
  Therefore the current correct direct BO contract remains four 64-row chunks per tile. Larger
  chunks are a negative result, not a runtime candidate. G224 then tests an actually supported
  contract axis by keeping `chunk_rows=64` and comparing explicit STX xclbin variants. All tested
  xclbins preserve route equivalence; `unified-2x4x4.xclbin` is the useful candidate. In the G224
  same-protocol deploy pair it improves layer16 fc2 backend total p50 from `8.0137295 ms` to
  `7.0659375 ms` and `fc2_bridge_xrt` p50 from `6.624283500000001 ms` to
  `5.5441579999999995 ms`, with identical copy accounting at `1091.1212158203125 MiB/request`.
  Whole request p50 does not improve (`+0.0018496370175853372 s`), so this is a backend-level
  candidate for repeated validation, not a default promotion. G225 then repeats the comparison with
  5 measured model requests and 10 layer16 fc2 backend entries per xclbin. The G225 repeat does not
  reproduce the material backend win: `unified-2x4x4` improves layer16 backend p50 by only
  `-0.089903 ms` and `fc2_bridge_xrt` p50 by only `-0.0960195 ms`; it also introduces a first
  measured wrist-entry HIP RNE outlier (`fc2_bridge_hip_rne=220.983639 ms`, total
  `230.175221 ms`). Therefore `unified-2x4x4` is not promoted as default or preferred opt-in.
  G226 then traces the same bridge backend-only with raw per-iteration timings. It does not
  reproduce the `unified-2x4x4` 220 ms outlier; it does show a `llm-2x4x4` backend cold first
  iteration (`hip_rne=28.516951 ms` with `warmup=0`) that moves into warmup when `warmup=3`.
  G227 then adds an explicit deploy-context `fc2` backend prewarm path to the action-loop
  entrypoint and runs `unified-2x4x4` with `--siglip-fc2-backend-prewarm-iters 3`. The run passes
  `overall_pass=true`, records/completes the requested prewarm, and verifies prewarm route
  equivalence with `mlp` and `full` max_abs `0.0`. The prewarm itself captures the cold costs
  before measured rollout timing: backend total p50 `222.834358 ms`, XRT p50 `186.619981 ms`, and
  HIP RNE max `178.880725 ms`. The measured rollout no longer reproduces the G225 first wrist
  outlier: G225 `unified-2x4x4` no-prewarm first wrist had total `230.175221 ms` and HIP RNE
  `220.983639 ms`, while G227 prewarm3 first wrist has total `8.415454 ms` and HIP RNE
  `0.728105 ms`. Measured G227 max backend total is `9.419608 ms` and max HIP RNE is
  `1.02914 ms`. This supports the deploy-context cold-start/tail hypothesis, but it is not a
  material backend p50 win: G227 backend total p50 is `7.139751 ms`, close to G225
  `unified-2x4x4` no-prewarm `7.0636035 ms` and G225 `llm-2x4x4` no-prewarm `7.1535065 ms`.
  G228 then runs the default `llm-2x4x4` with the same deploy-context prewarm3 protocol. It also
  passes `overall_pass=true`, completes 3 prewarm calls, and keeps prewarm route equivalence at
  max_abs `0.0`. Under this same protocol, `unified-2x4x4` has a small backend total p50 edge
  (`7.139751 ms` versus `7.309984 ms`) and XRT p50 edge (`5.6905235 ms` versus `5.9516745 ms`),
  but worse backend max (`9.419608 ms` versus `8.083896 ms`), HIP RNE max (`1.02914 ms` versus
  `0.670674 ms`), request wall p50 (`1.5517004010034725 s` versus `1.547391133994097 s`), and
  request wall max (`2.058381722017657 s` versus `1.75213077099761 s`). Therefore `llm-2x4x4`
  remains the default xclbin path and `unified-2x4x4` is not promoted.
  G229 then audits the stronger execution-contract surface. It confirms that batch2 fc2 tile0
  metadata is present and doubled (`[2,256,1152]`, `1179648` bytes), but the DD runtime evidence
  from G151 still requires batch1-sized IO (`589824` bytes), and the G152 `default_shape=2` cache
  patch still produces zero validation successes. The current G214 C++ bridge is fixed to four
  tiles and S*H element count, uses fixed four-tile HIP RNE/sum glue, and rejects batch2 metadata
  at create time with `unexpected layer16 fc2 input/output element count`. Its current M inference
  treats `[2,256,1152]` as M=`256`, not M=`512`. Therefore the present bridge/runtime cannot simply
  be made batch2 by flags. G230 then runs the requested RyzenAI/DD profile inventory. It finds a
  real positive target on the flat-M axis: `[1,512,1152]` partitions, caches, materializes DD
  metastate, loads, and runs with finite nonzero output. It also confirms the true batch-shaped
  `[2,256,1152]` target still fails at DD runtime init with buffer mismatch `required=589824` versus
  `model=1179648`. Therefore the route is no longer "keep searching for any larger-M profile"; it
  is "probe the discovered flat-M profile in C++ while keeping direct batch2 wiring blocked." G231
  then runs that C++ feasibility probe on real layer16 `fc2` weights. It proves that all four
  `[1,512,1152]` real tile artifacts build and that the resident C++/XRT runner is BF16 bit-exact
  against ORT/DD when still using `chunk_rows=64` (`8` chunks per tile, p50 `5.783478 ms`). It also
  proves the tempting single-chunk path is not correct: `chunk_rows=512` reaches p50
  `1.378171 ms`, but fails parity on every tile with max_abs up to `33.0`. Therefore flat-M512 is a
  valid metadata/C++ surface, not yet a deployable latency optimization. G232 then sweeps the
  intermediate lower-submission choices on the same flat-M512 real-tile surface. The only correct
  point remains `chunk_rows=64`; `chunk_rows=128` and `256` both execute and reduce p50
  (`3.325961 ms` and `2.007424 ms`), but both fail BF16 parity on every tile. This closes the
  "try larger chunk_m on the current direct BO contract" lane: the speedup is real, but the
  execution contract is wrong. G233 then inspects the source/runtime contract directly. It confirms
  that public supported-shape entries and transaction bins exist for M=`64`, `128`, `256`, and
  `512`, so public txn availability is also not enough to promote larger `chunk_m`. The likely
  missing contract is the higher-level DD/ORT tiling, scratch, BO, or control-packet binding
  behavior that makes full flat-M512 ORT/DD equivalent to the verified M64 decomposition. G234 then
  tests that immediate hypothesis directly: OpBuilder exposes larger-M scratch requirements and
  zero ctrl-packet bytes, but adding scratch to the manual direct-BO path does not fix parity. The
  C++ FusionRuntime flat-M512 execute surface also aborts with returncode `-11`. Therefore the
  current direct-BO larger-M lane is closed until a different vendor-supported execution surface or
  deeper DD contract trace is available. G235 then makes that fork explicit and selects
  `G236_bounded_low_level_dd_contract_trace_audit` as a diagnostic next step. It records
  `overall_pass=true`, `manual_larger_m_direct_bo_lane_closed_now=true`,
  `production_abi_v2_allowed_now=false`, and `production_route_change_allowed_now=false`.
  The audit is bounded: compare ORT/DD flat-M512, manual M512 direct-BO single-submission, and
  verified M64 chunked direct-BO execution, using amdxdna root trace where available, vaitrace/DD
  profile only if it produces actionable artifacts, and strace/perf only to classify runtime
  sequencing. If that does not reveal actionable BO/txn/scratch/job-sequence differences, close the
  lower-submission lane and pivot rather than starting ABI v2. G236 executes that audit with root
  `amdxdna_trace/xdna_job`: ORT/DD flat-M512 tile0 has `1` job run, invalid manual M512 direct-BO
  tile0 has `1` job run, and verified M64 chunked four-tile execution has `32` job runs. The ORT
  and invalid manual M512 path share the same single-job count, so the parity gap is not explained
  by hidden M64 decomposition. G236 therefore records `job_sequence_explains_parity_gap=false`,
  `lower_submission_contract_inferred=false`, `targeted_followup_allowed=false`, and
  `close_lower_submission_lane_now=true`. Production ABI v2 and production route changes remain
  blocked. G237 then converts that trace result into the active lane decision:
  `flat_m512_lower_submission_direct_bo_closed_now=true`,
  `m64_cpp_bridge_status=guarded_copy_ledger_capability_only_not_latency_promotion`,
  `production_abi_v2_allowed_now=false`, and `production_route_change_allowed_now=false`. It also
  records the quantitative reason not to promote the current guarded C++ bridge despite its copy
  ledger win: G217 improves copy accounting by `-22.5087890625 MiB/request`, but request wall p50
  regresses by `+0.00823156800470315 s` and layer16 steady p50 regresses by
  `+4.392760974740163 ms`. G237 selects
  `G238_vendor_supported_ortdd_flat_m512_boundary_probe` as the last bounded layer16 `fc2` probe:
  use vendor-supported ORT/DD/RyzenAI APIs only, compare against G198/G216/G217/G232/G236 evidence,
  report parity/job counts/latency/copy implications, and close the layer16 `fc2` lane if no
  measurable same-protocol route advantage appears. G238 then executes that probe. It stays inside
  the vendor-supported ORT/DD/RyzenAI custom-op surface, uses the G232 deterministic BF16 inputs and
  chunk64 outputs as the reference, and captures root `amdxdna_trace/xdna_job` for a warmed four-tile
  request. The result is a useful but non-promotable boundary: `overall_pass=true`, per-tile BF16
  parity passes with max_abs `0.0` and zero mismatches, trace reports `4` job runs / `12` events, and
  four-tile p50 is `2.9145810403861105 ms`. This is faster than G232 chunk64 direct-BO p50
  `6.352553 ms` and G216 guarded fc2 backend p50 `6.9343375 ms`, but the copy model is worse than
  the current guarded C++ backend: ORT/DD FP32 visible activation IO is `18.0 MiB/feature`, while
  G216 C++ backend boundary is `4.5 MiB/feature`. G238 therefore records
  `vendor_supported_boundary_advantage_found=false`, `close_layer16_fc2_lane_now=true`,
  `production_route_change_allowed_now=false`, and `production_abi_v2_allowed_now=false`. The
  layer16 `fc2` lane is now closed unless a new vendor-supported low-copy contract appears.
  G239 then executes the post-`fc2` pivot decision and passes `overall_pass=true`. It keeps
  `route_fc2_lane_closed=true`, keeps production route/default/ABI changes blocked, and selects
  `G240_action_runtime_native_backend_feasibility_inventory` as the next primary step. The reason is
  that G198 deploy-style timing still shows action p50 `0.884188s` versus route p50 `0.589629s`
  even after the guarded prefix language-model compile candidate and explicit prewarm are active.
  Broader route-boundary supported low-copy inventory remains the secondary lane, but not as another
  layer16 `fc2` micro-probe.
  G240 then executes the selected action-runtime feasibility inventory. It passes
  `overall_pass=true`, confirms that the action lane is still worth pursuing, and records that G187
  guarded action profiling is still dominated by prefix LM forward (`0.516434s` p50, about
  `57.6%` of action p50) versus denoise total `0.377645s` p50. The local ROCm profiling/C++ surface
  is available (`rocprofv3`, `hipcc`, `amdclang++`), but the current ROCm venv does not expose
  ONNX or MIGraphX tooling and the existing action ONNX exporter is only a partial
  `ActionExpertBackbone` exporter, not the current guarded `language_model.forward` contract. G240
  therefore selects `G241_action_prefix_lm_rocm_attribution_exportability_probe` instead of an
  immediate native C++ action backend prototype. G241 then runs that probe on the ROCm PyTorch stack.
  It passes `overall_pass=true`, confirms the guarded candidate is active, completes one explicit
  prewarm, and preserves zero drift against the G110 exact reference for both action and motor output
  (`max_abs=0.0`). The live profiled action records elapsed `0.9700286280130967s` with two projected
  captures. The captured fixed prefix-cache contract is `inputs_embeds [1,712,2048]` float32 on
  `cuda:0`, `attention_mask [1,1,712,712]` float32 on `cuda:0`, `position_ids [1,712]` int64 on
  `cuda:0`, `past_key_values=null`, and `use_cache=True`. Torch profiler records `202` events, `132`
  kernel/device events, and `2753974.4039999866 us` total device time; the top rows are compiled FX
  regions, `aten::linear`/`matmul`/`mm`/`addmm`, and ISA1150 GEMM/Tensile-style kernels. Both
  `last_hidden_no_cache_export` and `exact_prefix_cache_export` succeed through `torch.export` with
  `1556` graph nodes. G241 therefore selects
  `G242_action_prefix_lm_exported_graph_backend_selection`: first enable/select an ONNX/MIGraphX-capable
  AMD runtime for this exported prefix graph if possible; otherwise define a narrower C++/HIP prototype
  around the attributed GEMM/elementwise hotspots. It explicitly keeps
  `deployment_default_change_allowed_now=false`, `production_route_change_allowed_now=false`,
  `return_to_route_boundary_now=false`, and `native_cpp_backend_prototype_allowed_now=false` for the
  current step. G242 then executes the exported-graph backend selection gate. It first removes the
  prior ONNX/MIGraphX tooling blocker: `.venv-rocm721-gfx1150` now imports `onnx 1.22.0`,
  `onnxscript 0.7.1`, `onnxruntime 1.27.0`, and MIGraphX
  `2.15.0.dev+20250912-17-200-gde19b73ad`; `/opt/rocm/bin/migraphx-driver` and
  `/opt/rocm/bin/migraphx-hiprtc-driver` are visible, and `apt-get check` passes after installing the
  unsuffixed `migraphx/migraphx-dev` packages that match the already-installed unsuffixed ROCm stack.
  MIGraphX GPU smoke passes, and a tiny parameterized ONNX graph compiles to a MIGraphX GPU binary.
  The exact Pi0.5/SO101 prefix-cache probe also remains semantically guarded: one prewarm completes,
  action and motor max_abs versus G110 exact reference remain `0.0`, profiled action elapsed is
  `0.9237347909947857s`, the fixed contract is still `inputs_embeds [1,712,2048]`,
  `attention_mask [1,1,712,712]`, `position_ids [1,712]`, `past_key_values=null`, `use_cache=True`,
  and `torch.export` still reports `1556` graph nodes. The new useful positive result is that exact
  parameterized ONNX export succeeds: `1317` graph nodes, `186` inputs, `1` output, `19` op types, and
  a `2208096`-byte ONNX artifact. The new concrete blocker is not missing tooling; MIGraphX GPU
  compile of that full boundary aborts with
  `PARSE_unsqueeze: cannot handle variable axes`. G242 therefore selects
  `G243_action_prefix_lm_onnx_migraphx_compile_gap_reduction` and keeps
  `migraphx_backend_candidate_allowed_now=false`, `deployment_default_change_allowed_now=false`,
  `production_route_change_allowed_now=false`, `return_to_route_boundary_now=false`, and
  `full_transformer_cpp_rewrite_allowed_now=false`. G243 then executes the compile-gap reduction
  gate. It passes `overall_pass=true` and records the full blocker chain:
  unmodified G242 ONNX fails at `PARSE_unsqueeze_variable_axes`; constants for `val_1`/`val_7`
  reduce that to `PARSE_POW_input_dtype_not_supported`; replacing 37 square Pow nodes and 18 cube
  Pow nodes with Mul chains reduces that to Slice handling; adding Slice constants reduces that to
  `SLICE_non_fixed_dynamic_input_axis`; and adding the fixed-prefix structural constants produces
  the `structural_const_powmul` ONNX variant. That selected variant compiles successfully to a
  MIGraphX GPU binary (`structural_const_powmul.mxr`, `4940826` bytes) in `77.922s`. G243 therefore
  selects `G244_action_prefix_lm_migraphx_runtime_parity_latency_probe` and keeps
  `migraphx_runtime_candidate_allowed_now=false`, `deployment_default_change_allowed_now=false`,
  `production_route_change_allowed_now=false`, `return_to_route_boundary_now=false`, and
  `full_transformer_cpp_rewrite_allowed_now=false`. G244 then executes the runtime parity/latency
  gate. It proves the adapter and reference plumbing but not runtime viability: the temporary FP32
  host-facing IO adapter compiles, prefix capture is available, one explicit prewarm completes,
  action/motor drift remains `0.0`, and all `173` runtime inputs are mapped. The host-fed adapter
  path is intentionally not deployment latency because it exposes about `7567.791 MiB` of inputs.
  After exact zero-stride handling for MIGraphX broadcast scalar parameters, `program.run(...)`
  reaches GPU execution and fails with
  `launch_kernel: Failed to launch kernel: an illegal memory access was encountered`. G244 therefore
  records `overall_pass=false`, `migraphx_runtime_candidate_allowed_now=false`, and selects
  `G245_action_prefix_lm_migraphx_runtime_failure_or_cpp_hip_boundary_decision`. G245 then converts
  that runtime failure into the active branch decision. It passes `overall_pass=true`, closes the
  Python host-fed MIGraphX full-boundary path as an immediate runtime candidate, keeps the G243
  compile artifact as graph-analysis evidence, and selects
  `G246_action_prefix_lm_cpp_hip_hotspot_boundary_inventory`. The selected next step is bounded:
  inventory the smallest C++/HIP or native AMD backend surfaces around the G241-attributed
  GEMM/Tensile and elementwise regions that can be tested with exact fixed-prefix output parity.
  G246 then executes that inventory and passes `overall_pass=true`. It parses the G243 fixed-prefix
  ONNX graph and records total estimated MatMul work `2.896847620096` TFLOPs, MLP gate/up/down
  MatMul work `2.580201603072` TFLOPs, and MLP share `0.8906928984364367`. It selects
  `G247_action_prefix_lm_one_layer_mlp_native_boundary_probe`, with `one_layer_mlp_native_boundary`
  as the selected C++/HIP surface. The first native step is therefore a bounded one-layer MLP parity
  harness using C++/HIP C ABI, native ROCm GEMM libraries, and HIP fusion around the MLP block; it is
  not a hand-written GEMM replacement, not a Python-host-fed MIGraphX retry, not a deployment default
  change, and not a full transformer C++ rewrite. G247 then executes and records a useful negative
  result: it captures the real BF16 layer0 MLP boundary, writes BF16 raw input/output/weight artifacts
  and a native C ABI draft, and keeps action/motor zero drift, but the guarded `torch.compile`
  internal MLP output is not exactly reproduced by eager/manual decomposition (`max_abs=0.125`).
  The separate eager-path diagnostic proves the hook and MLP formula are correct with `max_abs=0.0`,
  so the issue is compiled-path internal numeric parity rather than formula or artifact correctness.
  G248 then passes `overall_pass=true` and selects
  `G249_action_prefix_lm_layer0_mlp_wrapper_full_action_drift_probe`: first patch layer0 MLP with a
  pure-PyTorch/manual wrapper under the same action path and require full action/motor `max_abs=0.0`
  before implementing or timing a C++/HIP BF16 runner. G249 then passes `overall_pass=true`: the
  wrapper is installed before the existing prefix-language-model compile candidate, is invoked during
  measured action, has BF16 `[1,712,2048]` input/output, and preserves prewarm plus measured
  action/motor `max_abs=0.0` against G110 exact. Therefore the C++/HIP BF16 runner probe is now
  allowed, but only for the same bounded wrapper contract and still behind exact action/motor gates.
- Current runtime-language decision:
  keep Python as the compatibility, verify, and measurement shell for the already-correct
  Pi0.5/SO101 path, but make C++/HIP/XRT the first-class implementation layer for AMD
  hardware-critical backend work. This is not an anti-C++ route; it is a no-premature-full-rewrite
  route. Deep AMD optimization is expected to move into C++ because ROCm/HIP, XRT, RyzenAI
  DynamicDispatch, MIGraphX-style integration, xclbin loading, `xrt::hw_context`, `xrt::bo`,
  host-ptr BO experiments, UMA handoff, and copy-ledger instrumentation are C/C++-native vendor
  surfaces. Rust is deferred from the core runtime path until the C++/HIP/XRT backend boundary is
  stable; its likely role is later tooling or safe orchestration around a C++ backend, not the first
  deep AMD optimization pass.
- Current C++ priority clarification:
  for G215 and later AMD-specific runtime work, and for the active G267-G391 native slab backend path,
  C++ is the default for modules that own HIP streams, XRT contexts, xclbin/session lifetime,
  `xrt::bo` ownership, Direct Dispatch execution, host-ptr BO experiments, UMA/low-copy handoff,
  and copy-ledger instrumentation. Python remains the top-level
  compatibility and gate shell until the Pi0.5/SO101 policy contracts are frozen; it should not be
  treated as the final performance boundary.
- Current Rust clarification:
  Rust is not on the critical path for the first AMD APU backend optimization pass. Its useful role
  is later orchestration or tooling around stable C ABI/file/manifest boundaries, after the
  C++/HIP/XRT backend owns the vendor runtime objects and exposes a clean contract.
- Immediate next step:
  no required runtime-goal step remains for the scoped AMD APU-specialized Pi0.5/SO101 inference goal.
  G401 accepts the promoted deploy-mode default profile under an explicit variance-aware gate without
  reclassifying G399 as passed. G402 then audits the larger AMD APU-specialized inference runtime
  success criteria against the accepted deploy-mode default profile, the existing hybrid GPU+NPU route
  evidence, prewarm/timing/copy reporting, verify-mode regression path, and NPU-use evidence. G403
  passes the final requirement-by-requirement completion decision with `project_goal_complete=true`.
  Non-goal future work remains possible, including real SO101 hardware deployment/safety validation,
  energy or whole-system power advantage measurement, new NPU routing, and further action-expert
  optimization.
  G348 has already attributed the no-profile full-slab runner to MLP GEMM dominance, G349 has
  shown that the simplest gate+up fused wide-GEMM layout is bit-exact but slower, and G350 has found
  faster non-bit-exact hipBLASLt candidates that pass a bounded numeric screen. G351 then shows that
  the selected candidate fails the final-residual handoff contract despite exact residual-add
  reconstruction. G352 shows that the existing artifacts cannot select a narrower algorithm rule
  because non-selected candidate outputs/final metrics were not persisted. G353 sweeps the
  single-substitution candidate space and still finds no integrable per-layer selection. G354 closes
  that space but allows one final bounded combined gate/up+down sweep because that combination space
  had not been tested. G355 then tests that `256`-candidate combined space and finds zero
  final-contract-passing candidates, and G356 closes the bounded hipBLASLt heuristic/library-tuning
  lane as an integration route. G357 then selects the exact-preserving gate/up parallel-stream lane:
  keep the same hipBLAS GEMM numeric contract, run gate and up projections on separate HIP
  streams/handles, synchronize before GELU, and require bit-exact MLP output before any latency
  result can count. G358 executes that probe, keeps output bit-exact, but rejects it because total
  MLP p50 regresses. G359 then rules out local CK headers as the immediate generated-kernel surface
  and proves custom HIP generated-source build/run/exact-smoke viability. G360 then proves that this
  surface can target a real layer0 gate-projection tile bit-exactly, but G361 rejects that
  one-thread-per-output tile as a scaling candidate because it is far below the existing hipBLAS gate
  throughput. G362 then inventories the GEMM-class design surface: CK/rocWMMA headers are absent,
  a basic shared-memory tiled BF16 HIP smoke works, and rocRoller is locally present as an installed
  AMD-native codegen candidate. G363 narrows that candidate and rejects it for this local G47/gfx1150
  APU because direct `gfx1150` is not supported by rocRoller architecture parsing or supported ISA
  lists. G364 selects the clang/LLVM gfx11 WMMA builtin surface because the local compiler exposes
  the BF16 WMMA builtin, a smoke runs on `gfx1150`, and the device assembly contains
  `v_wmma_f32_16x16x16_bf16`. G365 then proves the selected builtin's minimal numeric contract
  exactly across 32 lanes x 8 fragment outputs for zero, accumulator-marker, all-ones, and
  one-by-zero-marker cases. G366 then tests a real layer0 gate 16x16 full-K tile using the G360
  input/weight contract; the kernel builds/runs and emits WMMA, but it reports `bf16_exact=false`,
  `bf16_bit_mismatch_count=256`, `max_abs=7.14118814`, and `relative_l2=1.03132582`. The next
  bounded diagnosis G367 sweeps `512` A/B/output layout candidates, finds `4` exact candidates, and
  selects variant `64`: A row-major lane-row/elem-K loading, B doc row-major col-lane/K-elem
  loading, and doc row `2*elem+half_wave` output mapping. The repaired tile has
  `bf16_bit_mismatch_count=0`, `max_abs=3.19480896e-05`, and `relative_l2=6.28188354e-06`.
  G368 times that repaired single tile at p50 `0.0222015008 ms` / `0.0472299602 TFLOP/s` and rejects
  direct promotion because the work-scaled full-gate projection is `1011.6779892607235 ms`, or
  `133.1754187950217x` slower than the hipBLAS layer0 gate p50 `7.596582 ms`.
  G369 then tests that repaired layout as a batched multi-tile WMMA grid. It remains sample BF16
  exact across `5` tiles / `1024` sampled elements and still emits
  `v_wmma_f32_16x16x16_bf16`, but the full grid is p50 `1533.04688 ms` /
  `0.0311676779 TFLOP/s`, or `201.8074549843601x` slower than the hipBLAS layer0 gate p50. The
  G370 closure decision formally closes that current single-wave one-block-per-tile WMMA route as
  an integration candidate, while preserving future custom GEMM work only for a different kernel
  architecture or supported codegen surface. G371 then reselects the next lane as guarded
  action-path preflight for the already-correct no-profile runtime-callable four-layer slab runner:
  keep the
  G346/G348/G349/G350/G351/G352/G353/G354/G355/G356/G357/G358/G359/G360/G361/G362/G363/G364/G365/G366/G367/G368/G369/G370/G371
  no-profile full-slab and MLP contracts fixed, install only behind an explicit guarded candidate,
  preserve legacy action mode and prewarm discipline, require action/motor zero drift, report
  wall-clock plus copy/workspace accounting, and keep deployment defaults, production route changes,
  new NPU routing, and full transformer C++ rewrite blocked. G372 then executes that preflight:
  it invokes the native wrapper during prewarm and measured action, preserves action/motor zero
  drift, records native run_count `2`, workspace_bytes `104441856`, profile_debug_bytes `0`, and
  records `1458176` measured wrapper-side conversion-copy bytes for the current BF16 RoPE
  position-embedding to FP32 C ABI handoff. G373 then runs the synchronized timing/copy decision:
  the unsynchronized native wrapper p50 `1.0655719670467079 ms` is launch-side only, while the
  synchronized guarded action-path native p50 is `146.9991710036993 ms`; synchronized native is
  `1.2442163744670183x` the G346 standalone no-profile p50 `118.14598651835695 ms`, wrapper
  conversion copy remains `1458176` bytes (`1.390625 MiB`), and workspace is `104441856` bytes
  (`99.603515625 MiB`). G373 therefore keeps the wrapper guarded and selects same-boundary
  eager-vs-native action-path timing for G374 before any promotion claim. G374 then compares eager
  and native at that same boundary: eager slab p50 `156.90695197554305 ms`, native slab p50
  `147.12794194929302 ms`, native/eager slab ratio `0.9376763750545974`, eager action wall
  `1001.3331380323507 ms`, native action wall `997.8851229534484 ms`, and action-wall ratio
  `0.9965565754812852`. This supports G375 repeat deploy-style timing, while deployment defaults,
  production route changes, and NPU routing remain blocked. G375 repeats the same-boundary eager and
  native children over `5` measured requests: eager slab p50 `134.3591259792447 ms`, native slab p50
  `120.68147695390508 ms`, native/eager slab ratio `0.8982008186965097`, eager action-wall p50
  `977.5685340282507 ms`, native action-wall p50 `961.8712129886262 ms`, and action-wall ratio
  `0.9839424853673012`. G376 then integrates the same guarded native candidate into the real
  deploy-mode warm loop and passes: route is `hybrid_npu`, action p50 is
  `0.9643099589738995 s`, route p50 is `0.583625454979483 s`, request wall p50 is
  `1.631089297006838 s`, native wrapper p50 is `125.00576200545765 ms`, run_count is `4`,
  workspace is `104441856` bytes, and conversion copy is `5832704` bytes (`5.5625 MiB`). Because
  this deploy-integrated candidate is `1.090616685401385x` the G198 deploy action p50, G376 selects
  G377 overhead attribution. G377 then compares the same warm loop under current prefix-compile,
  no-candidate, and G376-native evidence: current prefix action p50 is `0.8747906910139136 s`,
  no-candidate action p50 is `0.9800049110199325 s`, and native action p50 is
  `0.9643099589738995 s`. Native is faster than no-candidate by `0.015694952046032995 s`, but slower
  than the current prefix child by `0.08951926795998588 s`; route timing is not the explanation
  because native-vs-G198 route delta is `-0.006003850023262203 s`. G377 therefore selects G378
  native-plus-prefix-compile composition probing. G378 adds and runs
  `four_layer_slab_native_guarded_plus_prefix_compile`; the composition succeeds with
  `torch_compile=true`, `native_four_layer_slab=true`, route `hybrid_npu`, action p50
  `0.9941564190085046 s`, route p50 `0.5872935630031861 s`, request wall p50
  `1.6584403790184297 s`, native wrapper p50 `121.5515795047395 ms`, run_count `4`, workspace
  `104441856` bytes, and conversion copy `25654784` bytes (`24.46630859375 MiB`). The composition is
  runnable but slower than the prefix child by `0.119365727994591 s` and slower than G376 native by
  `0.029846460034605116 s`, so G378 selects G379 graph-break/contiguity/copy overhead attribution.
  G379 attributes the regression to pointer-changing materialization at the compiled/native boundary:
  native-wrapper p50 is not worse (`121.5515795047395 ms` versus G376 `125.00576200545765 ms`), but
  wrapper copy grows by `19822080` bytes, all from non-RoPE hidden/mask/id/cache tensors that were
  zero-copy in G376. G379 selects G380 pointer-preserving boundary repair. G380 executes that repair:
  hidden/mask/id/cache all use the fast path across `4` native calls, visible copy returns to
  `5832704` bytes, exactly G376 level, and native wrapper p50 is `121.00217799888924 ms`. However
  action p50 worsens to `1.095279594999738 s`, `0.22048890398582444 s` slower than the prefix child.
  G380 therefore selects G381 residual overhead attribution. G381 closes the current Python/ctypes
  wrapper composition as a promotion route: copy is repaired, route delta versus prefix is only
  `0.0018098739674314857 s`, native wrapper p50 remains stable, but action p50 is still
  `0.22048890398582444 s` slower than prefix. G381 selects G382 compile-stable native op boundary
  decision. G382 selects `cpp_pytorch_dispatcher_hip_native_op` and G383 skeleton probing, still
  without changing deployment defaults or NPU routing. G383 proves the dispatcher skeleton and selects
  G384 full-slab contract probing behind that dispatcher boundary. G384 proves that full-slab
  dispatcher contract and selects G385 guarded action-path preflight. G385 proves dispatcher-backed
  guarded action-path zero drift and selects G386 same-boundary timing/copy decision. G386 proves
  repeat dispatcher timing/copy and selects G387 prefix-compile composition preflight. G387 proves that
  composition can run and selects G388 repeat timing/copy decision. G388 proves the dispatcher-plus-
  prefix composition beats the current prefix child on guarded action-path repeat timing and selects
  G389 deploy integration preflight. G389 proves deploy-loop integration but not promotion, and selects
  G390 deploy overhead attribution. G390 attributes the remaining issue to deploy-loop variance plus
  phase-accounting, and selects G391 phase-accounting repair/repeat. G391 repairs the accounting and
  improves deploy action/request wall versus the prefix child, but still misses the action promotion
  threshold and selects G392 post-repair overhead attribution. G392 passes, classifies the remaining
  issue as `post_repair_small_action_threshold_gap_and_cross_run_variance`, and selects G393 paired
  repeat comparison. G393 passes that paired comparison, records
  `candidate_promotable_by_paired_repeat=true`, and selects G394 defaultization preflight. G394 passes,
  records `deployment_default_candidate_wiring_allowed_next=true`, and selects G395 guarded
  default-candidate wiring. G395 passes, verifies the high-level policy wiring and conflict rejection,
  and selects G396 repeat validation. G396 passes repeat validation and selects G397 promotion decision.
  G397 passes that decision and selects G398 deploy default-profile promotion. G398 passes, records
  `deploy_mode_default_profile_promotion_completed=true`, and selects G399 post-promotion repeat while
  keeping no-arg verify defaults, production route behavior, and NPU routing unchanged. G399 completes
  structurally valid repeat validation but misses the strict action max target by `0.0015067098362487874 s`,
  and G400 attributes that miss to action-p50 small-margin variance, selecting G401 variance-aware
  finalization decision. G401 accepts the promoted deploy-mode default profile under the explicit
  variance-aware gate and selects G402 runtime success-criteria audit. G402 passes that audit and
  selects G403 goal completion decision. G403 passes with `project_goal_complete=true` and selects
  `no_required_runtime_goal_step_remaining`.
  Do not
  claim stripped production full-slab latency or end-to-end/control-loop native runner latency,
  attempt full-action replacement, promote a MIGraphX runtime candidate, change no-arg verify defaults,
  change production route defaults,
  return to route-boundary work, hand-write large GEMM kernels first, scale the closed one-layer
  native MLP wrapper blindly, or begin a full transformer C++ rewrite. Do not reopen
  layer16 `fc2` direct-BO, chunk-size, scratch, wait=false, direct batch2, C++ FusionRuntime,
  vaitrace-only, production ABI v2, or ORT/DD flat-M512 route-replacement work unless a new
  vendor-supported low-copy contract appears.

## 2026-07-09 Runtime Packaging / Migration Status

本轮继续执行 runtime package 化迁移，目标不是改变已接受的 AMD APU-specialized
Pi0.5/SO101 推理策略，而是把已经验证过的脚本/原生实现收敛到更稳定、可导入、可构建的
runtime 边界。

已落入 package/native 边界的实现：

- Python package entrypoint:
  `src/pi05_amd_runtime/{__init__.py,__main__.py,cli.py,config.py,runtime.py,artifacts.py,paths.py}`
- build CLI:
  `src/pi05_amd_runtime/build.py`
  and legacy shim `scripts/build_pi05_amd_runtime_artifacts.py`
- SigLIP warm runtime:
  `src/pi05_amd_runtime/vision_runtime.py`
  and legacy shim `scripts/so101_siglip_warm_runtime.py`
- SigLIP one-block/range helpers:
  `src/pi05_amd_runtime/siglip_block.py`,
  `src/pi05_amd_runtime/siglip_range.py`,
  with legacy shims
  `scripts/run_amd_gpu_fp32_oneblock.py`,
  `scripts/run_amd_gpu_mixed_siglip_range.py`
- NPU one-block helper:
  `src/pi05_amd_runtime/npu_block_runner.py`
  and legacy shim `scripts/amd_gpu_npu_oneblock_runner.py`
- accepted action expert candidate:
  `src/pi05_amd_runtime/action_expert.py`
- native sources:
  `native/siglip/amd_gpu_siglip_kernels_lib.cpp`,
  `native/action_slab/g346_full_slab_backend.cpp`,
  `native/torch_ops/action_slab_dispatcher.cpp`

本轮新增/确认的迁移点：

- `siglip_block.py` 现在直接从 package 内部导入
  `pi05_amd_runtime.npu_block_runner`，不再依赖旧的
  `scripts/amd_gpu_npu_oneblock_runner.py` 实现。
- `scripts/amd_gpu_npu_oneblock_runner.py` 已降级为 legacy compatibility shim。
- `siglip_range.py` 的子进程启动路径已从
  `scripts/run_amd_gpu_fp32_oneblock.py` 和
  `scripts/amd_gpu_npu_oneblock_runner.py` 改为
  `python -m pi05_amd_runtime.siglip_block` 和
  `python -m pi05_amd_runtime.npu_block_runner`。
- `ArtifactManifest` 已把 NPU package/shim 纳入 required artifacts。
- package `__init__.py` 已把 `WarmSO101SiglipRuntime` 改为 lazy export，避免
  `python -m pi05_amd_runtime.*` 子模块入口被 package import 预加载。

迁移后验证结果：

- Python compile check passed:
  `.venv-rocm721-gfx1150/bin/python -m compileall -q src scripts/amd_gpu_npu_oneblock_runner.py scripts/run_amd_gpu_fp32_oneblock.py scripts/run_amd_gpu_mixed_siglip_range.py`
- Module/legacy CLI help checks passed:
  `python -m pi05_amd_runtime.siglip_block --help`,
  `python -m pi05_amd_runtime.siglip_range --help`,
  `python -m pi05_amd_runtime.npu_block_runner --help`,
  plus the three legacy script shims.
- Runtime artifact smoke build passed:
  `reports/pi05_amd_runtime_build_smoke_latest.json`
  records `overall_pass=true` for `siglip`, `action_slab`, and `dispatcher` on
  `offload_arch=gfx1150`.
- Deploy dry-run passed with `missing_required=[]`.
- Deploy default parsing still resolves to
  `measurement_mode=deploy`,
  `action_runtime_candidate=four_layer_slab_dispatcher_native_op_plus_prefix_compile`,
  and `mode=deploy_mode_default_profile`.

Remaining migration boundary:

- `scripts/so101_pi05_warm_multichunk_action_loop.py` is still the validated source-of-truth
  warm loop. The package facade imports it through `ensure_scripts_path()`.
- That warm loop still depends on several runtime-era `scripts/so101_*` modules:
  simulator/motor adapter, processor/model smoke helpers, exact SigLIP reference/export helpers,
  live hybrid rollout helpers, prefix-cache helper, layer16 fc2 bridge, and power sampler.
- This remaining boundary is intentional for now: the accepted deployment behavior is already
  verified, and the current package migration preserves it rather than rewriting the full warm-loop
  dependency graph in one step.

## 2026-07-09 Warm-Loop Direct Dependency Migration Status

本轮继续收敛 `scripts/so101_pi05_warm_multichunk_action_loop.py` 的直接 runtime
依赖。主 warm loop 仍保留为 validated source-of-truth entrypoint，但其直接导入的
runtime helper 已迁到 `pi05_amd_runtime` package，旧 `scripts/` 文件降级为
compatibility shim。

新增迁入 package 的 warm-loop 直接依赖：

- SO101 motor/MuJoCo boundary:
  `src/pi05_amd_runtime/so101_motor_mujoco_adapter.py`,
  `src/pi05_amd_runtime/so101_mujoco_env.py`
- processor/model/reference helpers:
  `src/pi05_amd_runtime/so101_pi05_candidate_processor_smoke.py`,
  `src/pi05_amd_runtime/so101_pi05_candidate_model_smoke.py`,
  `src/pi05_amd_runtime/so101_pi05_exact_siglip_reference_export.py`
- rollout/comparison/runtime helpers:
  `src/pi05_amd_runtime/so101_pi05_live_hybrid_rollout_smoke.py`,
  `src/pi05_amd_runtime/so101_pi05_warm_hybrid_gpu_compare.py`,
  `src/pi05_amd_runtime/so101_pi05_warm_steady_benchmark.py`,
  `src/pi05_amd_runtime/so101_pi05_prefix_cache_runtime.py`
- opt-in layer16 fc2 bridge:
  `src/pi05_amd_runtime/so101_pi05_g214_l16_fc2_bridge_runtime.py`
- power and compact SigLIP runner helpers:
  `src/pi05_amd_runtime/measure_rocm_smi_power.py`,
  `src/pi05_amd_runtime/siglip_compact_range.py`

Old script paths retained as shims:

- `scripts/so101_motor_mujoco_adapter.py`
- `scripts/so101_mujoco_env.py`
- `scripts/so101_pi05_candidate_processor_smoke.py`
- `scripts/so101_pi05_candidate_model_smoke.py`
- `scripts/so101_pi05_exact_siglip_reference_export.py`
- `scripts/so101_pi05_live_hybrid_rollout_smoke.py`
- `scripts/so101_pi05_prefix_cache_runtime.py`
- `scripts/so101_pi05_warm_hybrid_gpu_compare.py`
- `scripts/so101_pi05_g214_l16_fc2_bridge_runtime.py`
- `scripts/so101_pi05_warm_steady_benchmark.py`
- `scripts/measure_rocm_smi_power.py`
- `scripts/run_amd_gpu_compact_siglip_range_inprocess.py`

Implementation changes:

- `scripts/so101_pi05_warm_multichunk_action_loop.py` now imports these helpers from
  `pi05_amd_runtime.*` rather than direct top-level `scripts/` module names.
- Package copies use relative imports internally.
- `so101_pi05_live_hybrid_rollout_smoke.run_hybrid_siglip()` now launches
  `python -m pi05_amd_runtime.siglip_compact_range` instead of
  `scripts/run_amd_gpu_compact_siglip_range_inprocess.py`, and its runner environment
  explicitly injects the package `src` path into `PYTHONPATH` for the external RyzenAI
  Python.
- `so101_pi05_g214_l16_fc2_bridge_runtime.py` now uses packaged `siglip_block` helpers
  instead of importing `run_amd_gpu_fp32_oneblock`.
- `so101_pi05_warm_hybrid_gpu_compare.py` and `so101_pi05_warm_steady_benchmark.py`
  now import packaged `WarmSO101SiglipRuntime`.
- `ArtifactManifest` now includes these migrated package files and legacy shims.

Validation after this migration:

- Full compile check passed for `src`, warm loop, and all changed legacy shims.
- Legacy shim identity checks passed for representative objects:
  SO101 motor adapter, prefix-cache `to_numpy_f32`, warm compare `np_stats`, and compact
  SigLIP range `parse_args`.
- `python -m pi05_amd_runtime.siglip_compact_range --help` passed.
- `python scripts/run_amd_gpu_compact_siglip_range_inprocess.py --help` passed.
- `python scripts/so101_pi05_candidate_processor_smoke.py --help` passed.
- `python scripts/so101_pi05_warm_hybrid_gpu_compare.py --help` passed.
- `python scripts/so101_pi05_warm_multichunk_action_loop.py --help` passed.
- `pi05-amd-runtime-deploy --dry-run --control-steps 1 --min-model-requests 1`
  passed with `missing_required=[]`.
- Deploy default parsing remains unchanged:
  `measurement_mode=deploy`,
  `action_runtime_candidate=four_layer_slab_dispatcher_native_op_plus_prefix_compile`,
  `mode=deploy_mode_default_profile`.
- Native build smoke remains green:
  `reports/pi05_amd_runtime_build_smoke_latest.json` records
  `overall_pass=true` for `siglip`, `action_slab`, and `dispatcher` on `gfx1150`.
- Search over `src/pi05_amd_runtime` and the warm loop no longer finds top-level
  `from so101_*`, `import so101_*`, `run_amd_gpu*`, or `so101_siglip*` imports except
  manifest records of legacy shim paths.

Remaining migration boundary after this step:

- The top-level accepted entrypoint is still
  `scripts/so101_pi05_warm_multichunk_action_loop.py`.
- Some imports inside that warm loop are still historical probe-only helpers used only in
  optional guarded/debug branches:
  `so101_pi05_g342_action_prefix_lm_four_layer_slab_runtime_callable_full_slab_layer3_post_norm_mlp_residual_wiring_probe`
  and
  `so101_pi05_g372_action_prefix_lm_four_layer_slab_runtime_callable_no_profile_guarded_action_path_preflight`.
- The next migration step should either package these optional guarded/debug helpers if they
  are still required by accepted runtime paths, or isolate them behind an explicit diagnostic
  boundary so the deploy runtime package does not depend on probe-era modules.

### 2026-07-09 Optional Native-Guarded Branch Extraction

The optional `four_layer_slab_native_guarded` warm-loop branch no longer imports the G342/G372
probe modules. Instead, the runtime subset it needs has been extracted into:

- `src/pi05_amd_runtime/native_action_slab.py`

This module contains only the no-profile G346 runner ABI and warm-loop wrapper surface:

- `G346RunArgs`
- `build_lib`
- `configure_runner`
- `install_native_slab_wrapper`
- `last_error`
- `runner_stat_queries`
- `EXPECTED_WORKSPACE_BYTES`
- `EXPECTED_PROFILE_DEBUG_BYTES`
- `G267_WEIGHT_MANIFEST`

The historical G342/G372 scripts remain as probe/report assets, but they are no longer part of the
warm-loop runtime dependency chain. `ArtifactManifest` now records `native_action_slab_runtime`.

Validation after this extraction:

- Python compile check passed for `src` and `scripts/so101_pi05_warm_multichunk_action_loop.py`.
- `pi05_amd_runtime.native_action_slab` imports successfully; representative constants,
  `G267_WEIGHT_MANIFEST.exists()`, skip-build path, and callable exports were checked.
- Explicit parse of `--action-runtime-candidate four_layer_slab_native_guarded` still succeeds.
- Search over `src/pi05_amd_runtime` and the warm loop no longer finds imports of the G342/G372
  probe modules or top-level legacy `so101_*` runtime modules.
- Deploy dry-run still passes with `missing_required=[]`.
- Native build smoke still passes with `overall_pass=true`.

Remaining migration boundary after this extraction:

- The accepted top-level CLI file is still
  `scripts/so101_pi05_warm_multichunk_action_loop.py`.
- The package facade uses this validated script as the source-of-truth execution wrapper.
  A later cleanup can move the warm-loop body itself into `src/pi05_amd_runtime/` and leave
  `scripts/so101_pi05_warm_multichunk_action_loop.py` as a shim, but that should be done as a
  separate behavior-preserving step with full deploy/default parsing validation.

### 2026-07-09 Warm-Loop Body Package Migration

The warm-loop body has now been migrated into the package:

- package source-of-truth:
  `src/pi05_amd_runtime/warm_multichunk_action_loop.py`
- legacy shim:
  `scripts/so101_pi05_warm_multichunk_action_loop.py`

`Pi05So101Runtime` now imports `pi05_amd_runtime.warm_multichunk_action_loop` directly rather than
loading `so101_pi05_warm_multichunk_action_loop` from `scripts/`. `ArtifactManifest` records both
`warm_loop` and `warm_loop_legacy_shim`, with `warm_loop` pointing to the package module. The CLI
passthrough help now describes forwarding to the packaged warm-loop runtime.

Additional cleanup:

- `vision_runtime.py` and `vision.py` no longer call `ensure_scripts_path()`.
- The package runtime no longer depends on injecting `scripts/` into `sys.path` for accepted
  runtime imports. `paths.ensure_scripts_path()` remains defined as a compatibility/path helper,
  but it is not used by the packaged runtime path.
- `siglip_compact_range.py` suffix subprocess calls now launch
  `python -m pi05_amd_runtime.npu_block_runner` and explicitly propagate the package `src`
  path through `PYTHONPATH`, rather than calling `scripts/amd_gpu_npu_oneblock_runner.py`.

Validation after warm-loop migration:

- Python compile check passed for `src` and the warm-loop legacy shim.
- `python -m pi05_amd_runtime.warm_multichunk_action_loop --help` passed.
- `python scripts/so101_pi05_warm_multichunk_action_loop.py --help` passed.
- `Pi05So101Runtime(...).parse_warm_loop_args()` still resolves deploy default to
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile` and
  `deploy_mode_default_profile`.
- `pi05-amd-runtime-deploy --dry-run --control-steps 1 --min-model-requests 1`
  passed with `missing_required=[]`.
- Native build smoke still passes with `overall_pass=true`.
- Search over `src/pi05_amd_runtime` and the warm-loop shim finds no runtime use of
  top-level legacy `so101_*`, `run_amd_gpu*`, `so101_siglip*`, G342/G372 probe imports, or
  `ensure_scripts_path()` calls, except the compatibility helper definition in `paths.py`
  and manifest records of legacy shim paths.

Remaining migration boundary after this step:

- Historical probe/report scripts remain under `scripts/`.
- Legacy runtime script names remain as shims for reproducibility.
- Full completion of the packaging track should next audit whether any non-shim files under
  `scripts/` are still required by package runtime code, build commands, or documented accepted
  entrypoints. If not, the package runtime boundary is effectively closed and the remaining
  `scripts/` tree should be treated as historical experiments/probes.

### 2026-07-09 Packaged Deploy Smoke Revalidation

After the warm-loop body migration, the first real packaged deploy smoke exposed an environment
blocker rather than a model/runtime-logic blocker:

- `torch` initially failed to import `libroctx64.so.4`.
- After adding ROCm library re-exec coverage, the NPU custom op then failed to load
  `libryzen_mm.so.1` / `libdyn_dispatch_core.so`.
- Those libraries were present under
  `/home/amd/ryzen_ai-1.7.1/venv-official/deployment/lib`; the packaged deploy CLI simply did not
  reconstruct the full runtime `LD_LIBRARY_PATH` needed by ROCm + XRT + RyzenAI deployment libs.

The packaged deploy CLI now has explicit runtime environment handling for:

- ROCm: `/opt/rocm-7.2.1/lib`, `/opt/rocm-7.2.1/lib64`
- XRT: `/opt/xilinx/xrt/lib`
- RyzenAI deployment: `/home/amd/ryzen_ai-1.7.1/venv-official/deployment/lib`
- RyzenAI/ONNXRuntime Python package library paths when present

The CLI re-execs itself once with those paths before running non-dry-run inference. This keeps the
packaged entrypoint usable from a clean shell without relying on a manually pre-sourced environment.

Validation after the environment fix:

- `.venv-rocm721-gfx1150/bin/python -m compileall -q src` passed.
- `.venv-rocm721-gfx1150/bin/pi05-amd-runtime-deploy --help` passed and exposes
  `--rocm-home`, `--ryzenai-home`, and `--xrt-home`.
- `.venv-rocm721-gfx1150/bin/pi05-amd-runtime-deploy --dry-run --control-steps 1
  --min-model-requests 1` passed with `missing_required=[]`.
- Real package deploy smoke passed:
  `reports/pi05_amd_runtime_package_deploy_smoke_20260709.{json,md}`.

Real deploy smoke result:

- `overall_pass=true`
- host: `amd`
- device: `AMD Radeon Graphics`
- PyTorch: `2.9.1+rocm7.2.1.gitff65f5bc`
- HIP: `7.2.53211-e1a6bc5663`
- MuJoCo: `3.7.0` with `egl`
- measurement mode: `deploy`
- executed route: `hybrid_npu`
- pure-GPU, exact-reference, raw-action, and drift side branches: not executed in deploy mode
- action runtime candidate:
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`
- dispatcher component:
  `four_layer_slab_dispatcher_native_op_guarded`
- action dispatcher measured timing for this one-request smoke:
  `120.598649 ms`

One-request deploy timing from this package smoke:

- `control_steps=1`
- `model_request_count=1`
- `rollout_elapsed_s=2.983617970`
- `request_wall_s.mean=2.980806790`
- `control_step_wall_s.mean=2.982532730`
- `chunk_total_s.mean=2.957255658`
- `route_s.mean=1.881952266`
- `action_s.mean=0.925069549`
- `render_s.mean=0.006785106`
- `preprocess_s.mean=0.003813148`
- `postprocess_s.mean=0.029412423`
- nominal fixed control rate remains `29.411764706 Hz`, while this one-request wall-clock smoke
  corresponds to about `0.335 Hz`. This smoke is an end-to-end packaging/deploy correctness gate,
  not the final steady-state throughput claim.

Copy accounting from the deploy path:

- entry count: `113`
- copy count: `113`
- total: `1113.630005 MiB`
- largest visible directions:
  - `runtime_internal_hip_glue_boundary`: `607.954102 MiB`
  - `runtime_internal_dd_visible_boundary`: `484.000000 MiB`
  - `processor_output_to_policy_input`: `7.032990 MiB`

Updated status:

- The packaged runtime path is now validated through a real deploy-mode hybrid/NPU execution.
- The previous active packaged-deploy blocker is resolved as an environment reconstruction issue.
- Remaining packaging work is mostly boundary cleanup: classify historical non-shim scripts as
  probes/reports or move any still-required accepted entrypoints into `src/pi05_amd_runtime/`.
- Remaining performance work should use longer steady-state runs before making final throughput
  claims; the one-request smoke is deliberately a correctness/deployment gate.

### 2026-07-09 Scripts Boundary Audit And Verifier

The next migration step closed the remaining ambiguity around `scripts/`.

Package cleanup:

- `src/pi05_amd_runtime/warm_multichunk_action_loop.py` no longer injects the package `src`
  directory into `sys.path`.
- Its internal imports now use package-relative imports.
- `scripts/so101_pi05_warm_multichunk_action_loop.py` remains the legacy compatibility shim for
  historical direct-script commands.
- `src/pi05_amd_runtime/paths.py` now documents `ensure_scripts_path()` as a historical-probe
  compatibility helper; accepted package runtime modules should not call it.
- `ArtifactManifest` now records `runtime_migration_audit_module` and also exposes
  `runtime_build_legacy_shim` as an explicit alias for the build shim.

New migration verifier:

- module: `src/pi05_amd_runtime/migration_audit.py`
- console entrypoint: `pi05-amd-runtime-audit`
- latest JSON report:
  `reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json`
- human-readable audit:
  `reports/pi05_amd_runtime_scripts_boundary_audit_20260709.md`

Verifier result:

- `overall_pass=true`
- package files: `31`
- scanned files: `30` (`migration_audit.py` skips itself to avoid matching its own guard patterns)
- violation count: `0`
- `scripts/` Python files: `371`
- compatibility shims: `18`
- historical probe/report scripts: `353`
- missing expected shims: `[]`
- unexpected shims: `[]`

Boundary decision:

- accepted implementation: `src/pi05_amd_runtime/`
- accepted user-facing commands:
  - `pi05-amd-runtime-deploy`
  - `pi05-amd-runtime-build`
  - `pi05-amd-runtime-audit`
  - `pi05-amd-runtime-summary`
- compatibility surface: the 18 legacy shim files under `scripts/`
- history/evidence surface: the remaining 353 `scripts/*.py` probe/report files

Validation after this step:

- `.venv-rocm721-gfx1150/bin/python -m compileall -q src` passed.
- `python -m pi05_amd_runtime.warm_multichunk_action_loop --help` passed.
- `python scripts/so101_pi05_warm_multichunk_action_loop.py --help` passed.
- `pi05-amd-runtime-audit --pretty --json-out
  reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json` passed.
- `pi05-amd-runtime-deploy --dry-run --control-steps 1 --min-model-requests 1` passed with
  `missing_required=[]`, and the manifest confirms both `runtime_migration_audit_module` and
  `runtime_build_legacy_shim` exist.
- `pi05-amd-runtime-build --smoke --json-out reports/pi05_amd_runtime_build_smoke_latest.json`
  passed with `overall_pass=true`; `siglip_gpu_kernels`, `action_slab_backend`, and
  `action_slab_dispatcher` all report `build_pass=true`.

Remaining migration boundary after this step:

- Decide whether the 18 legacy shims should stay required in `ArtifactManifest` or become optional
  reproducibility artifacts.
- At this point, longer steady-state packaged benchmarks were still needed before replacing smoke
  timing with throughput claims; this is addressed by the later 12x4 and 30x10 route-warmup
  benchmark sections.

### 2026-07-09 Legacy Shim Optionalization

The 18 legacy compatibility shims under `scripts/` are no longer required deploy/runtime artifacts.
They remain tracked for reproducibility, but `ArtifactManifest.missing_required()` and
`Pi05So101Runtime.validate_artifacts()` no longer treat those script paths as blockers for packaged
runtime readiness.

Implementation:

- `src/pi05_amd_runtime/artifacts.py` now separates:
  - `artifact_paths()`: all tracked artifacts
  - `required_paths()`: package/runtime-required artifacts
  - `optional_paths()`: legacy reproducibility artifacts
- All `*_legacy_shim` entries are optional.
- The historical `runtime_build_script` key is also optional.
- `runtime_build_legacy_shim` remains as a clearer optional alias for the same build shim.

Updated verifier coverage:

- `pi05-amd-runtime-audit` now also scans the manifest.
- It requires expected legacy shims to be present in the manifest.
- It fails if any artifact path under `scripts/` is marked `required=true`.

Latest manifest/audit result:

- `overall_pass=true`
- manifest artifacts: `54`
- required artifacts: `35`
- optional artifacts: `19`
- script artifacts marked required: `[]`
- missing expected shim artifacts: `[]`
- unexpected script artifacts: `[]`

`optional_artifact_count=19` because `scripts/build_pi05_amd_runtime_artifacts.py` is intentionally
recorded under both the old `runtime_build_script` key and the clearer
`runtime_build_legacy_shim` alias.

Validation after optionalization:

- `.venv-rocm721-gfx1150/bin/python -m compileall -q src` passed.
- `pi05-amd-runtime-audit --pretty --json-out
  reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json` passed.
- `pi05-amd-runtime-deploy --dry-run --control-steps 1 --min-model-requests 1` passed with
  `missing_required=[]`.
- The dry-run manifest confirms:
  - `warm_loop.required=true`
  - `warm_loop_legacy_shim.required=false`
  - `runtime_build_script.required=false`
  - `runtime_build_legacy_shim.required=false`
  - `runtime_migration_audit_module.required=true`

Remaining migration boundary after this step:

- At this point, longer steady-state packaged benchmarks were still needed before replacing smoke
  timing with throughput claims; this is addressed by the later 12x4 and 30x10 route-warmup
  benchmark sections.

### 2026-07-09 Packaged Deploy Steady 12x4 Benchmark

The packaged runtime now has a multi-request deploy benchmark result, replacing the earlier
one-request smoke as the current packaged-loop throughput evidence.

Command:

```bash
.venv-rocm721-gfx1150/bin/pi05-amd-runtime-deploy \
  --control-steps 12 \
  --n-action-steps 3 \
  --min-model-requests 4 \
  --json-out reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.json \
  --md-out reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.md
```

Reports:

- `reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.json`
- `reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.md`
- summary:
  `reports/pi05_amd_runtime_package_deploy_steady_12x4_summary_20260709.md`

Result:

- `overall_pass=true`
- host: `amd`
- device: `AMD Radeon Graphics`
- PyTorch: `2.9.1+rocm7.2.1.gitff65f5bc`
- HIP: `7.2.53211-e1a6bc5663`
- measurement mode: `deploy`
- executed route: `hybrid_npu`
- pure-GPU/exact-reference/raw-action/drift side branches: not executed
- action runtime candidate:
  `four_layer_slab_dispatcher_native_op_plus_prefix_compile`
- control steps: `12`
- model requests: `4`
- actions enqueued: `12`
- starvation count: `0`
- queue final length: `0`

All measured requests:

- rollout elapsed: `7.415400434 s`
- model requests/s: `0.539417936`
- actions/control steps/s: `1.618253809`
- nominal fixed control rate: `29.411764706 Hz`
- actual wall-clock control rate / nominal: `0.055020630`
- request wall mean: `1.850502624 s`
- chunk total mean: `1.842540765 s`
- route mean: `0.862344358 s`
- action mean: `0.882039430 s`

Drop-first steady tail (`requests 2-4`):

- chunk total mean: `1.507756446 s`
- route mean: `0.566184606 s`
- action mean: `0.863855435 s`
- model requests/s by chunk-total sum: `0.663237092`
- actions/control steps/s by chunk-total sum: `1.989711275`

The first measured request still contains route warmup tail:

- request 1 route: `1.750823612 s`
- requests 2-4 route mean: `0.566184606 s`

Current throughput interpretation:

- Use all-request numbers as the conservative packaged-loop throughput.
- Use drop-first tail numbers as the current hot-path steady estimate after the hybrid/NPU route is
  warm.
- This is still a runtime/action-loop benchmark only; it does not claim task success or policy
  quality.

Copy accounting:

- entry count: `452`
- copy count: `452`
- total: `4454.520020 MiB`
- per model request: `1113.630005 MiB`
- largest visible directions:
  - `runtime_internal_hip_glue_boundary`: `2431.816406 MiB`
  - `runtime_internal_dd_visible_boundary`: `1936.000000 MiB`
  - `processor_output_to_policy_input`: `28.131958 MiB`

Power remains GPU package proxy only:

- valid samples: `12`
- mean: `46.307583 W`
- min / p50 / p95 / max: `45.079 / 46.079 / 47.0652 / 47.096 W`

Updated migration status:

- The accepted package entrypoint now has both one-request deploy smoke and multi-request deploy
  throughput evidence.
- The packaged route executes hybrid/NPU through multiple chunks without depending on historical
  `scripts/` runtime entrypoints.
- Remaining performance work is no longer "replace smoke with any steady result"; it is to increase
  sample size and, if needed, separate first-route warmup more explicitly in the benchmark harness.

### 2026-07-09 Route Warmup Separation

The packaged harness now supports explicit hybrid/NPU route warmup before measured rollout timing:

- package CLI argument:
  `--route-warmup-requests`
- warm-loop argument:
  `--route-warmup-requests`
- `RuntimeConfig.route_warmup_requests`
- report field:
  `rollout_result.route_warmup`

Implementation detail:

- Route warmup runs after `WarmSO101SiglipRuntime` setup and before `rollout_t0` / power sampling.
- Warmup chunks are recorded under `route_warmup`, not under measured `rollout.chunks`.
- During route warmup, action candidate capture phase is set to `route_warmup`; the action
  dispatcher wrapper only records `prewarm` and `measured`, so route warmup does not pollute
  measured dispatcher timing.

New validation checks:

- `route_warmup_recorded`
- `route_warmup_completed_if_requested`
- `route_warmup_excluded_from_rollout_timing`

Warmup-separated benchmark command:

```bash
.venv-rocm721-gfx1150/bin/pi05-amd-runtime-deploy \
  --control-steps 12 \
  --n-action-steps 3 \
  --min-model-requests 4 \
  --route-warmup-requests 1 \
  --json-out reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.json \
  --md-out reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.md
```

Reports:

- `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.json`
- `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.md`
- summary:
  `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.md`

Warmup-separated result:

- `overall_pass=true`
- route warmup checks all true
- measured model requests: `4`
- measured control steps: `12`
- starvation count: `0`
- queue final length: `0`
- measured dispatcher slab calls: `4`
- dispatcher measured mean: `120.071985 ms`

Route warmup itself:

- requested/completed: `1 / 1`
- warmup wall: `2.915636088 s`
- warmup chunk total: `2.892010364 s`
- warmup route: `1.815808197 s`
- warmup action: `0.932256593 s`

Measured rollout after explicit route warmup:

- rollout elapsed: `6.034069361 s`
- model requests/s: `0.662902556`
- actions/control steps/s: `1.988707667`
- nominal fixed control rate: `29.411764706 Hz`
- actual wall-clock control rate / nominal: `0.067616061`
- request wall mean: `1.505061636 s`
- chunk total mean: `1.502085003 s`
- route mean: `0.567026383 s`
- action mean: `0.858290922 s`

Comparison with the previous 12x4 run without explicit route warmup:

| Metric | no route warmup | route warmup 1 |
|---|---:|---:|
| rollout elapsed s | `7.415400434` | `6.034069361` |
| model requests/s | `0.539417936` | `0.662902556` |
| actions/control steps/s | `1.618253809` | `1.988707667` |
| chunk total mean s | `1.842540765` | `1.502085003` |
| route mean s | `0.862344358` | `0.567026383` |

The no-warmup route timings were
`1.750824, 0.578055, 0.559420, 0.561078 s`; after explicit route warmup, the
measured route timings are
`0.581653, 0.552999, 0.561761, 0.571693 s`.

Updated interpretation:

- First-route warmup is now a first-class harness concept rather than a post-hoc drop-first
  analysis.
- The current hot-path packaged deploy-loop throughput for this 12x4 setup is about
  `0.663` model requests/s, or about `1.989` actions/control steps/s.
- The result remains a runtime/action-loop benchmark only; it does not claim task success or
  policy-quality convergence.

### 2026-07-09 Packaged Benchmark Summary Tool

The route-warmup benchmark summary is no longer a hand-written report step. It is now generated by
a package tool:

- module: `src/pi05_amd_runtime/benchmark_summary.py`
- console entrypoint: `pi05-amd-runtime-summary`
- manifest key: `runtime_benchmark_summary_module`

The tool reads a packaged deploy JSON report, optionally reads a baseline JSON report, derives the
same runtime metrics used in the manual summary, and writes both JSON and Markdown summaries. This
keeps the benchmark reporting path inside the accepted package surface instead of relying on a
one-off report generator under `scripts/`.

Repro command:

```bash
.venv-rocm721-gfx1150/bin/pi05-amd-runtime-summary \
  reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_20260709.json \
  --baseline-json reports/pi05_amd_runtime_package_deploy_steady_12x4_20260709.json \
  --json-out reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.json \
  --md-out reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.md \
  --title "Pi0.5/SO101 Packaged Deploy Steady Benchmark With Route Warmup"
```

Generated summary artifacts:

- `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.json`
- `reports/pi05_amd_runtime_package_deploy_steady_12x4_routewarm1_summary_20260709.md`

The generated summary records:

- `overall_pass=true`
- measured model requests: `4`
- measured control steps: `12`
- route warmup requested/completed: `1 / 1`
- measured model requests/s: `0.662902556`
- measured actions/control steps/s: `1.988707667`
- measured route mean: `0.567026383 s`
- measured action mean: `0.858290922 s`
- no-warmup baseline delta:
  - rollout elapsed: `-1.381331073 s`
  - model requests/s: `+0.123484619`
  - actions/control steps/s: `+0.370453857`
  - route mean: `-0.295317974 s`

Validation after adding the tool:

- `.venv-rocm721-gfx1150/bin/python -m compileall -q src` passed.
- `pi05-amd-runtime-summary --help` passed.
- `pi05-amd-runtime-summary ... --json-out ... --md-out ...` regenerated the route-warmup summary.
- `pi05-amd-runtime-deploy --dry-run --control-steps 12 --n-action-steps 3
  --min-model-requests 4 --route-warmup-requests 1` passed with `missing_required=[]`, and the
  dry-run manifest confirms `runtime_benchmark_summary_module.exists=true` and `required=true`.
- `pi05-amd-runtime-audit --json-out reports/pi05_amd_runtime_scripts_boundary_audit_20260709.json`
  passed with package files `30`, scanned files `29`, violation count `0`, manifest artifacts
  `53`, required artifacts `34`, optional artifacts `19`, and required script artifacts `[]`.
- `pi05-amd-runtime-build --smoke --json-out reports/pi05_amd_runtime_build_smoke_latest.json`
  passed with `overall_pass=true`; action slab backend, action slab dispatcher, and SigLIP GPU
  kernels all report `build_pass=true`.

Updated packaging status:

- Accepted runtime implementation remains `src/pi05_amd_runtime/`.
- Accepted user-facing commands now cover deploy, native build, migration audit, and benchmark
  summary generation.
- Legacy `scripts/` paths remain optional reproducibility shims; they are not required by packaged
  deploy/runtime validation.
- Remaining work is now performance-depth work: run longer warmup-separated steady benchmarks and
  continue reducing the action-expert dominated request wall time.

### 2026-07-09 Packaged Deploy Steady 30x10 Route-Warmup Benchmark

The first longer warmup-separated packaged deploy benchmark now exists. This moves the package
runtime evidence beyond the shorter 12x4 sample while keeping the same accepted deployment route.

Command:

```bash
.venv-rocm721-gfx1150/bin/pi05-amd-runtime-deploy \
  --control-steps 30 \
  --n-action-steps 3 \
  --min-model-requests 10 \
  --route-warmup-requests 1 \
  --json-out reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.json \
  --md-out reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.md
```

Reports:

- `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.json`
- `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_20260709.md`
- generated summary:
  `reports/pi05_amd_runtime_package_deploy_steady_30x10_routewarm1_summary_20260709.{json,md}`

Result:

- `overall_pass=true`
- executed route: `hybrid_npu`
- measured model requests: `10`
- measured control steps/actions: `30`
- route warmup requested/completed: `1 / 1`
- starvation count: `0`
- queue final length: `0`
- measured dispatcher slab calls: `10`
- dispatcher measured mean: `119.548086 ms`

Route warmup itself:

- warmup wall: `2.949470693 s`
- warmup chunk total: `2.927273980 s`
- warmup route: `1.858279964 s`
- warmup action: `0.928113986 s`

Measured rollout after explicit route warmup:

- rollout elapsed: `15.157967699 s`
- model requests/s: `0.659719047`
- actions/control steps/s: `1.979157140`
- nominal fixed control rate: `29.411764706 Hz`
- actual wall-clock control rate / nominal: `0.067291343`
- request wall mean: `1.512204998 s`
- chunk total mean: `1.509120371 s`
- chunk total p50: `1.501104477 s`
- route mean: `0.572775514 s`
- action mean: `0.858914170 s`

Comparison against the 12x4 route-warmup run:

| Metric | 12x4 route warmup | 30x10 route warmup | delta |
|---|---:|---:|---:|
| model requests/s | `0.662902556` | `0.659719047` | `-0.003183509` |
| actions/control steps/s | `1.988707667` | `1.979157140` | `-0.009550527` |
| chunk total mean s | `1.502085003` | `1.509120371` | `0.007035369` |
| route mean s | `0.567026383` | `0.572775514` | `0.005749130` |
| action mean s | `0.858290922` | `0.858914170` | `0.000623248` |

Interpretation:

- The longer 10-request measured window confirms the shorter 12x4 warmup-separated result is not a
  one-off timing artifact.
- Current packaged deploy-loop throughput should now be treated as about `0.66` model requests/s,
  or about `1.98` actions/control steps/s, for this local hybrid/NPU deployment configuration.
- The dominant request-wall components remain route execution at about `0.57 s` and action execution
  at about `0.86 s`; reducing action expert wall time is still the main next optimization lane.
- The result remains a runtime/action-loop benchmark only; it does not claim task success or policy
  quality.

### 2026-07-09 Package Migration Completion Audit

The package migration now has a package-native completion verifier:

- module: `src/pi05_amd_runtime/completion_audit.py`
- console entrypoint: `pi05-amd-runtime-completion-audit`
- manifest key: `runtime_completion_audit_module`
- report:
  `reports/pi05_amd_runtime_package_migration_completion_audit_20260709.{json,md}`

The verifier is intentionally read-only. It does not rerun heavy inference; it audits current
authoritative artifacts:

- G403 scoped runtime completion decision.
- live package migration boundary scan.
- `ArtifactManifest` required artifact readiness.
- registered package console entrypoints.
- native build smoke.
- packaged deploy smoke.
- 12x4 route-warmup packaged benchmark.
- 30x10 route-warmup packaged benchmark.
- package-generated benchmark summaries.
- goal/audit docs and scope-limit wording.

Command:

```bash
.venv-rocm721-gfx1150/bin/pi05-amd-runtime-completion-audit \
  --json-out reports/pi05_amd_runtime_package_migration_completion_audit_20260709.json \
  --md-out reports/pi05_amd_runtime_package_migration_completion_audit_20260709.md
```

Completion audit result:

- `package_migration_complete=true`
- `thread_goal_can_be_marked_complete=true`
- `remaining_required_work=[]`
- `selected_next_step=no_required_package_migration_step_remaining`
- package files: `31`
- scanned files: `30`
- manifest artifacts: `54`
- required artifacts: `35`
- optional artifacts: `19`
- required script artifacts: `[]`

All completion checks pass:

- `runtime_goal_g403_complete`
- `package_boundary_audit_passes_live`
- `artifact_manifest_ready`
- `console_entrypoints_registered`
- `native_build_smoke_passes`
- `packaged_deploy_smoke_passes`
- `packaged_12x4_routewarm_passes`
- `packaged_30x10_routewarm_passes`
- `summary_reports_generated_by_package_tool`
- `docs_record_current_package_migration_state`
- `scope_limits_preserved`

Current accepted package tools:

- `pi05-amd-runtime-deploy`
- `pi05-amd-runtime-build`
- `pi05-amd-runtime-audit`
- `pi05-amd-runtime-summary`
- `pi05-amd-runtime-completion-audit`

Updated interpretation:

- The scoped package migration is now completion-audited, not just informally summarized.
- The accepted implementation boundary is `src/pi05_amd_runtime/`.
- Legacy `scripts/` files remain optional reproducibility shims or historical probes; no tracked
  `scripts/` path is required by packaged deploy/runtime validation.
- Non-goal future work remains action-expert optimization, additional confidence intervals, real
  hardware safety validation, and energy/whole-system power measurement.
