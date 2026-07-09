# SO101 Warm Multi-Chunk Hybrid/NPU Action Loop (deploy)

Generated: `2026-07-09T01:16:24.595267+00:00` on `amd`

## Result

- g95_baseline_pass: `True`
- selected_candidate_matches_g95: `True`
- model_weights_present: `True`
- g110_reference_artifacts_present: `True`
- gpu_basic_matmul_ok: `True`
- adapter_selftest_ok: `True`
- all_keys_loaded: `True`
- warm_runtime_initialized: `True`
- dd_sessions_preloaded: `True`
- linear_weights_cached: `True`
- closed_loop_completed: `True`
- multi_chunk_requests_completed: `True`
- no_queue_starvation: `True`
- action_values_finite: `True`
- final_images_nonblank: `True`
- measurement_mode_recorded: `True`
- hybrid_npu_executed_route: `True`
- verify_pure_gpu_baseline_present_if_verify: `True`
- deploy_no_pure_gpu_route_if_deploy: `True`
- deploy_no_exact_reference_if_deploy: `True`
- deploy_no_action_drift_side_branches_if_deploy: `True`
- deploy_projected_capture_disabled_if_deploy: `True`
- deploy_copy_accounting_present_if_deploy: `True`
- action_runtime_mode_recorded: `True`
- action_runtime_candidate_recorded: `True`
- action_native_slab_candidate_applied_if_requested: `True`
- action_native_slab_runner_stats_present_if_requested: `True`
- action_native_slab_workspace_matches_if_requested: `True`
- action_native_slab_copy_accounting_present_if_requested: `True`
- action_native_slab_timing_present_if_requested: `True`
- action_dispatcher_slab_candidate_applied_if_requested: `True`
- action_dispatcher_slab_timing_present_if_requested: `True`
- action_dispatcher_slab_copy_accounting_present_if_requested: `True`
- siglip_fc2_backend_mode_recorded: `True`
- siglip_fc2_backend_default_disabled_unless_requested: `True`
- siglip_fc2_backend_layer16_enabled_if_requested: `True`
- siglip_fc2_backend_runtime_entries_present_if_requested: `True`
- siglip_fc2_backend_copy_entries_present_if_requested: `True`
- siglip_fc2_backend_copy_entries_absent_if_disabled: `True`
- action_runtime_prewarm_recorded: `True`
- action_runtime_prewarm_completed_if_requested: `True`
- siglip_fc2_backend_prewarm_recorded: `True`
- siglip_fc2_backend_prewarm_completed_if_requested: `True`
- siglip_fc2_backend_prewarm_route_equivalence_if_requested: `True`
- legacy_action_patch_applied_if_requested: `True`
- deploy_default_candidate_policy_recorded: `True`
- deploy_default_candidate_policy_resolution_recorded: `True`
- deploy_default_candidate_policy_applied_if_requested: `True`
- deploy_default_profile_auto_applied_if_selected: `True`
- deploy_default_candidate_policy_preserves_route_if_requested: `True`
- deploy_default_profile_preserves_route_if_selected: `True`
- deploy_default_candidate_policy_no_side_branches_if_requested: `True`
- deploy_default_profile_no_side_branches_if_selected: `True`
- verify_hybrid_action_vs_raw_zero_if_verify: `True`
- verify_pure_gpu_action_vs_raw_zero_if_verify: `True`
- chunk_timing_summary_present: `True`
- power_samples_valid: `True`
- power_scope_is_gpu_package_proxy: `True`
- quality_not_claimed: `True`
- overall_pass: `True`

## Action Runtime

- cache keyword mode: `legacy`
- temporary patch applied: `True`
- patched layer count: `36`
- runtime candidate: `{'candidate': 'four_layer_slab_dispatcher_native_op_plus_prefix_compile', 'applied': True, 'target': 'policy.model.paligemma_with_expert.paligemma.model.language_model.forward with torch.ops.so101_pi05_g384.four_layer_slab for layers[0:4]', 'torch_compile': True, 'compile_kwargs': {'backend': 'inductor', 'mode': 'reduce-overhead', 'fullgraph': False}, 'dynamic': False, 'compile_setup_s': 0.29109375999541953, 'setup_s': 4.309925723995548, 'native_four_layer_slab': True, 'dispatcher_native_op': True, 'dispatcher_component': 'four_layer_slab_dispatcher_native_op_guarded', 'dispatcher_source': {'path': '/home/amd/roofline/native/torch_ops/action_slab_dispatcher.cpp', 'template': '/home/amd/roofline/native/torch_ops/action_slab_dispatcher.cpp', 'exists': True, 'bytes': 8651, 'runner_lib': '/home/amd/roofline/build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so', 'weight_manifest': '/home/amd/roofline/reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json', 'contains_torch_library': True, 'contains_cuda_impl': True, 'contains_meta_impl': True, 'contains_dlopen': True}, 'dispatcher_build': {'component': 'action_slab_dispatcher', 'source': '/home/amd/roofline/native/torch_ops/action_slab_dispatcher.cpp', 'source_summary': {'path': '/home/amd/roofline/native/torch_ops/action_slab_dispatcher.cpp', 'template': '/home/amd/roofline/native/torch_ops/action_slab_dispatcher.cpp', 'exists': True, 'bytes': 8651, 'runner_lib': '/home/amd/roofline/build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so', 'weight_manifest': '/home/amd/roofline/reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json', 'contains_torch_library': True, 'contains_cuda_impl': True, 'contains_meta_impl': True, 'contains_dlopen': True}, 'build_dir': '/home/amd/roofline/build/g389_dispatcher_native_op_prefix_compile_deploy_integration_preflight', 'extension_name': 'so101_pi05_g389_dispatcher_full_slab_reuse_g384_ext', 'elapsed_s': 3.998484735027887, 'loaded': '/home/amd/roofline/build/g389_dispatcher_native_op_prefix_compile_deploy_integration_preflight/so101_pi05_g389_dispatcher_full_slab_reuse_g384_ext.so', 'error': None, 'build_pass': True}, 'composition_order': 'install_dispatcher_slab_wrapper_then_compile_language_model_forward', 'deployment_default_change_allowed_now': False, 'production_route_change_allowed_now': False, 'npu_route_allowed_now': False, 'dispatcher_wrapper': {'capture': {'phase': 'restored', 'prewarm_dispatcher_slab_call_count': 1, 'measured_dispatcher_slab_call_count': 1, 'prewarm_identity_call_count_by_layer': {'1': 1, '2': 1, '3': 1}, 'measured_identity_call_count_by_layer': {'1': 1, '2': 1, '3': 1}, 'prewarm_dispatcher_run_records': [{'wall_ms': 284.3568780226633, 'output': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'estimated_conversion_copy_bytes': 1458176}], 'measured_dispatcher_run_records': [{'wall_ms': 120.59864902403206, 'output': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'estimated_conversion_copy_bytes': 1458176}], 'prewarm_conversion_records': [[{'name': 'hidden_bf16', 'before': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 2048], 'target_dtype': 'torch.bfloat16', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'attention_mask_f32', 'before': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 1, 712, 712], 'target_dtype': 'torch.float32', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_ids_i64', 'before': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'cache_position_i64', 'before': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings0_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings1_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}]], 'measured_conversion_records': [[{'name': 'hidden_bf16', 'before': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 2048], 'target_dtype': 'torch.bfloat16', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'attention_mask_f32', 'before': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 1, 712, 712], 'target_dtype': 'torch.float32', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_ids_i64', 'before': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'cache_position_i64', 'before': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings0_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings1_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}]], 'prewarm_estimated_conversion_copy_bytes': 1458176, 'measured_estimated_conversion_copy_bytes': 1458176, 'original_forward_types': ['builtins.method', 'builtins.method', 'builtins.method', 'builtins.method'], 'patch_order': 'apply legacy action cache mode, install dispatcher-backed layer0 four-layer slab wrapper and layers1-3 identity, then run guarded prewarm/measured action without deployment default change', 'dispatcher_candidate': 'four_layer_slab_dispatcher_native_op_guarded', 'prewarm_dispatcher_input_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'prewarm_dispatcher_output_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'prewarm_identity_input_meta_by_layer': {'1': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '2': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '3': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}}, 'measured_dispatcher_input_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'measured_dispatcher_output_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'measured_identity_input_meta_by_layer': {'1': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '2': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '3': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}}}, 'timing_ms': {'prewarm': {'count': 1, 'min': 284.3568780226633, 'mean': 284.3568780226633, 'p50': 284.3568780226633, 'p95': 284.3568780226633, 'max': 284.3568780226633}, 'measured': {'count': 1, 'min': 120.59864902403206, 'mean': 120.59864902403206, 'p50': 120.59864902403206, 'p95': 120.59864902403206, 'max': 120.59864902403206}}, 'copy_accounting': {'prewarm_estimated_conversion_copy_bytes': 1458176, 'measured_conversion_copy_bytes': 1458176, 'measured_conversion_copy_mib': 1.390625}, 'measured_dispatcher_slab_call_count': 1, 'measured_identity_call_count_by_layer': {'1': 1, '2': 1, '3': 1}}, 'native_wrapper': {'capture': {'phase': 'restored', 'prewarm_dispatcher_slab_call_count': 1, 'measured_dispatcher_slab_call_count': 1, 'prewarm_identity_call_count_by_layer': {'1': 1, '2': 1, '3': 1}, 'measured_identity_call_count_by_layer': {'1': 1, '2': 1, '3': 1}, 'prewarm_dispatcher_run_records': [{'wall_ms': 284.3568780226633, 'output': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'estimated_conversion_copy_bytes': 1458176}], 'measured_dispatcher_run_records': [{'wall_ms': 120.59864902403206, 'output': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'estimated_conversion_copy_bytes': 1458176}], 'prewarm_conversion_records': [[{'name': 'hidden_bf16', 'before': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 2048], 'target_dtype': 'torch.bfloat16', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'attention_mask_f32', 'before': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 1, 712, 712], 'target_dtype': 'torch.float32', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_ids_i64', 'before': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'cache_position_i64', 'before': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings0_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings1_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}]], 'measured_conversion_records': [[{'name': 'hidden_bf16', 'before': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 2048], 'target_dtype': 'torch.bfloat16', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'attention_mask_f32', 'before': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 1, 712, 712], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 1, 712, 712], 'target_dtype': 'torch.float32', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_ids_i64', 'before': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'cache_position_i64', 'before': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [712], 'dtype': 'torch.int64', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [712], 'target_dtype': 'torch.int64', 'dtype_changed': False, 'contiguous_repair': False, 'estimated_copy_bytes': 0, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings0_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}, {'name': 'position_embeddings1_f32', 'before': {'shape': [1, 712, 256], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'after': {'shape': [1, 712, 256], 'dtype': 'torch.float32', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'target_shape': [1, 712, 256], 'target_dtype': 'torch.float32', 'dtype_changed': True, 'contiguous_repair': False, 'estimated_copy_bytes': 729088, 'copy_accounting_method': 'dtype/contiguity estimate without Python pointer inspection'}]], 'prewarm_estimated_conversion_copy_bytes': 1458176, 'measured_estimated_conversion_copy_bytes': 1458176, 'original_forward_types': ['builtins.method', 'builtins.method', 'builtins.method', 'builtins.method'], 'patch_order': 'apply legacy action cache mode, install dispatcher-backed layer0 four-layer slab wrapper and layers1-3 identity, then run guarded prewarm/measured action without deployment default change', 'dispatcher_candidate': 'four_layer_slab_dispatcher_native_op_guarded', 'prewarm_dispatcher_input_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'prewarm_dispatcher_output_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'prewarm_identity_input_meta_by_layer': {'1': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '2': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '3': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}}, 'measured_dispatcher_input_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'measured_dispatcher_output_meta': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, 'measured_identity_input_meta_by_layer': {'1': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '2': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}, '3': {'shape': [1, 712, 2048], 'dtype': 'torch.bfloat16', 'device': 'cuda:0', 'is_contiguous': True, 'requires_grad': False}}}, 'timing_ms': {'prewarm': {'count': 1, 'min': 284.3568780226633, 'mean': 284.3568780226633, 'p50': 284.3568780226633, 'p95': 284.3568780226633, 'max': 284.3568780226633}, 'measured': {'count': 1, 'min': 120.59864902403206, 'mean': 120.59864902403206, 'p50': 120.59864902403206, 'p95': 120.59864902403206, 'max': 120.59864902403206}}, 'copy_accounting': {'prewarm_estimated_conversion_copy_bytes': 1458176, 'measured_conversion_copy_bytes': 1458176, 'measured_conversion_copy_mib': 1.390625}, 'measured_dispatcher_slab_call_count': 1, 'measured_identity_call_count_by_layer': {'1': 1, '2': 1, '3': 1}}, 'native_runner': {}, 'native_component': {'dispatcher_native_op': True, 'dispatcher_component': 'four_layer_slab_dispatcher_native_op_guarded'}, 'restore_order': 'restore_compiled_forward_then_dispatcher_slab_wrapper'}`
- prewarm: `{'requested': 1, 'completed': 1, 'enabled': True, 'excluded_from_rollout_timing': True, 'candidate_capture_phase_set_count': 1, 'action_elapsed_s': [3.06390556396218], 'wall_s': 3.308669682999607, 'action_elapsed_summary_s': {'count': 1, 'min': 3.06390556396218, 'mean': 3.06390556396218, 'p50': 3.06390556396218, 'p95': 3.06390556396218, 'max': 3.06390556396218}}`
- deploy default candidate policy: `{'policy': 'off', 'applied': True, 'required': {'measurement_mode': 'deploy', 'action_cache_keyword_mode': 'legacy', 'action_runtime_candidate': 'four_layer_slab_dispatcher_native_op_plus_prefix_compile', 'action_runtime_prewarm_requests': 1}, 'explicit_fields': {'measurement_mode': 'deploy'}, 'policy_option_present': False, 'conflicts': {}, 'mode': 'deploy_mode_default_profile', 'explicit_low_level_fields': {}}`

## Warm Runtime

- init wall ms: `1959.2340710223652`
- DD session wall ms: `1205.535161017906`
- cached linear entries: `150`
- fc2 backend layers: `[]`
- fc2 backend: `{'mode': 'none', 'enabled': False, 'layers': [], 'production_default': True}`
- fc2 backend prewarm: `{'requested': 0, 'completed': 0, 'enabled': False, 'route_npz': 'reports/pi05_g211_so101_l16_fc2_route_probe_20260707.npz', 'entries': [], 'timing_summary_ms': {}, 'comparison': {}}`

## Multi-Chunk Loop

- measurement mode: `deploy`
- executed route: `hybrid_npu`
- baseline route: `None`
- control steps: `1`
- model requests: `1`
- rollout elapsed s: `2.983617969963234`
- starvation count: `0`
- adapter input outside total: `0`
- env saturation total: `0`

## Chunk Timing Summary

- render_s: `{'count': 1, 'min': 0.006785106030292809, 'mean': 0.006785106030292809, 'p50': 0.006785106030292809, 'p95': 0.006785106030292809, 'max': 0.006785106030292809}`
- preprocess_s: `{'count': 1, 'min': 0.003813148010522127, 'mean': 0.003813148010522127, 'p50': 0.003813148010522127, 'p95': 0.003813148010522127, 'max': 0.003813148010522127}`
- layer1_extract_s: `{'count': 1, 'min': 0.09168798296013847, 'mean': 0.09168798296013847, 'p50': 0.09168798296013847, 'p95': 0.09168798296013847, 'max': 0.09168798296013847}`
- route_s: `{'count': 1, 'min': 1.8819522659759969, 'mean': 1.8819522659759969, 'p50': 1.8819522659759969, 'p95': 1.8819522659759969, 'max': 1.8819522659759969}`
- hybrid_route_s: `{'count': 1, 'min': 1.8819522659759969, 'mean': 1.8819522659759969, 'p50': 1.8819522659759969, 'p95': 1.8819522659759969, 'max': 1.8819522659759969}`
- projector_s: `{'count': 1, 'min': 0.00516689196228981, 'mean': 0.00516689196228981, 'p50': 0.00516689196228981, 'p95': 0.00516689196228981, 'max': 0.00516689196228981}`
- action_s: `{'count': 1, 'min': 0.9250695490045473, 'mean': 0.9250695490045473, 'p50': 0.9250695490045473, 'p95': 0.9250695490045473, 'max': 0.9250695490045473}`
- hybrid_action_s: `{'count': 1, 'min': 0.9250695490045473, 'mean': 0.9250695490045473, 'p50': 0.9250695490045473, 'p95': 0.9250695490045473, 'max': 0.9250695490045473}`
- postprocess_s: `{'count': 1, 'min': 0.029412423027679324, 'mean': 0.029412423027679324, 'p50': 0.029412423027679324, 'p95': 0.029412423027679324, 'max': 0.029412423027679324}`
- chunk_total_s: `{'count': 1, 'min': 2.9572556579951197, 'mean': 2.9572556579951197, 'p50': 2.9572556579951197, 'p95': 2.9572556579951197, 'max': 2.9572556579951197}`

## Side Branch Summary

- exact_action_executed: `{'count_true': 0, 'any_true': False}`
- exact_reference_executed: `{'count_true': 0, 'any_true': False}`
- projected_token_capture_executed: `{'count_true': 0, 'any_true': False}`
- pure_gpu_action_executed: `{'count_true': 0, 'any_true': False}`
- pure_gpu_route_executed: `{'count_true': 0, 'any_true': False}`
- raw_action_executed: `{'count_true': 0, 'any_true': False}`

## Copy Accounting

- entry count: `113`
- copy count: `113`
- total MiB: `1113.6300048828125`

Scope: instrumented logical deploy-path boundaries, including runtime-visible HIP/DD boundary estimates; this is not a whole-system memory-traffic counter.

| Direction | Count | MiB |
|---|---:|---:|
| runtime_internal_hip_glue_boundary | 22 | 607.954102 |
| runtime_internal_dd_visible_boundary | 22 | 484.000000 |
| processor_output_to_policy_input | 5 | 7.032990 |
| gpu_resident_projector_to_action | 2 | 4.000000 |
| gpu_to_host_for_hybrid_runtime | 2 | 2.250000 |
| host_to_hybrid_gpu_npu_runtime | 2 | 2.250000 |
| hybrid_gpu_npu_runtime_to_host | 2 | 2.250000 |
| host_to_gpu_projector | 2 | 2.250000 |
| policy_image_to_gpu_vision | 2 | 1.148438 |
| runtime_internal_hip_workspace_boundary | 28 | 0.492188 |
| gpu_resident_action_to_postprocessor | 1 | 0.001144 |
| postprocessor_to_host_motor_adapter | 1 | 0.001144 |
| runtime_internal_cached_linear_boundary | 22 | 0.000000 |

## Feature Route Summary

### observation.images.wrist
- hybrid_steps_ms: `{'count': 1, 'min': 1343.37741258787, 'mean': 1343.37741258787, 'p50': 1343.37741258787, 'p95': 1343.37741258787, 'max': 1343.37741258787}`
- route_steps_ms: `{'count': 1, 'min': 1343.37741258787, 'mean': 1343.37741258787, 'p50': 1343.37741258787, 'p95': 1343.37741258787, 'max': 1343.37741258787}`
### observation.images.top
- hybrid_steps_ms: `{'count': 1, 'min': 531.7132424679585, 'mean': 531.7132424679585, 'p50': 531.7132424679585, 'p95': 531.7132424679585, 'max': 531.7132424679585}`
- route_steps_ms: `{'count': 1, 'min': 531.7132424679585, 'mean': 531.7132424679585, 'p50': 531.7132424679585, 'p95': 531.7132424679585, 'max': 531.7132424679585}`

## Action Drift

- max action hybrid-vs-raw max_abs: `None`
- max action pure-GPU-vs-raw max_abs: `None`
- max action hybrid-vs-pure-GPU max_abs: `None`

## Power

- measured-window GPU package proxy: `{'count': 5, 'min': 45.04, 'mean': 46.8426, 'p50': 47.053, 'p95': 48.0672, 'max': 48.075}`
- valid samples: `5`

## Interpretation

This is a deployment-style single-path loop for the SO101 G47 hybrid/NPU route.
The measured path uses hybrid/NPU tokens and does not execute pure-GPU, exact-reference, raw-action, or drift side branches.
Power remains a rocm-smi GPU package proxy and does not measure NPU, CPU, DRAM, wall, or whole-system power.
This is a runtime/action-loop benchmark only; it does not claim task success.

