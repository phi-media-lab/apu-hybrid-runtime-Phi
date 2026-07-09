# G403 Pi0.5/SO101 AMD APU-Specialized Inference Goal Completion Decision

- generated_at_utc: `2026-07-08T23:35:04.712255+00:00`
- overall_pass: `True`
- project_goal_complete: `True`
- thread_goal_can_be_marked_complete: `True`
- selected_next_step: `no_required_runtime_goal_step_remaining`

## Decision

G403 closes the scoped AMD APU-specialized Pi0.5/SO101 runtime goal: G402 proves all nine success criteria, G401 accepts the deploy default profile, goal docs are aligned, and the claim remains limited to runtime architecture/inference behavior without energy, task-success, or real-robot overclaim.

## Completion Basis

- goal_doc_success_criteria_count: `9`
- accepted_deploy_profile: `{'action_runtime_candidate': 'four_layer_slab_dispatcher_native_op_plus_prefix_compile', 'command_shape': 'bare --measurement-mode deploy plus loop/output arguments', 'policy': 'off', 'prewarm_requests': 1, 'resolved_mode': 'deploy_mode_default_profile', 'route': 'hybrid_npu'}`
- current_deploy_timing: `{'action_p50_s': {'count': 2, 'max': 0.877481794974301, 'mean': 0.8731128579820506, 'min': 0.8687439209898002, 'p50': 0.8731128579820506}, 'action_target_s': 0.8759750851380522, 'all_actions_clear_target': False, 'all_request_walls_no_regress': True, 'dispatcher_p50_ms': {'count': 2, 'max': 121.40872899908572, 'mean': 120.38855551509187, 'min': 119.36838203109801, 'p50': 120.38855551509187}, 'max_action_margin_to_target_s': 0.0015067098362487874, 'max_request_wall_margin_to_target_s': -0.003740899031981826, 'repeat_count': 2, 'request_wall_p50_s': {'count': 2, 'max': 1.5472536099841818, 'mean': 1.5410366849973798, 'min': 1.5348197600105777, 'p50': 1.5410366849973798}, 'request_wall_target_s': 1.5509945090161636}`
- verify_zero_drift: `{'max_action_hybrid_vs_pure_gpu_abs': 0.0, 'max_action_hybrid_vs_raw_abs': 0.0, 'max_action_pure_gpu_vs_raw_abs': 0.0, 'overall_pass': True}`

## Success Criteria

- 1. `pass`: A single-path deploy-mode runtime exists and is not just the verification harness. (evidence_count=2)
- 2. `pass`: The deploy-mode runtime uses the hybrid GPU+NPU route and prewarmed optimized action expert. (evidence_count=3)
- 3. `pass`: The runtime proves prewarm completed before measured timing. (evidence_count=2)
- 4. `pass`: The runtime reports end-to-end wall-clock throughput and substage timings. (evidence_count=3)
- 5. `pass`: The runtime reports boundary copy accounting sufficient to discuss UMA impact honestly. (evidence_count=3)
- 6. `pass`: Verify mode remains available and can reproduce action zero-drift gates. (evidence_count=2)
- 7. `pass`: Pure-GPU baseline remains available for apple-to-apple regression, but is not part of deploy-mode measured latency. (evidence_count=3)
- 8. `pass`: NPU use is supported by DD invocation evidence and, when needed, root/XRT trace evidence. (evidence_count=3)
- 9. `pass`: The project does not over-claim energy, task success, or real-robot safety. (evidence_count=2)

## NPU Evidence

- g175_current_strongest_claim: `The local Pi0.5/SO101 stack has a validated hybrid GPU+DD/NPU route with 52.911 ms route p50 latency win, zero action drift under the controlled legacy action baseline, rootless runtime DD invocation evidence, supplemental NPU MSI-X IRQ contrast, and direct root xdna_job trace proof.`
- g175_energy_scoped_out: `True`
- g175_project_goal_complete_scoped: `True`
- g236_ort_job_runs: `1`
- g236_root_trace_executed: `True`
- g238_trace_event_count: `12`
- g238_trace_expected_job_runs: `4`
- g238_trace_unique_job_runs: `4`

## Non-Goal Future Work

- Real SO101 hardware deployment entrypoint and safety validation.
- Energy or whole-system power advantage measurement.
- New NPU routing beyond the already-proved hybrid SigLIP suffix path.
- Further action-expert optimization after the accepted deploy default profile.

## Checks

- g402_report_present: `True`
- g402_overall_pass: `True`
- g402_success_criteria_audit_passed: `True`
- g402_selected_g403: `True`
- g402_did_not_preclaim_completion: `True`
- g402_has_nine_criteria: `True`
- g402_all_criteria_pass: `True`
- g401_deploy_default_profile_accepted: `True`
- goal_doc_success_criteria_count_is_nine: `True`
- goal_docs_aligned_to_g403: `True`
- no_overclaim_or_route_change: `True`
- warm_loop_py_compile_ok: `True`
- overall_pass: `True`
