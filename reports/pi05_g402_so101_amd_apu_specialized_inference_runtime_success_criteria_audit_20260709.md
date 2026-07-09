# G402 Pi0.5/SO101 AMD APU-Specialized Runtime Success-Criteria Audit

- generated_at_utc: `2026-07-08T23:28:48.980986+00:00`
- overall_pass: `True`
- success_criteria_audit_passed: `True`
- selected_next_step: `G403_so101_amd_apu_specialized_inference_goal_completion_decision`
- project_goal_complete_claimed_now: `False`

## Decision

G402 audits the nine larger AMD APU-specialized runtime success criteria as satisfied against the accepted deploy default profile and existing hybrid GPU+NPU/NPU-trace evidence. It does not itself mark the whole thread goal complete; it selects a separate completion decision step.

## Accepted Deploy Profile

- command_shape: `bare --measurement-mode deploy plus loop/output arguments`
- resolved_mode: `deploy_mode_default_profile`
- action_runtime_candidate: `four_layer_slab_dispatcher_native_op_plus_prefix_compile`
- policy: `off`
- route: `hybrid_npu`
- prewarm_requests: `1`

## Current Deploy Timing

- G399 action_p50_s: `{'count': 2, 'max': 0.877481794974301, 'mean': 0.8731128579820506, 'min': 0.8687439209898002, 'p50': 0.8731128579820506}`
- G399 request_wall_p50_s: `{'count': 2, 'max': 1.5472536099841818, 'mean': 1.5410366849973798, 'min': 1.5348197600105777, 'p50': 1.5410366849973798}`
- G399 dispatcher_p50_ms: `{'count': 2, 'max': 121.40872899908572, 'mean': 120.38855551509187, 'min': 119.36838203109801, 'p50': 120.38855551509187}`

## Child Runtime Summaries

- bare_deploy_repeat_0.json: request_wall_p50_s=`1.5348197600105777`, route_p50_s=`0.5852475360152312`, action_p50_s=`0.8687439209898002`, model_request_hz_by_rollout=`0.5348234838143272`, wall_control_hz_by_rollout=`1.6044704514429815`, copy_total_mib=`3340.8900146484375`, dispatcher_copy_bytes=`4374528`
- bare_deploy_repeat_1.json: request_wall_p50_s=`1.5472536099841818`, route_p50_s=`0.5881247039651498`, action_p50_s=`0.877481794974301`, model_request_hz_by_rollout=`0.4982066411728672`, wall_control_hz_by_rollout=`1.4946199235186015`, copy_total_mib=`3340.8900146484375`, dispatcher_copy_bytes=`4374528`

## Success Criteria

### 1. A single-path deploy-mode runtime exists and is not just the verification harness.

- status: `pass`
- notes: The accepted deploy path is the bare deploy command shape; no exact/raw/pure-GPU verification side branches are in measured latency.
- evidence: G401 accepts the promoted deploy default profile.
- evidence: G399 child commands are bare --measurement-mode deploy and execute no verify side branches.

### 2. The deploy-mode runtime uses the hybrid GPU+NPU route and prewarmed optimized action expert.

- status: `pass`
- notes: The NPU route itself is unchanged; the accepted action expert profile is the dispatcher native-op plus prefix-compile path.
- evidence: G399 children resolve to deploy_mode_default_profile.
- evidence: Action runtime candidate is four_layer_slab_dispatcher_native_op_plus_prefix_compile.
- evidence: Each accepted child records executed_route=hybrid_npu and prewarm requested/completed=1.

### 3. The runtime proves prewarm completed before measured timing.

- status: `pass`
- notes: Prewarm is not counted as measured rollout timing; measured dispatcher copy is 4,374,528 bytes and prewarm copy is 1,458,176 bytes per accepted child.
- evidence: G399 children record action_runtime_prewarm.excluded_from_rollout_timing=true.
- evidence: G399 children separate prewarm copy from measured dispatcher copy.

### 4. The runtime reports end-to-end wall-clock throughput and substage timings.

- status: `pass`
- notes: The child reports do not carry explicit wall_control_hz fields; this audit reports computed Hz from the recorded rollout counters instead.
- evidence: G399 repeat request-wall p50 range is 1.5348197600105777-1.5472536099841818 s.
- evidence: G399 child reports include route_s/action_s/chunk_total_s substage timing summaries.
- evidence: G402 computes rollout model-request Hz and wall-control Hz from model_request_count, control_steps, and rollout_elapsed_s.

### 5. The runtime reports boundary copy accounting sufficient to discuss UMA impact honestly.

- status: `pass`
- notes: This is software-visible boundary accounting, not a physical DRAM/UMA traffic counter.
- evidence: G399 children record copy_accounting_summary with total bytes, entry count, and by_direction breakdown.
- evidence: G399 children record dispatcher measured/prewarm conversion copy separately.
- evidence: G198 deploy remains the larger 5-request copy-ledger reference.

### 6. Verify mode remains available and can reproduce action zero-drift gates.

- status: `pass`
- notes: Verify mode remains the correctness harness; it is separate from deploy-mode measured latency.
- evidence: G198 verify smoke passes overall.
- evidence: G198 verify has hybrid-vs-raw, pure-GPU-vs-raw, and hybrid-vs-pure action max_abs all 0.0.

### 7. Pure-GPU baseline remains available for apple-to-apple regression, but is not part of deploy-mode measured latency.

- status: `pass`
- notes: Pure GPU remains a regression/control baseline; accepted deploy latency is single-path hybrid_npu only.
- evidence: G198 verify records pure-GPU baseline availability and zero-drift action checks.
- evidence: G195 deploy-vs-verify comparison passes deploy_side_branches_disabled.
- evidence: G399 accepted deploy children record pure_gpu_route_executed=false.

### 8. NPU use is supported by DD invocation evidence and, when needed, root/XRT trace evidence.

- status: `pass`
- notes: The accepted deploy route preserves existing hybrid_npu routing; G402 does not promote a new NPU boundary.
- evidence: G175 closes the scoped NPU leverage proof chain with runtime DD invocation and physical NPU activity proved.
- evidence: G236 captures root amdxdna trace evidence for DD/direct-dispatch cases.
- evidence: G238 vendor ORT/DD flat-M512 boundary probe records 4 xdna job runs / 12 events for one four-tile request.

### 9. The project does not over-claim energy, task success, or real-robot safety.

- status: `pass`
- notes: The current claim is runtime architecture and measured inference behavior, not task success, real-robot readiness, or energy advantage.
- evidence: G399 children keep quality_not_claimed=true and power_scope_is_gpu_package_proxy=true.
- evidence: G175 explicitly scopes out energy advantage and task/real-robot safety claims.

## NPU Evidence

- g175_current_strongest_claim: `The local Pi0.5/SO101 stack has a validated hybrid GPU+DD/NPU route with 52.911 ms route p50 latency win, zero action drift under the controlled legacy action baseline, rootless runtime DD invocation evidence, supplemental NPU MSI-X IRQ contrast, and direct root xdna_job trace proof.`
- g175_project_goal_complete_scoped: `True`
- g175_energy_scoped_out: `True`
- g236_root_trace_executed: `True`
- g236_ort_job_runs: `1`
- g238_trace_expected_job_runs: `4`
- g238_trace_unique_job_runs: `4`
- g238_trace_event_count: `12`

## Checks

- g401_report_present: `True`
- g401_overall_pass: `True`
- g401_selected_g402: `True`
- g401_deploy_default_profile_accepted: `True`
- g400_variance_attribution_passed: `True`
- g399_structural_repeat_completed: `True`
- g399_children_bare_deploy: `True`
- g399_children_invariants_pass: `True`
- g398_default_profile_promotion_completed: `True`
- warm_loop_py_compile_ok: `True`
- criterion_1_single_path_deploy_pass: `True`
- criterion_2_hybrid_npu_prewarmed_action_pass: `True`
- criterion_3_prewarm_before_measured_pass: `True`
- criterion_4_throughput_and_substages_pass: `True`
- criterion_5_copy_accounting_pass: `True`
- criterion_6_verify_zero_drift_pass: `True`
- criterion_7_pure_gpu_baseline_not_deploy_pass: `True`
- criterion_8_npu_dd_root_trace_pass: `True`
- criterion_9_no_overclaim_pass: `True`
- all_success_criteria_pass: `True`
- project_goal_complete_claimed_now: `False`
- overall_pass: `True`
