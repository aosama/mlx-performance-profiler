# The measurement file (schema version 2)

Every profile writes its measurements as JSON beside the HTML report:

- `mlx_perf_profile_to_report` writes `<report_file_base>.json` next to the `.html`.
- `mlx_perf_profile_to_measurements` writes only `<measurements_file_base>.json`.
- `hello_world` and `qwen35_profile` write `<base>_<variant>.json` for each variant.
- A comparison (`mlx_perf_compare_to_report`, `hello_world`, `qwen35_profile`)
  also writes `<base>.json`, the comparison record described below.
- A procedure comparison (`mlx_perf_compare_procedures_to_report`) writes
  `<base>.json`, the procedure comparison record described below.

The HTML report and this file are built from the same measurement in the same
call, so they never disagree. Any JSON reader works: Python's `json`, Rust's
`serde_json`, `jq`, a browser.

Every format has a JSON Schema (draft 2020-12), checked against real output
by the test suite:
[`schema/measurement-file.schema.json`](schema/measurement-file.schema.json),
[`schema/comparison-record.schema.json`](schema/comparison-record.schema.json) and
[`schema/procedure-comparison-record.schema.json`](schema/procedure-comparison-record.schema.json).

## Conventions

- **Times** are microseconds (`_us`). Instants such as `issue_started_us`
  count from the start of the timeline pass (`time_origin`); durations count
  from zero.
- **`null` means "not measured", never zero.** A CPU-stream node has no GPU
  window. A node inside a stage-timed run has no timing of its own. A serial
  time is `null` when the serial pass's node at that position ran a different
  operation.
- **Order:** `nodes` are in execution order (`position` 0, 1, 2, …) and
  `stages` in dispatch order. Positions in `input_positions`,
  `previous_on_stream_position` and `node_positions` refer to `nodes`.
- **Members of each object** are written in key order. Readers should look
  fields up by name.
- **`schema_version`** changes when a field is removed or renamed, or changes
  meaning or unit. New fields can appear without a version change, so
  ignore fields you do not know.

## Top level

| Field | Meaning |
|---|---|
| `schema_version` | `2` |
| `mlx_perf_version` | the library version that wrote the file |
| `mlx_version` | the MLX release the job ran on |
| `backend` | `"metal"` on macOS, `"cuda"` on Linux with MLX's CUDA backend |
| `variant_name` | the caller's name for this run |
| `granularity` | `"per_node"`: every node timed alone. `"per_stage"`: stage tasks timed, see `stages` |
| `time_origin` | what instants count from |
| `job` | job totals, below |
| `streams` | one record per MLX stream used |
| `nodes` | one record per executed primitive |
| `operation_totals` | executed nodes aggregated by `(op_name, kernel_name, output_shape, output_dtype)`, sorted descending by cost |
| `advisor` | deterministic cost-based Plan Advisor findings ranked by estimated GPU time and memory traffic savings |
| `stages` | one record per stage task; empty when `per_node` |

## `job`

| Field | Meaning |
|---|---|
| `job_wall_us.median`, `.min`, `.max` | the uninstrumented job duration: one `async_eval` per run, streams overlapping, warm |
| `job_wall_us.samples` | every sample, in the order measured |
| `timeline_wall_us` | the instrumented timeline pass, first issue to last completion |
| `sum_of_stages_us` | the serial pass: each node run alone and synchronised, summed |
| `measured_gpu_execution_us` | the sum of GPU-measured compute |
| `cross_stream_stall_us` | the sum of `wait_on_other_stream_us`; can exceed the wall when streams stall at the same time |
| `executed_node_count`, `gpu_measured_node_count`, `timed_unit_count`, `stream_count` | counts |
| `peak_memory_bytes` | the highest per-node peak during the serial pass, above the memory already allocated when that pass began |
| `command_buffers.timeline_pass_observed` | MLX command buffers seen to complete during the timeline pass |
| `command_buffers.is_lower_bound` | `true` when MLX may have committed buffers the probe never held (stage-timed runs) |
| `command_buffers.total_gap_us`, `command_buffers.unsplit_buffers[]` | unsplit single-eval command-buffer commit/GPU timings, inter-buffer GPU gaps, and `"bound_input_bytes_exceeded"` forced-commit reasons (#71) |
| `graph_build[]` | per pass (`stream_discovery`, `warm_up`, `job_wall`, `timeline`, `serial`, and `gpu_span` in a comparison): `calls_us`, `total_us`, `mid_build_command_buffers`, `mid_build_blocking_waits`, `mid_build_blocking_wait_us`, `mid_build_gpu_busy_us`, and scoped `host_spans[]` (#78, #82) |
| `gpu.name`, `gpu.core_count`, `gpu.max_threadgroup_memory_bytes` | the GPU the job ran on, e.g. `"Apple M5 Pro"` with 16 cores and 32768 B max threadgroup SRAM; `null` when unknown |
| `machine_ceilings` | this machine's ceilings, measured twice per measurement session (once before and once after the passes, the faster of each kept) with MLX's own kernels: `memory_read_bytes_per_second` (the fastest of several reductions over 512 MiB), `arithmetic_operations_per_second` (the fastest of several 4096 × 4096 × 4096 multiplies, two operations per multiply-add) and `arithmetic_dtype` (`"float16"` or `"bfloat16"`, the faster). `null` when not measured |
| `machine_ceilings.calibration_spread` | the two bracketing calibrations: `memory_before_bytes_per_second`, `memory_after_bytes_per_second`, `arithmetic_before_operations_per_second`, `arithmetic_after_operations_per_second` (each ceiling measured before and after the passes), the two `*_spread_ratio` (faster over slower, at least 1) and `was_busy` (either ratio above 1.10, so the machine was busy). `null` when both brackets did not measure both metrics |
| `mixed_stream_overlap` | for mixed CPU+GPU graphs: `gpu_busy_us` (union of GPU active intervals), `cpu_stream_busy_us` (union of CPU-stream active intervals), `overlapped_cpu_gpu_us` (intersection: hidden CPU latency), `gpu_stalled_on_cpu_us` (GPU idle gaps waiting directly on a CPU-stream event), causal 3-slice CPU stall breakdown (`gpu_to_cpu_signal_us`, `cpu_bookkeeping_us`, `storage_io_us`), storage streaming metrics (`storage_bytes_read`, `storage_bytes_written`, `storage_io_operations`, `effective_storage_gib_per_s`, `mean_io_bytes_per_op`), and `correlated_host_spans[]` (#68, #131). `null` when the graph does not use both a CPU stream and a GPU stream |

Graph building happens between the passes' clocks: no other number includes
it. `job_wall_us` is evaluation only. Add the `job_wall` calls to it to get
construction plus evaluation.

## `job.wired_memory`

The system's wired memory beside MLX's own, over the serial pass: `samples[0]`
as the pass began, then `samples[k + 1]` after the node at position `k`
([guide](wired-memory.md)). The same record, sampled over a procedure's
observed run, is `baseline.wired_memory` and `candidate.wired_memory` in the
procedure comparison record. `null` when no samples were taken.

| Field | Meaning |
|---|---|
| `wire_limit_bytes` | `vm.global_user_wire_limit`; `null` when unknown |
| `sample_count` | samples taken |
| `peak_system_wired_bytes`, `peak_mlx_held_bytes` | highest system wired total, and highest MLX active + cache |
| `peak_wired_outside_mlx_bytes`, `lowest_wired_outside_mlx_bytes` | the range of "wired outside MLX" (wired total less MLX's holding); the lowest falls when memory MLX holds has gone idle and been un-wired, and may be negative |
| `lowest_wire_headroom_bytes`, `has_crossed_wire_limit` | least room under the limit, and whether any sample was over it; `null` when the limit is unknown |
| `release_events[]` | each fall of 64 MiB or more in MLX's holding: `released_sample_index`, `released_bytes`, `unwired_sample_index` (the first sample whose wired total had fallen by half of it) and `release_lag_us`, both `null` when macOS had not followed before sampling stopped |
| `median_release_lag_us`, `largest_release_lag_us` | over the resolved releases; `null` when none resolved |
| `release_lag_inflated_sample_indices`, `largest_release_lag_inflation_bytes` | samples taken while a release was still wired, whose "outside MLX" counted MLX's released memory, and by how much at most |
| `transient_jump_sample_indices` | samples where "outside MLX" rose by 64 MiB or more and came back within the next two samples |
| `samples[]` | `time_us` (since the first sample), `sample_point` (`run_start`, `evaluation_boundary`, `interval`, `run_end`, `after_run`), `system_wired_bytes`, `wire_limit_bytes`, `mlx_active_bytes`, `mlx_cache_bytes`, `wired_outside_mlx_bytes`, `wire_headroom_bytes` |

## `nodes[]`

Identity and structure:

| Field | Meaning |
|---|---|
| `position`, `label` | execution order, and the plan's variable name (as in the report's graph) |
| `op_name` | the primitive's name, e.g. `"Matmul"` |
| `kernel_name` | for a custom kernel, Metal or CUDA (`op_name` `"CustomKernel"`): MLX's name for it, `"custom_kernel_"` plus the author's name. Otherwise `null` |
| `stream_index`, `shape`, `dtype`, `output_bytes` | where it ran and what it produced |
| `is_row_contiguous`, `has_non_contiguous_input` | layout flags captured before evaluation (`false` on strided/transposed views; `true` when any input is non-row-contiguous) |
| `input_positions` | every producer it reads |
| `cross_stream_input_positions` | the producers that are on other streams |
| `previous_on_stream_position` | the node before it on its stream, or `null` |
| `stage_position` | its stage task in a `per_stage` run, otherwise `null` |

Timing (`null` in a `per_stage` run, where `stages` holds it):

| Field | Meaning |
|---|---|
| `issue_started_us`, `issue_finished_us` | the host inside `async_eval` for this node |
| `gpu_started_us`, `gpu_finished_us` | the GPU's own execution window: on Metal from the node's command buffer, on CUDA from the first kernel start to the last kernel end of the node's graph launches (CUPTI) |
| `completed_us` | when the host observed the node complete |
| `wait_on_host_us` | host time issuing the node |
| `wait_on_own_stream_us` | earlier work on the same stream still running |
| `wait_on_other_stream_us` | an input from another stream not ready yet |
| `gpu_scheduling_us` | committed, but the GPU had not started it |
| `compute_us` | GPU execution |
| `result_latency_us` | from the GPU finishing to the host noticing |
| `wall_us` | `completed_us − issue_started_us`; equals the six slices above summed |
| `is_compute_gpu_measured` | `true` when `compute_us` comes from the GPU window; `false` for the host-time fallback (CPU streams) |
| `classification` | the largest slice: `compute`, `wait_on_host`, `wait_on_own_stream`, `wait_on_other_stream` or `gpu_scheduling` |
| `gpu_idle_before_us` | this node's GPU start minus the GPU end of the previous node on its stream: how long that GPU queue sat idle in between. `null` for the first node on a stream |
| `overlapped_with_gpu_us`, `critical_path_gpu_stall_us` | for CPU-stream nodes in mixed CPU+GPU `per_node` runs: how much of the node ran concurrently with GPU kernels vs. sat on the critical path leaving the GPU idle waiting on it; `null` for GPU nodes, non-mixed runs, or `per_stage` runs |

Serial pass, from an identical graph where each node is run alone:

| Field | Meaning |
|---|---|
| `serial_duration_us` | the node synchronised alone |
| `memory_added_bytes` | active memory added by that node |
| `kernel_dispatches[]` | every kernel launch the node's evaluation encoded, in order (below). `[]` when it launched none, such as a reshape or a broadcast that only describes a view; `null` when the serial pass did not match the node |

Each kernel launch (`kernel_dispatches[]`):

| Field | Meaning |
|---|---|
| `kernel_function_name` | the kernel function: on Metal the function the pipeline was compiled from, such as `"gemv_t_bfloat16_bm8_bn32_sm1_sn32_tm4_tn4"` or `"custom_kernel_<name>"`; on CUDA the kernel's mangled name as the driver reports it. `null` on Metal when MLX compiled it before the profiler was installed in the process |
| `grid_unit`, `grid` | the grid as the GPU received it, `[width, height, depth]`: in `"threadgroups"` (Metal `dispatchThreadgroups`, and every CUDA launch, whose grid counts thread blocks) or `"threads"` (Metal `dispatchThreads`, which Metal custom kernels use) |
| `threads_per_threadgroup`, `threadgroup_thread_count` | the threadgroup size, and the threads in each |
| `threadgroup_count` | the threadgroups the launch formed (a thread grid is rounded up per dimension) |
| `max_threads_per_threadgroup`, `thread_execution_width` | the pipeline's (CUDA: the kernel's) thread limit and its SIMD group (warp) width |
| `threadgroup_memory_bytes` | static plus dynamically set threadgroup (CUDA: shared) memory |
| `gpu_core_coverage` | `threadgroup_count` / `job.gpu.core_count`, at most 1: the share of GPU cores the launch can give work to |
| `can_fill_gpu` | `false` when the launch has fewer threadgroups than the GPU has cores, so some cores have nothing to do |

Data and arithmetic (`data_and_arithmetic`, also on every stage record, where it sums the members):

| Field | Meaning |
|---|---|
| `bytes_read` | every distinct input at its stored size (a broadcast counts its source, quantized weights as packed); a gathered multiply counts only the experts its indices used, and a custom kernel may override it via caller-declared work |
| `bytes_written` | every output (or caller-declared override for a custom kernel) |
| `arithmetic_operations` | two per multiply-add, for the matrix-multiply family and fused attention (or caller-declared for a custom kernel); `null` for operations whose arithmetic is not counted |
| `work_source` | `"inferred"` when derived by the profiler from MLX's graph, or `"caller_declared"` when overridden for a custom kernel |
| `gathered_experts_total`, `gathered_experts_used` | for `GatherQMM` and `GatherMM`: the experts, and the distinct ones the indices named. `used` is `null` when the indices could not be read, and `bytes_read` then counts every expert |
| `data_movement_at_ceiling_us`, `arithmetic_at_ceiling_us` | the bytes at the reading ceiling, and the arithmetic at the arithmetic ceiling; `null` without ceilings (or counted arithmetic) |
| `data_movement_share`, `arithmetic_share` | each of those over `compute_us`; `null` without a GPU window. Above 1 when a kernel beat the calibration |
| `likely_on_chip_resident` | `true` when achieved read bandwidth exceeded the measured unified-memory reading ceiling by more than 10% (GPU L2 or system-level cache hits); `null` without a GPU window |
| `limited_by` | `"data_movement"` or `"arithmetic"` when that share is at least 0.5, else `"neither"`; `null` when the unit was not judged |

The whole object is `null` for a node that moved nothing (a view such as a reshape, which launches no kernel). In a `per_stage` run a node's own shares and `limited_by` are `null`, since it has no GPU window of its own; its stage carries the judgement. [Reading the report](reading-the-report.md#data-movement-or-arithmetic-what-held-a-kernel-back) explains how to read it.

**Reading `gpu_core_coverage`.** A threadgroup runs on one GPU core, so a launch with fewer threadgroups than cores leaves cores idle, whatever else is true: on a 16-core GPU, 4 threadgroups can use at most a quarter of it. The converse does not hold. A launch that covers every core can still be limited by threads per core or threadgroup memory, which Apple does not document per core, so the profiler does not estimate them. The launches are recorded in the serial pass, where each node runs alone, so they belong to the node exactly in per-node and per-stage runs alike. On CUDA the same holds with a thread block for a threadgroup and a streaming multiprocessor (SM) for a core: `job.gpu.core_count` is then the GPU's SM count.

**Reading `gpu_idle_before_us`.** The timeline pass submits each node
separately so that it can time each one, and the gaps include that
submission cost. Compare gaps with each other, or between two runs of the
same graph, rather than with a plain `eval()`. A plain evaluation batches the
whole graph and has smaller gaps.

## `stages[]` (`per_stage` runs)

Each record has `stage_position`, `stage_index`, `stage_name`,
`stream_index`, `node_positions` and `cross_stream_input_stage_positions`,
plus the same timing fields as a node (including `gpu_idle_before_us` between
consecutive stage tasks on a stream). A stage's GPU window runs from its first
command buffer's start to its last one's end. The README's **Stage
granularity** section explains what that window includes.

## `operation_totals[]`

Executed nodes aggregated by `(op_name, kernel_name, output_shape, output_dtype)` and sorted descending by cost: `node_count`, `total_compute_us` (matching the sum of GPU-measured nodes; `null` in `per_stage` runs), `share_of_gpu_execution`, `total_serial_duration_us`, `total_bytes_read`, `total_bytes_written`, `total_arithmetic_ops` (`null` when uncounted), and aggregate roofline judgement (`data_movement_share`, `arithmetic_share`, `limited_by`).

## `advisor`

Deterministic cost-based Plan Advisor output (`finding_count`, `grouped_finding_count`, `findings[]`), ranked descending by `estimated_savings_us` then `estimated_savings_bytes`. Every raw finding stays in `findings[]` and carries `rule_id`, `category`, `kernel_family`, `grouped` (`true` when multiple findings share `(rule_id, kernel_family)`), `group_size`, `severity` (`"info"`, `"warning"`, or `"high_impact"`), `title`, `summary`, `recommendation`, `node_positions` (into `nodes[]`), `estimated_savings_us`, `estimated_savings_bytes`, and a string-valued `evidence` map. The HTML report collapses findings sharing `(rule_id, kernel_family)` into ranked groups (showing the top 10 plus a collapsible summary of the rest).

## `logical_plan`

Relational / SQL `EXPLAIN ANALYZE` plan lifted deterministically from the executed MLX DAG (`workload_phase`: `"batch_prefill"`, `"single_row_decode"`, `"mixed"`, or `"generic"`, `workload_summary`, `physical_node_count`, `logical_node_count`, concise indented `explain_text`, and `nodes[]`). Each logical node carries `logical_id`, `parent_logical_id` (`null` at a root), `depth`, `kind` (`"row_map"`, `"parallel_projection_scan"`, `"sequence_window_join"`, `"row_filter"`, `"streaming_reduction"`, `"cross_axis_join"`, or `"view"`), `relational_label`, `relational_description`, `primitive_summary`, backing `node_positions`, inferred row cardinality (`rows_in`, `rows_out`), summed `gpu_time_us`, `bytes_moved`, and linked `advisor_annotations[]` (`rule_id`, `severity`, `title`).

## `streams[]`

`stream_index`, `is_gpu`, `node_count` (nodes on the stream, whichever unit
timed them), `first_issue_us`,
`last_completion_us`, `wall_us`, `busy_us` (compute summed) and
`wait_on_other_stream_us`.

## The comparison record (`"kind": "comparison"`)

Written as `<base>.json` beside a comparison page. Per-node detail stays in
each variant's own file, which the record names.

| Field | Meaning |
|---|---|
| `schema_version`, `kind` | `2`, `"comparison"` |
| `comparison_kind` | `"same_work"` (the default: outputs checked to match) or `"different_work"` (output guard skipped deliberately) |
| `baseline`, `candidate` | `variant_name`, and `measurement_file`: that variant's measurement file, relative to this one |
| `metrics.job_wall_us`, `metrics.gpu_span_us`, `metrics.host_submission_us` | one record per metric, below |
| `output_agreement` | `output_count`, and `max_absolute_difference` between the two variants' outputs (float32); `null` when `comparison_kind` is `"different_work"` |
| `regression_attribution` | structured occupancy / SRAM / register-pressure diff when candidate reduced `bytes_read` or `threadgroup_count` yet regressed on `gpu_span_us` (#80); `null` otherwise |
| `memory` | memory judged on the same uninstrumented rounds: `metrics.peak_mlx_active_added_bytes`, `metrics.mlx_held_change_bytes`, `metrics.system_wired_at_end_bytes` (metric records in bytes), and per variant `baseline` and `candidate`: `rounds_crossing_wire_limit`, `rounds_with_compression` and `rounds[]`, each [a run's `memory`](#a-runs-memory); `null` for a record written before 0.6 |

Each metric record:

| Field | Meaning |
|---|---|
| `baseline`, `candidate` | `median`, `min`, `max`, `lower_quartile`, `upper_quartile`, and every `samples` value in round order |
| `round_difference_us` | the per-round differences (candidate − baseline): `median`, `min`, `max` |
| `difference_interval_us` | `low`, `high` and `coverage` of the distribution-free interval for the median per-round difference (12 rounds: the 3rd and 10th smallest difference, coverage 0.961) |
| `sign_test_p_value` | exact two-sided sign test over the non-zero per-round differences (1 when all are zero) |
| `median_difference_us` | the median per-round difference; negative means the candidate is faster |
| `relative_difference` | `median_difference_us` / the baseline median (0 when that is 0) |
| `verdict` | `candidate_faster` when the whole interval lies below zero, `candidate_slower` when above, otherwise `within_spread` (always, when the interval cannot reach 95% coverage) |
| `rounds_candidate_faster`, `round_count` | rounds, paired by index, in which the candidate's sample was lower |

All three metrics come from 12 rounds measured without per-node
instrumentation. Job wall and host submission (host time inside the job's
single `async_eval`) come from the same runs. GPU span comes from the whole
job timed as one unit per stream: from its first command buffer's GPU start
to its last one's end, summed over streams. It includes GPU gaps while the
host is still encoding, and its end is bounded by an empty marker buffer
(an upper bound by the marker's small scheduling gap, the same for both
variants). The order of the two variants flips every round.

## The scaling sweep record (`"kind": "sweep"`)

Written as `<base>.json` beside an N-way interleaved scaling sweep report (`mlx_perf_measure_sweep_to_report`).

| Field | Meaning |
|---|---|
| `schema_version`, `kind` | `2`, `"sweep"` |
| `round_count` | number of rotated interleaved rounds run per metric |
| `machine_ceilings` | one shared before/after bracketing calibration for the whole sweep |
| `points[]` | one record per point in caller order: `point_name`, `job_wall_us`, `gpu_span_us`, `host_submission_us` (each with `median`, `min`, `max`, quartiles, `samples`), `executed_node_count`, `total_bytes_read`, `total_bytes_written`, `total_arithmetic_ops`, aggregate `data_movement_share`, `arithmetic_share`, `limited_by`, `vs_baseline` (`delta_*`, `ratio_*` against `points[0]`), and `vs_previous` (marginal `delta_*`, `ratio_*` against the previous point; `null` for `points[0]`) |

## The 2D adaptive regime-map record (`"kind": "regime_map_2d"`)

Written as `<base>.json` beside a 2D regime-map heatmap and piecewise dispatch table (`mlx_perf_map_2d_regime_to_report`).

| Field | Meaning |
|---|---|
| `schema_version`, `kind` | `2`, `"regime_map_2d"` |
| `x_parameter_name`, `y_parameter_name`, `x_values[]`, `y_values[]`, `variant_names[]` | the two strictly increasing parameter axes and candidate variant names |
| `total_cell_count`, `evaluated_cell_count`, `frontier_cell_count`, `interpolated_cell_count` | grid cell counts showing how many interior cells were interpolated from unanimous anchor corners versus probed with screening or full frontier rounds |
| `dispatch_rules[]` | synthesized piecewise dispatch buckets (`x_min`, `x_max`, `predicate`, and ordered `segments[]` over `[y_min, y_max] -> variant_name`) |
| `cells[]` | row-major cell verdicts (`x_index`, `y_index`, `x_value`, `y_value`, `sample_source`, `round_count`, `variant_median_us[]`, `winning_variant_index`, `winning_variant_name`, `runner_up_variant_index`, `is_within_spread`, `speedup_vs_runner_up`, `rounds_winner_faster`, `sign_test_p_value`, `max_abs_output_diff`) |

## The procedure comparison record (`"kind": "procedure_comparison"`)

Written as `<base>.json` beside a procedure comparison page
([guide](comparing-procedures.md)). A procedure is measured whole, so there
is no per-node file; the record holds every run.

| Field | Meaning |
|---|---|
| `schema_version`, `kind` | `2`, `"procedure_comparison"` |
| `gpu` | `name` and `core_count` of the GPU, each `null` when unknown |
| `baseline`, `candidate` | one procedure record each, below |
| `metrics.duration_us`, `metrics.gpu_busy_us`, `metrics.gpu_idle_us` | one metric record each, exactly as in the comparison record above |
| `metrics.peak_mlx_active_added_bytes`, `metrics.mlx_held_change_bytes`, `metrics.system_wired_at_end_bytes` | memory judged on the same rounds: one metric record each, with the difference fields named in bytes (`median_difference_bytes`, `difference_interval_bytes`, `round_difference_bytes`) |

Each procedure record:

| Field | Meaning |
|---|---|
| `procedure_name` | as passed |
| `rounds[]` | one run per round, in round order (12) |
| `observed_run` | the extra run that recorded the kernel launches and blocking-wait attribution; not judged |
| `blocking_wait_breakdown` | observed-run breakdown of blocking waits: `total_wait_count`, `total_wait_us`, submission-granularity counts (`zero_submission_wait_count`, `single_submission_wait_count`, `batched_submission_wait_count`), `by_category[]` (`eval_event_wait`, `stream_synchronize`), `top_preceding_kernels[]`, and `top_call_sites[]` (symbolized host caller frames with `caller_symbol`, `top_preceding_kernel_name`, `wait_count`, and `total_wait_us`) |
| `kernel_launch_count` | launches in the observed run |
| `rounds_crossing_wire_limit`, `rounds_with_compression` | of the 12 rounds, how many runs crossed the wire limit and how many saw the system compress memory (see each run's `memory`) |
| `buffer_cache` | observed-run MLX `BufferCache` stability across evaluation boundaries (`regime`: `healthy_reuse`, `shape_churn_growth`, `collection_ceiling_thrash`, or `single_step_or_unobserved`; `peak_cache_bytes`, `median_boundary_cache_bytes`, `minimum_post_warmup_cache_bytes`, `cache_flush_count`, `total_cache_flushed_bytes`, `post_warmup_growth_step_count`, `post_warmup_cache_growth_bytes`, `summary`, and `recommendation`) |
| `step_series` | observed-run per-step dynamics when `mlx_perf_procedure_mark_step` is called (`step_count`, `has_steady_state_split`, `has_step_zero_spike`, `step_zero_duration_us`, `steady_state_median_duration_us`, `steady_state_iqr_duration_us`, `step_zero_to_steady_duration_ratio`, `steady_state_median_kernel_launch_count`, `steady_state_median_blocking_wait_count`, `steady_state_median_mlx_active_bytes`, `has_sawtooth_oscillation`, `oscillating_metric`, `lag1_autocorrelation`, `regime_cliff_step_index`, `regime_cliff_ratio`, `summary`, `recommendation`, and `steps[]` with `step_index`, `step_label`, `duration_us`, `command_buffer_count`, `kernel_launch_count`, `blocking_wait_count`, `blocking_wait_us`, `mlx_active_bytes`, and `mlx_cache_bytes`) |
| `storage_io` | observed-run cross-thread host spans and storage I/O bandwidth summary (`io_span_count`, `storage_io_us`, `bytes_read`, `bytes_written`, `io_operation_count`, `effective_bandwidth_gib_per_s`, `mean_transfer_bytes_per_op`, `effective_iops`, and `spans[]`) |
| `wired_memory` | the observed run's wired memory, the same record as [`job.wired_memory`](#jobwired_memory): sampled as it began, after every blocking wait on any thread, every millisecond, as its GPU work completed, and after it until macOS un-wired what it released (at most 3 s) |
| `kernel_launches[]` | the observed run's launches grouped by kernel function: `kernel_function_name` (`"(unnamed pipeline)"` for Metal pipelines MLX compiled before the recorder started), `launch_count`, `fewest_threadgroups`, `most_threadgroups`, `lowest_gpu_core_coverage` and `has_launch_unable_to_fill_gpu` (both `null` when the core count is unknown) |

Each run (`rounds[]` and `observed_run`):

| Field | Meaning |
|---|---|
| `duration_us` | from `run` starting until every command buffer it committed completed |
| `gpu_busy_us` | time in the run when at least one of those buffers was on the GPU (the union of their GPU windows) |
| `gpu_idle_us` | `duration_us` − `gpu_busy_us` |
| `command_buffer_count` | command buffers MLX committed during the run |
| `blocking_wait_count`, `blocking_wait_us` | evaluations and synchronizes that blocked the host until the GPU finished, and the host time they took |
| `memory` | the run's memory figures, below |

### A run's `memory`

Read just before and just after the run, never during it, so the timing
pays nothing for it. The same record is used for each round of the graph
comparison record's `memory`.

| Field | Meaning |
|---|---|
| `peak_mlx_active_bytes` | MLX's peak active memory during the run (MLX's own peak counter, reset as the run starts) |
| `peak_mlx_active_added_bytes` | that peak less MLX's active memory at the start: the run's own working set, the figure judged (MLX's counters are process-wide, so the raw peak includes memory the other side keeps alive) |
| `mlx_held_at_end_bytes`, `mlx_held_change_bytes` | MLX's active memory plus cache at the end, and less at the start: what the run left behind (negative when it freed more than it kept) |
| `system_wired_at_end_bytes`, `wire_limit_bytes` | the system's wired total as the run ended, and the limit (`null` when unknown) |
| `wire_requests_over_limit_count` | wire requests the kernel refused during the run because they would go over the limit (`vm.add_wire_count_over_global_limit`) |
| `compressed_bytes` | bytes the system compressed during the run (`vm.compressor_input_bytes`): any program's |
| `swap_used_change_bytes` | the change in swap in use (`vm.swapusage`) |
| `has_crossed_wire_limit` | the kernel refused a wire request over the limit, or the wired total ended over it |
| `has_compressed_memory` | `compressed_bytes` is more than 0 |

The three kernel figures and `has_compressed_memory` are `null` when the
kernel refused the reads; `has_crossed_wire_limit` is `null` when there was
neither those reads nor a known limit to compare against.

## Example: where did the time go?

A complete reader, standard library only. It refuses a comparison record or
another schema version instead of misreading it, and treats `null` as "not
measured". Run it on any measurement file:
`python3 read_measurements.py softmax_matmul.json 5`.

<!-- example: docs/examples/read_measurements.py -->
```python
#!/usr/bin/env python3
"""Read a measurement file (schema version 2) and answer: where did the time go?

Standard library only. Usage:
    python3 read_measurements.py softmax_matmul.json [how_many_nodes]

Prints the job's headline numbers, the most expensive nodes by GPU compute,
and how much of each node's wall time was spent waiting rather than computing.
"""

import json
import sys

SUPPORTED_SCHEMA_VERSION = 2
WAITING_SLICES = ("wait_on_host_us", "wait_on_own_stream_us", "wait_on_other_stream_us",
                  "gpu_scheduling_us")


def load_measurements(measurement_path):
    with open(measurement_path, encoding="utf-8") as measurement_file:
        measurements = json.load(measurement_file)
    if measurements.get("kind") == "comparison":
        sys.exit("this is a comparison record; read one of the variant files it names "
                 "(baseline.measurement_file, candidate.measurement_file)")
    if measurements.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        sys.exit(f"schema_version {measurements.get('schema_version')} is not "
                 f"{SUPPORTED_SCHEMA_VERSION}; fields may have changed meaning")
    return measurements


def node_cost_microseconds(node_record):
    """A node's own GPU compute, or None when it was not measured on its own.

    In a per_stage run nodes are timed as part of their stage, so compute_us
    is null and the stage's record holds the time; serial_duration_us is the
    node run alone. null always means "not measured", never zero.
    """
    return node_record["compute_us"]


def print_job_headline(measurements):
    job = measurements["job"]
    print(f"{measurements['variant_name']}: {job['executed_node_count']} nodes on "
          f"{job['stream_count']} streams, {measurements['granularity']} timing")
    print(f"  job duration {job['job_wall_us']['median']:.1f} us median "
          f"({job['job_wall_us']['min']:.1f} to {job['job_wall_us']['max']:.1f})")
    print(f"  GPU execution {job['measured_gpu_execution_us']:.1f} us, "
          f"cross-stream stall {job['cross_stream_stall_us']:.1f} us")


def print_most_expensive_nodes(measurements, how_many_nodes):
    timed_nodes = [node for node in measurements["nodes"] if node_cost_microseconds(node) is not None]
    if not timed_nodes:
        print("  no node was timed on its own (a per_stage run): see measurements['stages']")
        return
    timed_nodes.sort(key=node_cost_microseconds, reverse=True)
    print(f"  most expensive {min(how_many_nodes, len(timed_nodes))} nodes by GPU compute:")
    for node in timed_nodes[:how_many_nodes]:
        waiting_microseconds = sum(node[slice_name] or 0.0 for slice_name in WAITING_SLICES)
        kernel = f" ({node['kernel_name']})" if node["kernel_name"] else ""
        print(f"    {node['label']:>4} {node['op_name']}{kernel}: compute {node['compute_us']:.1f} us, "
              f"waiting {waiting_microseconds:.1f} us, mostly {node['classification']}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    measurements = load_measurements(sys.argv[1])
    how_many_nodes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    print_job_headline(measurements)
    print_most_expensive_nodes(measurements, how_many_nodes)


if __name__ == "__main__":
    main()
```

For `softmax(x @ x)` it prints, for example:

```text
eager: 2 nodes on 1 streams, per_node timing
  job duration 733.9 us median (675.2 to 1229.4)
  GPU execution 586.8 us, cross-stream stall 0.0 us
  most expensive 2 nodes by GPU compute:
       B Matmul: compute 515.7 us, waiting 67.5 us, mostly compute
       C Softmax: compute 71.0 us, waiting 564.9 us, mostly wait_on_own_stream
```

The Softmax node spends most of its wall time queued behind the Matmul on the
same stream: in the timeline pass each node is submitted on its own, so the
next node waits for the previous one to finish.

## Example: each node's GPU compute and the gaps between nodes

```python
import json

with open("build/rust_example.json") as measurement_file:
    measurement = json.load(measurement_file)
for node in measurement["nodes"]:
    if not node["is_compute_gpu_measured"]:
        continue  # a CPU-stream node: compute is a host-time fallback
    # compute_us is the GPU's own execution. gpu_finished_us − gpu_started_us
    # is the whole command-buffer window, which for a node joining another
    # stream also includes the wait for that stream's data.
    print(node["position"], node["op_name"], f"{node['compute_us']:.1f} us",
          "idle before:", node["gpu_idle_before_us"])
```
