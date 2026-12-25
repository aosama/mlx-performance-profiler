# C API reference

Every declaration in `include/mlx_perf/mlx_perf_c_api.h` and `include/mlx_perf/mlx_perf_version.h`, as of 0.10.0. A test fails if this page misses a function, struct or constant from the header, or quotes a prototype that no longer matches it.

```c
#include "mlx_perf/mlx_perf_c_api.h"   /* also includes mlx/c/vector.h and mlx_perf_version.h */
```

**Conventions.** Every function that measures returns `0` on success and non-zero on failure, and never throws or unwinds into the caller. After a failure, `mlx_perf_last_error()` describes it. Times are microseconds (`_us`). No MLX array or other ownership crosses the boundary: results come back as files and plain structs.

## Functions

### mlx_perf_profile_to_report

```c
int mlx_perf_profile_to_report(mlx_perf_build_graph_fn build_graph,
                               void* builder_payload,
                               const char* variant_name,
                               const char* report_title,
                               const char* output_directory,
                               const char* report_file_base,
                               mlx_perf_job_summary* summary);
```

Measures the job `build_graph` builds and writes `<output_directory>/<report_file_base>.html` (the report), `.json` (the [measurement file](../measurement-file.md)) and `.dot`. `variant_name` names the run inside the report and the JSON. `report_title` is the report's heading. `summary` may be `NULL`. Calls `build_graph` 11 times. Guide: [Profiling a job](../profiling-a-job.md).

### mlx_perf_profile_to_report_with_options

```c
int mlx_perf_profile_to_report_with_options(mlx_perf_build_graph_fn build_graph,
                                            void* builder_payload,
                                            const char* variant_name,
                                            const char* report_title,
                                            const char* output_directory,
                                            const char* report_file_base,
                                            const mlx_perf_profile_options* options,
                                            mlx_perf_job_summary* summary);
```

Same as `mlx_perf_profile_to_report`, with explicit options (`options` may be `NULL` for the defaults). Set `options->struct_size = sizeof(mlx_perf_profile_options)` to pass custom-kernel work declarations or a lookup callback for roofline attribution.

### mlx_perf_profile_to_measurements

```c
int mlx_perf_profile_to_measurements(mlx_perf_build_graph_fn build_graph,
                                     void* builder_payload,
                                     const char* variant_name,
                                     const char* output_directory,
                                     const char* measurements_file_base,
                                     mlx_perf_job_summary* summary);
```

The same measurement, writing only `<output_directory>/<measurements_file_base>.json`: no HTML or DOT. `summary` may be `NULL`. Guide: [Measuring from code](../measuring-from-code.md).

### mlx_perf_profile_to_measurements_with_options

```c
int mlx_perf_profile_to_measurements_with_options(mlx_perf_build_graph_fn build_graph,
                                                  void* builder_payload,
                                                  const char* variant_name,
                                                  const char* output_directory,
                                                  const char* measurements_file_base,
                                                  const mlx_perf_profile_options* options,
                                                  mlx_perf_job_summary* summary);
```

Same as `mlx_perf_profile_to_measurements`, with explicit options (`options` may be `NULL` for the defaults).

### mlx_perf_last_advisor_summary

```c
int mlx_perf_last_advisor_summary(mlx_perf_advisor_summary* summary_out);
```

Populates `summary_out` with aggregate Plan Advisor counts (`advisor_finding_count`, `grouped_finding_count`, `high_impact_finding_count`, `warning_finding_count`, `info_finding_count`) from the calling thread's most recent profile run (zeroed before any profile runs on that thread). Returns non-zero if `summary_out` is `NULL`.

### mlx_perf_last_advisor_finding

```c
int mlx_perf_last_advisor_finding(size_t finding_index,
                                  mlx_perf_advisor_finding* finding_out);
```

Populates `finding_out` with a read-only view of the `finding_index`-th ranked Plan Advisor finding from the calling thread's most recent profile run. Returned UTF-8 string pointers remain valid until the next profile call on the same thread and must not be freed by the caller. Returns non-zero when `finding_out` is `NULL` or `finding_index` is out of range.

### mlx_perf_compare_to_report

```c
int mlx_perf_compare_to_report(const mlx_perf_variant* baseline,
                               const mlx_perf_variant* candidate,
                               const char* report_title,
                               const char* output_directory,
                               const char* report_file_base,
                               mlx_perf_comparison_summary* summary);
```

Measures two implementations of one job with their runs interleaved (12 rounds, order flipped every round) and writes `<report_file_base>.html` (the comparison, opening with its verdict), `<report_file_base>.json` (the [comparison record](../measurement-file.md#the-comparison-record-kind-comparison)) and, per variant, `<report_file_base>_<variant_name>.html` and `.json`. Fails, writing nothing, when the two jobs' outputs differ in count, shape or dtype, or the variant names are unusable. `summary` may be `NULL`. Guide: [Comparing two implementations](../comparing-implementations.md).

### mlx_perf_profile_to_measurements_with_options

```c
int mlx_perf_profile_to_measurements_with_options(mlx_perf_build_graph_fn build_graph,
                                                  void* builder_payload,
                                                  const char* variant_name,
                                                  const char* output_directory,
                                                  const char* measurements_file_base,
                                                  const mlx_perf_profile_options* options,
                                                  mlx_perf_job_summary* summary);
```

Same as `mlx_perf_profile_to_measurements`, with explicit options (`options` may be `NULL` for the defaults).

### mlx_perf_last_advisor_summary

```c
int mlx_perf_last_advisor_summary(mlx_perf_advisor_summary* summary_out);
```

Populates `summary_out` with aggregate Plan Advisor counts (`advisor_finding_count`, `grouped_finding_count`, `high_impact_finding_count`, `warning_finding_count`, `info_finding_count`) from the calling thread's most recent profile run (zeroed before any profile runs on that thread). Returns non-zero if `summary_out` is `NULL`.

### mlx_perf_last_advisor_finding

```c
int mlx_perf_last_advisor_finding(size_t finding_index,
                                  mlx_perf_advisor_finding* finding_out);
```

Populates `finding_out` with a read-only view of the `finding_index`-th ranked Plan Advisor finding from the calling thread's most recent profile run. Returned UTF-8 string pointers remain valid until the next profile call on the same thread and must not be freed by the caller. Returns non-zero when `finding_out` is `NULL` or `finding_index` is out of range.

### mlx_perf_compare_to_report_with_options

```c
int mlx_perf_compare_to_report_with_options(const mlx_perf_variant* baseline,
                                            const mlx_perf_variant* candidate,
                                            const char* report_title,
                                            const char* output_directory,
                                            const char* report_file_base,
                                            const mlx_perf_compare_options* options,
                                            mlx_perf_comparison_summary* summary);
```

Same as `mlx_perf_compare_to_report`, with explicit options (`options` may be `NULL` for the defaults). Set `options->struct_size = sizeof(mlx_perf_compare_options)` and `options->allow_different_outputs = 1` to compare two jobs whose outputs differ in count, shape or dtype (the verdict is then labelled as a cost difference between different work, `output_agreement` is `null` in the JSON record, and `summary->max_absolute_output_difference` is `NaN`). Guide: [Comparing two implementations](../comparing-implementations.md#comparing-jobs-that-do-different-amounts-of-work).

### mlx_perf_measure_sweep_to_report

```c
int mlx_perf_measure_sweep_to_report(const mlx_perf_variant* points,
                                     size_t point_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     const mlx_perf_sweep_options* options,
                                     mlx_perf_sweep_point_summary* point_summaries);
```

Measures `point_count` named jobs in one interleaved scaling sweep where each round visits every point in rotated order (spreading thermal drift evenly across every point). Output counts, shapes and dtypes may differ across points by design. Writes `<output_directory>/<report_file_base>.html` (scaling chart + sortable summary table) and `<report_file_base>.json` (`"kind": "sweep"`). `options` and `point_summaries` may be `NULL`; when `point_summaries` is non-`NULL` it must hold `point_count` entries.

### mlx_perf_compare_procedures_to_report

```c
int mlx_perf_compare_procedures_to_report(const mlx_perf_procedure* baseline,
                                          const mlx_perf_procedure* candidate,
                                          const char* report_title,
                                          const char* output_directory,
                                          const char* report_file_base,
                                          mlx_perf_procedure_comparison_summary* summary);
```

Measures two procedures, code that evaluates any number of MLX graphs, each run whole: one warm-up and one observed run each, then 12 rounds with the order flipped every round. Writes `<report_file_base>.html` (the verdict, the hand-offs per run and the kernel launches by Metal function) and `<report_file_base>.json` (the [procedure comparison record](../measurement-file.md#the-procedure-comparison-record-kind-procedure_comparison)). Fails, writing nothing, when a callback returns non-zero or the names are unusable. `summary` may be `NULL`. Guide: [Comparing procedures](../comparing-procedures.md).

### mlx_perf_read_wired_memory

```c
int mlx_perf_read_wired_memory(mlx_perf_wired_memory* reading);
```

Reads the wired memory now into `reading`: the system's wired total and the wire limit, MLX's active memory and cache, and the derived "wired outside MLX" and room under the limit. Two system calls and MLX's two counters: cheap enough to call after every evaluation. Thread-safe. Fails when `reading` is `NULL` or the kernel refuses the read. Guide: [Wired memory](../wired-memory.md).

### mlx_perf_measure_wire_release_lag

```c
int mlx_perf_measure_wire_release_lag(uint64_t allocation_bytes, int repetition_count,
                                      mlx_perf_wire_release_lag* result);
```

Measures how long macOS keeps memory wired after MLX releases it, on this Mac. Each repetition waits for the wired total to settle (at most 3 s), allocates and evaluates `allocation_bytes` on the GPU, releases it and clears MLX's cache, then times from MLX's holding falling to the wired total falling by at least half the allocation (waiting at most 5 s). Prints progress with an ETA. `allocation_bytes` must be at least 4 and under 8 GiB; `repetition_count` at least 1. Run it with nothing else using MLX.

### mlx_perf_set_console_output

```c
void mlx_perf_set_console_output(int is_enabled);
```

`0` silences everything the library prints (progress and file lines on stdout, error lines on stderr); non-zero, the default, restores it. Process-wide and thread-safe. Failures still come back as return codes and through `mlx_perf_last_error()`.

### mlx_perf_install_launch_recorder

```c
int mlx_perf_install_launch_recorder(void);
```

Optional. Starts observing the kernel launches MLX encodes, so every kernel MLX compiles from then on is named in the launch records (`kernel_dispatches[].kernel_function_name` in the [measurement file](../measurement-file.md#nodes)). Call it before your program's first MLX evaluation. Without it the first profile starts the observer, and kernels compiled earlier are recorded unnamed, though their shapes are still recorded. It never changes what MLX computes. Returns `1` when observing, `0` when this GPU's Metal classes cannot be observed (launch records are then empty). Safe to call repeatedly.

### mlx_perf_doctor

```c
int mlx_perf_doctor(const char* extra_search_path,
                    mlx_perf_doctor_summary* summary_out,
                    char* report_buffer,
                    size_t report_buffer_size);
```

Searches standard local locations (plus `extra_search_path` when non-`NULL`) for prebuilt MLX prefixes, compares each release against the tested set, populates `summary_out` if non-`NULL`, and writes a formatted report and fix-it list into `report_buffer` (always NUL-terminated when `report_buffer_size > 0`, or printed via console output when `report_buffer` is `NULL`). Never reads `MLX_PREFIX` from the environment.

### mlx_perf_profile_exported_function_to_report

```c
int mlx_perf_profile_exported_function_to_report(
    const char* mlxfn_path,
    const char* inputs_safetensors_path,
    const char* variant_name,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    int compact_report,
    mlx_perf_job_summary* summary);
```

Imports an MLX exported function (`.mlxfn`) and optional materialized inputs from a safetensors file (`arg_0`, `arg_1`, ..., `kw_<name>`), profiles the replayed graph, and writes `<output_directory>/<report_file_base>.html` and `<report_file_base>.json`. `inputs_safetensors_path` and `summary` may be `NULL`. Non-zero `compact_report` drops per-node hover payloads from the embedded HTML graph store.

### mlx_perf_compare_exported_functions_to_report

```c
int mlx_perf_compare_exported_functions_to_report(
    const char* baseline_name,
    const char* baseline_mlxfn_path,
    const char* baseline_inputs_safetensors_path,
    const char* candidate_name,
    const char* candidate_mlxfn_path,
    const char* candidate_inputs_safetensors_path,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    int allow_different_outputs,
    int compact_report,
    mlx_perf_comparison_summary* summary);
```

Imports two MLX exported functions (`.mlxfn`) with optional materialized safetensors inputs, runs interleaved paired rounds, and writes the full comparison report bundle (`<report_file_base>.{html,json}` plus per-variant reports and measurement files) into `output_directory`. Input paths and `summary` may be `NULL`.

### mlx_perf_version

```c
const char* mlx_perf_version(void);
```

The library's version, `"MAJOR.MINOR.PATCH"`, as built. Compare it with `MLX_PERF_VERSION_STRING` to catch a header and an archive from different releases. Static storage: never free it.

### mlx_perf_last_error

```c
const char* mlx_perf_last_error(void);
```

The last failure's message on the calling thread, or `""` if none. Valid until the next `mlx_perf_*` call on the same thread. Every message is listed in [Troubleshooting](../troubleshooting.md).

### mlx_perf_begin_host_span

```c
void mlx_perf_begin_host_span(const char* span_name);
```

Starts a lightweight thread-local host timing marker (e.g. `"storage_read"`, `"host_routing"`) inside a graph builder or multi-stage round. Zero-cost no-op when no profiler scope is active on the calling thread.

### mlx_perf_end_host_span

```c
void mlx_perf_end_host_span(void);
```

Closes the most recently started host span on the calling thread. Safe no-op when no span or recording scope is active.

### mlx_perf_record_host_span_io

```c
void mlx_perf_record_host_span_io(uint64_t bytes_read,
                                  uint64_t bytes_written,
                                  uint32_t io_operation_count);
```

Attaches storage I/O byte and syscall counts to the calling thread's innermost active host span (or emits an instantaneous `"storage_io"` span when called inside an active whole-process timeline, round, or observed-procedure scope without an open span). `io_operation_count == 0` defaults to `1` operation when bytes are non-zero. Zero-cost no-op outside an active profiler scope.

### mlx_perf_procedure_mark_step

```c
void mlx_perf_procedure_mark_step(const char* optional_step_label);
```

Marks the completion of one logical step inside a procedure's `run` callback (for example, at the end of each decode step in a generation loop), recording per-step elapsed duration, command buffers, kernel launches, blocking waits, and MLX active/cache memory on the observed pass. `optional_step_label` may be `NULL` for default `"step_<index>"` naming. Zero-cost no-op during the 12 judged rounds and outside procedure comparisons.

### mlx_perf_round_create

```c
mlx_perf_round* mlx_perf_round_create(const char* round_name);
```

Creates a multi-stage round profiler handle for tracking GPU busy time, host stalls, blocking waits, and repeated heavyweight projections across multiple evaluations in one serving round. Returns `NULL` on failure.

### mlx_perf_round_begin_stage

```c
int mlx_perf_round_begin_stage(mlx_perf_round* round, const char* stage_name);
```

Opens a named stage inside `round` (closing any previously open stage). Returns `0` on success.

### mlx_perf_round_end_stage

```c
int mlx_perf_round_end_stage(mlx_perf_round* round);
```

Closes the currently open stage inside `round`. Returns `0` on success.

### mlx_perf_round_finish_to_report

```c
int mlx_perf_round_finish_to_report(mlx_perf_round* round,
                                    const char* report_title,
                                    const char* output_directory,
                                    const char* report_file_base,
                                    mlx_perf_round_summary* summary_out);
```

Finishes `round`, writes `<output_directory>/<report_file_base>.html` and `.json`, and fills `summary_out` when non-`NULL`. Returns `0` on success.

### mlx_perf_round_destroy

```c
void mlx_perf_round_destroy(mlx_perf_round* round);
```

Frees a round handle created by `mlx_perf_round_create`. Passing `NULL` is a no-op.

### mlx_perf_diff_measurement_files

```c
int mlx_perf_diff_measurement_files(const char* baseline_json_path,
                                    const char* candidate_json_path,
                                    const char* report_title,
                                    const char* output_directory,
                                    const char* report_file_base,
                                    double relative_threshold,
                                    double absolute_threshold_us,
                                    mlx_perf_profile_diff_summary* summary_out);
```

Compares two schema-v2 measurement JSON files and writes `<output_directory>/<report_file_base>.json`, `.html`, and `.md`. Non-positive threshold arguments fall back to defaults (`0.03` relative, `25.0` µs absolute). `summary_out` may be `NULL`. Returns `0` on success.

### mlx_perf_audit_multi_row_scaling

```c
int mlx_perf_audit_multi_row_scaling(const char* base_json_path,
                                     const char* wide_json_path,
                                     int base_row_count,
                                     int wide_row_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     mlx_perf_multi_row_audit_summary* summary_out);
```

Compares an `M = base_row_count` capture against an `M = wide_row_count` capture to detect linear weight re-read scaling and multi-row fused-kernel fallbacks, writing `<output_directory>/<report_file_base>.json` and `.html`. `summary_out` may be `NULL`. Returns `0` on success.

### mlx_perf_simulate_speculative_plan_to_report

```c
int mlx_perf_simulate_speculative_plan_to_report(
    const mlx_perf_speculative_plan_input* input,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    mlx_perf_speculative_plan_summary* summary_out);
```

Evaluates the analytical speculative decoding cost model across draft depths `0..D_max`, solves the exact auto-park break-even acceptance rate, ranks component sensitivities, and writes `<output_directory>/<report_file_base>.json` and `.html`. `summary_out` may be `NULL`. Returns `0` on success.

### mlx_perf_find_crossover_to_report

```c
int mlx_perf_find_crossover_to_report(const char* parameter_name,
                                      double range_low,
                                      double range_high,
                                      double min_step,
                                      mlx_perf_build_graph_for_param_fn baseline_builder,
                                      void* baseline_payload,
                                      mlx_perf_build_graph_for_param_fn candidate_builder,
                                      void* candidate_payload,
                                      const char* report_title,
                                      const char* output_directory,
                                      const char* report_file_base,
                                      mlx_perf_crossover_summary* summary_out);
```

Runs a bracketed binary interleaved comparison search over `[range_low, range_high]` to locate the break-even crossover interval where the candidate flips from slower to faster than the baseline, writing `<output_directory>/<report_file_base>.json` and `.html`. `summary_out` may be `NULL`. Returns `0` on success.

### mlx_perf_sweep_kernel_variants_to_report

```c
int mlx_perf_sweep_kernel_variants_to_report(
    const mlx_perf_variant* baseline,
    const mlx_perf_variant* candidates,
    size_t candidate_count,
    int round_count,
    double max_allowed_output_difference,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    mlx_perf_kernel_variant_sweep_summary* summary_out);
```

Runs an interleaved template-parameter sweep over `baseline` plus `candidate_count` candidate variants, checks output agreement against `baseline`, annotates barrier-vs-SRAM tradeoffs, and writes `<output_directory>/<report_file_base>.json` and `.html`. `summary_out` may be `NULL`. Returns `0` on success.

### mlx_perf_map_2d_regime_to_report

```c
int mlx_perf_map_2d_regime_to_report(const char* x_parameter_name,
                                     const double* x_values,
                                     size_t x_count,
                                     const char* y_parameter_name,
                                     const double* y_values,
                                     size_t y_count,
                                     const mlx_perf_2d_variant* variants,
                                     size_t variant_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     const mlx_perf_regime_map_options* options,
                                     mlx_perf_regime_map_summary* summary_out);
```

Maps the fastest variant across a 2D parameter grid (`x_values[0..x_count-1]` × `y_values[0..y_count-1]`, both strictly increasing) using coarse-to-fine adaptive frontier sampling, synthesizes a piecewise dispatch table, and writes `<output_directory>/<report_file_base>.json` (`"kind": "regime_map_2d"`) and `.html`. `options` and `summary_out` may be `NULL`. Returns `0` on success.

## Types

### mlx_perf_build_graph_fn

```c
typedef int (*mlx_perf_build_graph_fn)(mlx_vector_array fresh_outputs,
                                       void* builder_payload);
```

Your callback. It must append the outputs of a **fresh, unevaluated** graph to `fresh_outputs` and return `0`. `builder_payload` is passed through untouched. The library creates and frees `fresh_outputs`; MLX-C copies a handle on append. Contract in full: [The callback contract](../profiling-a-job.md#the-callback-contract).

### mlx_perf_build_graph_for_round_fn

```c
typedef int (*mlx_perf_build_graph_for_round_fn)(mlx_vector_array fresh_outputs,
                                                 int round_index,
                                                 void* builder_payload);
```

Optional round-indexed graph builder. Receives `round_index` (`0, 1, 2, ...` for timed rounds, `-1` for non-round passes such as stream discovery, warm-up, timeline and serial) so callers rotating weight sets across rounds need no hidden mutable counter.

### mlx_perf_job_summary

```c
typedef struct mlx_perf_job_summary {
  double job_wall_median_us;
  double job_wall_min_us;
  double job_wall_max_us;
  double timeline_wall_us;
  double sum_of_stages_us;
  double measured_gpu_execution_us;
  double cross_stream_stall_us;
  int executed_node_count;
  int gpu_measured_node_count;
  int stream_count;
} mlx_perf_job_summary;
```

| Field | Meaning |
|---|---|
| `job_wall_median_us`, `job_wall_min_us`, `job_wall_max_us` | the uninstrumented job duration over 7 warm runs: the number to quote |
| `timeline_wall_us` | the instrumented timeline pass, first issue to last completion; longer than the job duration by design |
| `sum_of_stages_us` | the serial pass: every node run alone and synchronised, summed |
| `measured_gpu_execution_us` | GPU execution summed over the nodes, from the GPU's own timestamps (Metal command buffers, or CUPTI on CUDA) |
| `cross_stream_stall_us` | time streams waited on each other's data, summed (can exceed the wall when streams stall at once) |
| `executed_node_count`, `gpu_measured_node_count`, `stream_count` | counts |

72 bytes. Mirrors in other languages must match it field for field.

### mlx_perf_variant

```c
typedef struct mlx_perf_variant {
  const char* variant_name;
  mlx_perf_build_graph_fn build_graph;
  void* builder_payload;
} mlx_perf_variant;
```

One implementation in a comparison. `variant_name` becomes part of file names: non-empty, no `/`, and different from the other variant's ignoring case.

### mlx_perf_kernel_work_declaration

```c
typedef struct mlx_perf_kernel_work_declaration {
  const char* kernel_name;
  int has_bytes_read;
  uint64_t bytes_read;
  int has_bytes_written;
  uint64_t bytes_written;
  int has_arithmetic_operations;
  double arithmetic_operations;
} mlx_perf_kernel_work_declaration;
```

Caller-declared bytes and arithmetic for one custom kernel (`CustomKernel`). `kernel_name` matches either MLX's full captured `kernel_name` or the author's bare kernel name after `"custom_kernel_"`. Each `has_*` flag decides whether that field overrides the profiler's inferred value.

### mlx_perf_kernel_work_fn

```c
typedef int (*mlx_perf_kernel_work_fn)(
    const char* kernel_name,
    const int* output_shape,
    size_t output_ndim,
    mlx_perf_kernel_work_declaration* declaration_out,
    void* callback_payload);
```

Optional callback invoked per `CustomKernel` node during roofline attribution. Return non-zero after populating `declaration_out` to override the node's work; return `0` to fall back to static declarations or inferred work.

### mlx_perf_profile_options

```c
typedef struct mlx_perf_profile_options {
  size_t struct_size;
  const mlx_perf_kernel_work_declaration* kernel_work_declarations;
  size_t kernel_work_declaration_count;
  mlx_perf_kernel_work_fn kernel_work_callback;
  void* kernel_work_callback_payload;
  int cold_memory;
  mlx_perf_build_graph_for_round_fn build_graph_for_round;
  mlx_perf_advisor_finding_fn advisor_finding_callback;
  void* advisor_finding_callback_payload;
  mlx_perf_advisor_summary* advisor_summary_out;
  int compact_report;
  int forbid_mid_build_eval;
} mlx_perf_profile_options;
```

Options for `mlx_perf_profile_to_report_with_options` and `mlx_perf_profile_to_measurements_with_options`. Zero-initialize and set `struct_size = sizeof(mlx_perf_profile_options)`. Non-zero `cold_memory` runs an untimed >SLC memory sweep before each timed round and before the timeline pass; `build_graph_for_round`, when non-`NULL`, receives the round index; `advisor_finding_callback` and `advisor_summary_out`, when non-`NULL`, receive the in-memory Plan Advisor results without reparsing the JSON file; non-zero `compact_report` drops per-node hover payloads from the embedded HTML graph store while keeping stages, timelines, advisor, and summary intact for archival reports; non-zero `forbid_mid_build_eval` fails immediately if `build_graph` triggers any GPU submission or blocking evaluation before returning `fresh_outputs`.

### mlx_perf_advisor_finding

```c
typedef struct mlx_perf_advisor_finding {
  const char* rule_id;
  const char* category;
  const char* kernel_family;
  int severity;
  double estimated_savings_us;
  uint64_t estimated_savings_bytes;
  const char* title;
  const char* summary;
  const char* recommendation;
  size_t node_count;
  int grouped;
  size_t group_size;
} mlx_perf_advisor_finding;
```

Read-only view of one Plan Advisor finding returned by `mlx_perf_last_advisor_finding` or passed to `mlx_perf_advisor_finding_fn`. `severity` is one of the `MLX_PERF_ADVISOR_SEVERITY_*` constants.

### mlx_perf_advisor_summary

```c
typedef struct mlx_perf_advisor_summary {
  size_t advisor_finding_count;
  size_t grouped_finding_count;
  size_t high_impact_finding_count;
  size_t warning_finding_count;
  size_t info_finding_count;
} mlx_perf_advisor_summary;
```

Aggregate Plan Advisor finding counts for a profile run.

### mlx_perf_advisor_finding_fn

```c
typedef void (*mlx_perf_advisor_finding_fn)(const mlx_perf_advisor_finding* finding,
                                            void* callback_payload);
```

Optional callback invoked once per ranked Plan Advisor finding during profiling.

### mlx_perf_compare_options

```c
typedef struct mlx_perf_compare_options {
  size_t struct_size;
  int allow_different_outputs;
  const mlx_perf_kernel_work_declaration* kernel_work_declarations;
  size_t kernel_work_declaration_count;
  mlx_perf_kernel_work_fn kernel_work_callback;
  void* kernel_work_callback_payload;
  int cold_memory;
  mlx_perf_build_graph_for_round_fn baseline_build_graph_for_round;
  mlx_perf_build_graph_for_round_fn candidate_build_graph_for_round;
  int compact_report;
  int forbid_mid_build_eval;
} mlx_perf_compare_options;
```

Options for `mlx_perf_compare_to_report_with_options`. Zero-initialize the struct and set `struct_size = sizeof(mlx_perf_compare_options)` so future library releases can append fields without breaking compiled callers. Non-zero `allow_different_outputs` skips the output count, shape and dtype guard so two jobs that do different amounts of work can be compared. Custom-kernel work declarations, `cold_memory` and round-indexed builders apply to the paired rounds. Non-zero `compact_report` drops per-node hover payloads from the embedded HTML graph stores while keeping stages, timelines, and verdicts intact. Non-zero `forbid_mid_build_eval` fails immediately if either variant's `build_graph` triggers any GPU submission or blocking evaluation before returning `fresh_outputs`.

### mlx_perf_sweep_options

```c
typedef struct mlx_perf_sweep_options {
  size_t struct_size;
  int round_count;
  int cold_memory;
  const mlx_perf_kernel_work_declaration* kernel_work_declarations;
  size_t kernel_work_declaration_count;
  mlx_perf_kernel_work_fn kernel_work_callback;
  void* kernel_work_callback_payload;
} mlx_perf_sweep_options;
```

Options for `mlx_perf_measure_sweep_to_report`. Zero-initialize and set `struct_size = sizeof(mlx_perf_sweep_options)`. `round_count == 0` defaults to 12 rotated interleaved rounds; non-zero `cold_memory` runs an untimed >SLC sweep before every timed round; custom-kernel work declarations apply to every point.

### mlx_perf_sweep_point_summary

```c
typedef struct mlx_perf_sweep_point_summary {
  double job_wall_median_us;
  double job_wall_min_us;
  double job_wall_max_us;
  double gpu_span_median_us;
  double host_submission_median_us;
  double data_movement_share;
  double arithmetic_share;
  double ratio_vs_baseline;
  double delta_vs_previous_us;
} mlx_perf_sweep_point_summary;
```

One sweep point's headline scaling figures. Unjudged shares, ratios against a zero baseline, and `delta_vs_previous_us` on point `0` are `NaN`.

### mlx_perf_metric_comparison

```c
typedef struct mlx_perf_metric_comparison {
  double baseline_median_us;
  double baseline_min_us;
  double baseline_max_us;
  double baseline_lower_quartile_us;
  double baseline_upper_quartile_us;
  double candidate_median_us;
  double candidate_min_us;
  double candidate_max_us;
  double candidate_lower_quartile_us;
  double candidate_upper_quartile_us;
  double median_difference_us;
  double difference_interval_low_us;
  double difference_interval_high_us;
  double difference_interval_coverage;
  double sign_test_p_value;
  double relative_difference;
  int verdict;
  int rounds_candidate_faster;
  int round_count;
} mlx_perf_metric_comparison;
```

One metric across the paired rounds, in microseconds. `median_difference_us` is the median per-round candidate − baseline: negative means the candidate took less time. `difference_interval_low_us` to `difference_interval_high_us` is the distribution-free interval for that median, with `difference_interval_coverage` (0.961 for 12 rounds). `sign_test_p_value` is the exact two-sided sign test over the non-zero per-round differences. `relative_difference` is `median_difference_us` over the baseline median. `verdict` is one of the `MLX_PERF_VERDICT_*` constants. `rounds_candidate_faster` of `round_count` counts the rounds the candidate won. 144 bytes.

### mlx_perf_comparison_summary

```c
typedef struct mlx_perf_comparison_summary {
  mlx_perf_job_summary baseline;
  mlx_perf_job_summary candidate;
  mlx_perf_metric_comparison job_wall;
  mlx_perf_metric_comparison gpu_span;
  mlx_perf_metric_comparison host_submission;
  double max_absolute_output_difference;
} mlx_perf_comparison_summary;
```

`job_wall` is the job's uninstrumented duration (the headline), `gpu_span` the GPU time from the job's first command buffer's start to its last one's end summed over streams, `host_submission` the host time inside the job's `async_eval`. `max_absolute_output_difference` is the largest element-wise difference between the two variants' outputs, computed in float32, or `NaN` when any difference is not finite; it is reported, not judged. 584 bytes.

### mlx_perf_procedure_step_fn

```c
typedef int (*mlx_perf_procedure_step_fn)(void* procedure_payload);
```

A procedure's `prepare` or `run` callback. Return `0` on success; any other value stops the comparison with `procedure <name>: run returned <n>` (or `prepare returned <n>`).

### mlx_perf_procedure

```c
typedef struct mlx_perf_procedure {
  const char* procedure_name;
  mlx_perf_procedure_step_fn prepare;
  mlx_perf_procedure_step_fn run;
  void* procedure_payload;
} mlx_perf_procedure;
```

One procedure in a procedure comparison. `run` is measured from its start until every command buffer it committed has completed. `prepare` (may be `NULL`) runs before every run, untimed; evaluate what it creates before returning, so that work is not left to the timed run. Both are called on the calling thread with `procedure_payload`; `run` may hand its MLX work to other threads, since everything the process submits to the GPU while it runs is counted as its own. `procedure_name` follows the rules of `variant_name`. 32 bytes.

### mlx_perf_procedure_summary

```c
typedef struct mlx_perf_procedure_summary {
  double median_command_buffer_count;
  double median_blocking_wait_count;
  double median_blocking_wait_us;
  int kernel_launch_count;
  int launches_unable_to_fill_gpu;
} mlx_perf_procedure_summary;
```

One procedure's hand-offs: the medians over the 12 rounds of its command buffers, its blocking waits (evaluations and synchronizes that stopped the host until the GPU finished) and the host time they took. `kernel_launch_count` is from the observed run; `launches_unable_to_fill_gpu` counts its launches with fewer threadgroups than GPU cores, or is `-1` when the core count is unknown. 32 bytes.

### mlx_perf_procedure_comparison_summary

```c
typedef struct mlx_perf_procedure_comparison_summary {
  mlx_perf_procedure_summary baseline;
  mlx_perf_procedure_summary candidate;
  mlx_perf_metric_comparison duration;
  mlx_perf_metric_comparison gpu_busy;
  mlx_perf_metric_comparison gpu_idle;
  mlx_perf_memory_comparison peak_mlx_active_added;
  mlx_perf_memory_comparison mlx_held_change;
  mlx_perf_memory_comparison system_wired_at_end;
  int baseline_rounds_crossing_wire_limit;
  int candidate_rounds_crossing_wire_limit;
  int baseline_rounds_with_compression;
  int candidate_rounds_with_compression;
} mlx_perf_procedure_comparison_summary;
```

`duration` is the run until its GPU work completed (the headline), `gpu_busy` the time inside it when at least one of its command buffers was on the GPU, `gpu_idle` the rest: the GPU waiting on the host. The three memory comparisons are judged on the same rounds, from figures read just before and just after each run. `peak_mlx_active_added` is MLX's peak active memory during the run less its active memory at the start. `mlx_held_change` is MLX's active memory plus cache at the end less at the start. `system_wired_at_end` is the system's wired total as the run ended. The four counts say in how many of the 12 rounds each side's run crossed the wire limit (the kernel refused wire requests over it, or the wired total ended over it) and saw the system compress memory (any program's). 704 bytes; 0.5.0's was 496.

### mlx_perf_memory_comparison

```c
typedef struct mlx_perf_memory_comparison {
  double baseline_median_bytes;
  double candidate_median_bytes;
  double median_difference_bytes;
  double difference_interval_low_bytes;
  double difference_interval_high_bytes;
  double relative_difference;
  int verdict;
  int rounds_candidate_less;
  int round_count;
} mlx_perf_memory_comparison;
```

One memory figure across the paired rounds, in bytes, judged like time: lower is better. `median_difference_bytes` is the median per-round candidate − baseline, negative when the candidate used less; the interval and `verdict` work exactly as in `mlx_perf_metric_comparison`, where `MLX_PERF_VERDICT_CANDIDATE_FASTER` means the candidate used less. 64 bytes.

### mlx_perf_wired_memory

```c
typedef struct mlx_perf_wired_memory {
  uint64_t system_wired_bytes;
  uint64_t wire_limit_bytes;
  uint64_t mlx_active_bytes;
  uint64_t mlx_cache_bytes;
  int64_t wired_outside_mlx_bytes;
  int64_t wire_headroom_bytes;
} mlx_perf_wired_memory;
```

One reading. `system_wired_bytes` is `vm.page_wired_count` times the page size; `wire_limit_bytes` is `vm.global_user_wire_limit`, or 0 when unknown. `wired_outside_mlx_bytes` is the wired total less MLX's active memory and cache (it may be negative); `wire_headroom_bytes` is the limit less the wired total, or 0 when the limit is unknown. 48 bytes.

### mlx_perf_wire_release_lag

```c
typedef struct mlx_perf_wire_release_lag {
  uint64_t allocation_bytes;
  uint64_t wire_limit_bytes;
  int64_t median_wired_rise_bytes;
  double median_release_lag_us;
  double largest_release_lag_us;
  int repetition_count;
  int resolved_count;
} mlx_perf_wire_release_lag;
```

The probe's result. `allocation_bytes` is the size measured, rounded down to whole float32 elements. `median_wired_rise_bytes` is how far the wired total rose while the allocation was held. The lags are over the `resolved_count` repetitions whose un-wiring was seen in time, `NaN` when none was. 48 bytes.

### mlx_perf_round

```c
typedef struct mlx_perf_round mlx_perf_round;
```

Opaque handle for multi-stage round profiling, created by `mlx_perf_round_create` and freed by `mlx_perf_round_destroy`.

### mlx_perf_round_summary

```c
typedef struct mlx_perf_round_summary {
  double round_wall_us;
  double total_gpu_busy_us;
  double total_gpu_idle_us;
  double gpu_utilization_share;
  double total_blocking_wait_us;
  int stage_count;
  int command_buffer_count;
  int repeated_projection_count;
} mlx_perf_round_summary;
```

Headline figures returned by `mlx_perf_round_finish_to_report`: total wall time, union GPU busy time, GPU idle gap, GPU utilization share, blocking host wait time, stage count, command buffer count, and repeated heavyweight projection warnings.

### mlx_perf_profile_diff_summary

```c
typedef struct mlx_perf_profile_diff_summary {
  int overall_verdict;
  double job_wall_delta_us;
  double gpu_execution_delta_us;
  int executed_node_count_delta;
  int regressed_group_count;
  int improved_group_count;
  int resolved_finding_count;
  int new_finding_count;
} mlx_perf_profile_diff_summary;
```

Headline summary returned by `mlx_perf_diff_measurement_files`. `overall_verdict` is `-1` (faster), `0` (unchanged), or `1` (regressed).

### mlx_perf_multi_row_audit_summary

```c
typedef struct mlx_perf_multi_row_audit_summary {
  int base_executed_node_count;
  int wide_executed_node_count;
  int vanished_custom_kernel_count;
  int finding_count;
} mlx_perf_multi_row_audit_summary;
```

Headline counts returned by `mlx_perf_audit_multi_row_scaling`.

### mlx_perf_speculative_plan_input

```c
typedef struct mlx_perf_speculative_plan_input {
  double plain_decode_1_us;
  const double* verify_latency_by_rows_us;
  size_t verify_latency_count;
  double draft_step_us;
  double kept_row_sync_us;
  const double* conditional_acceptance_probs;
  size_t conditional_acceptance_count;
  double uniform_acceptance_probability;
} mlx_perf_speculative_plan_input;
```

Measured component timings and acceptance probabilities passed into `mlx_perf_simulate_speculative_plan_to_report`.

### mlx_perf_speculative_plan_summary

```c
typedef struct mlx_perf_speculative_plan_summary {
  int optimal_depth;
  int recommended_verify_width_cap;
  int should_auto_park;
  double plain_decode_tokens_per_second;
  double optimal_tokens_per_second;
  double speedup_vs_plain_decode;
  double break_even_acceptance_probability;
} mlx_perf_speculative_plan_summary;
```

Headline frontier metrics returned by `mlx_perf_simulate_speculative_plan_to_report`.

### mlx_perf_build_graph_for_param_fn

```c
typedef int (*mlx_perf_build_graph_for_param_fn)(mlx_vector_array fresh_outputs,
                                                 double parameter_value,
                                                 void* builder_payload);
```

Parameterized graph builder callback used by `mlx_perf_find_crossover_to_report`.

### mlx_perf_crossover_summary

```c
typedef struct mlx_perf_crossover_summary {
  int status;
  int probe_count;
  double last_baseline_win;
  double first_candidate_win;
} mlx_perf_crossover_summary;
```

Headline bracket summary returned by `mlx_perf_find_crossover_to_report`. `status` is `0` (found), `1` (candidate always faster), `2` (candidate always slower), or `3` (inconclusive endpoints).

### mlx_perf_kernel_variant_sweep_summary

```c
typedef struct mlx_perf_kernel_variant_sweep_summary {
  int variant_count;
  int winning_index;
  double best_speedup_vs_baseline;
} mlx_perf_kernel_variant_sweep_summary;
```

Headline ranking summary returned by `mlx_perf_sweep_kernel_variants_to_report`.

### mlx_perf_doctor_summary

```c
typedef struct mlx_perf_doctor_summary {
  int candidate_count;
  int ready_candidate_count;
  int tested_candidate_count;
  int has_recommended_prefix;
} mlx_perf_doctor_summary;
```

Counts of discovered, ready, and tested MLX prefixes returned by `mlx_perf_doctor`.

### mlx_perf_build_graph_for_2d_fn

```c
typedef int (*mlx_perf_build_graph_for_2d_fn)(mlx_vector_array fresh_outputs,
                                              double x_value,
                                              double y_value,
                                              void* builder_payload);
```

Two-parameter graph builder callback used by `mlx_perf_map_2d_regime_to_report`.

### mlx_perf_2d_variant

```c
typedef struct mlx_perf_2d_variant {
  const char* variant_name;
  mlx_perf_build_graph_for_2d_fn build_graph;
  void* builder_payload;
} mlx_perf_2d_variant;
```

One candidate implementation passed into `mlx_perf_map_2d_regime_to_report`.

### mlx_perf_regime_map_options

```c
typedef struct mlx_perf_regime_map_options {
  size_t struct_size;
  int round_count;
  int screening_round_count;
  int disable_adaptive_sampling;
  int allow_different_outputs;
  double max_allowed_output_difference;
} mlx_perf_regime_map_options;
```

Size-versioned options for `mlx_perf_map_2d_regime_to_report`. Zero-initialize and set `struct_size = sizeof(mlx_perf_regime_map_options)`. `round_count == 0` defaults to `12` full frontier rounds; `screening_round_count == 0` defaults to `min(4, round_count)`; `disable_adaptive_sampling == 0` enables coarse-to-fine frontier sampling by default.

### mlx_perf_regime_map_summary

```c
typedef struct mlx_perf_regime_map_summary {
  int variant_count;
  int total_cell_count;
  int evaluated_cell_count;
  int frontier_cell_count;
  int interpolated_cell_count;
  int dispatch_rule_count;
} mlx_perf_regime_map_summary;
```

Headline cell-evaluation and synthesized dispatch-rule counts returned by `mlx_perf_map_2d_regime_to_report`.

## Constants

### Verdicts

```c
enum {
  MLX_PERF_VERDICT_CANDIDATE_FASTER = -1,
  MLX_PERF_VERDICT_WITHIN_SPREAD = 0,
  MLX_PERF_VERDICT_CANDIDATE_SLOWER = 1
};
```

The value of `mlx_perf_metric_comparison.verdict`. Lower time is better. `MLX_PERF_VERDICT_CANDIDATE_FASTER` only when the whole interval for the median per-round difference lies below zero (the candidate won at least 10 of 12 rounds); `MLX_PERF_VERDICT_CANDIDATE_SLOWER` when it lies above; otherwise `MLX_PERF_VERDICT_WITHIN_SPREAD`, which means no result. Two identical variants are called different less than 4% of the time per metric.

### Advisor severities

```c
enum {
  MLX_PERF_ADVISOR_SEVERITY_INFO = 0,
  MLX_PERF_ADVISOR_SEVERITY_WARNING = 1,
  MLX_PERF_ADVISOR_SEVERITY_HIGH_IMPACT = 2
};
```

The value of `mlx_perf_advisor_finding.severity`.

### Version macros

```c
#define MLX_PERF_VERSION_MAJOR 0
#define MLX_PERF_VERSION_MINOR 10
#define MLX_PERF_VERSION_PATCH 0
#define MLX_PERF_VERSION_STRING "0.10.0"
```

From `mlx_perf/mlx_perf_version.h`, generated from the project version, so the header, the library and the installed package agree. Before 1.0, a minor version may change the C API; the release notes say how.
