/*
 * mlx_perf C API: the measurement and Spark-style report of this repository,
 * callable from any language that speaks MLX-C (e.g. Rust via mlx-bridge).
 *
 * The caller describes its job as a callback that appends a FRESH, unevaluated
 * graph's outputs to a vector it is handed; the library calls it once per
 * graph it needs (11 times for one profile: stream discovery, warm-up, 7
 * job-wall samples, timeline, serial; more per variant in a comparison),
 * and writes `<output_directory>/<report_file_base>.html` plus the same
 * measurement as data in `<report_file_base>.json` (one record per node,
 * in execution order; schema in docs/measurement-file.md). Callers that only
 * want the data use mlx_perf_profile_to_measurements. Results come back as
 * files plus the plain summary struct, so no result arrays and no ownership
 * cross the boundary.
 *
 * Ownership never crosses the boundary: the library creates and frees the
 * vector; the callback only appends (MLX-C copies array handles on append).
 * Errors never unwind across it either: every entry point returns 0 on
 * success, non-zero on failure, with mlx_perf_last_error() describing it.
 *
 * Link exactly one MLX into the final binary: libmlx_perf.a carries only
 * this library's objects and resolves MLX/MLX-C symbols from the same
 * prebuilt prefix the caller links.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "mlx/c/vector.h"
#include "mlx_perf/mlx_perf_version.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Appends a fresh graph's output arrays to `fresh_outputs`; returns 0 on
 * success. `builder_payload` is passed through untouched. */
typedef int (*mlx_perf_build_graph_fn)(mlx_vector_array fresh_outputs,
                                       void* builder_payload);

/* Optional round-indexed graph builder (#66): receives `round_index`
 * (0, 1, 2, ... for timed rounds, -1 for non-round passes such as stream
 * discovery, warm-up, timeline and serial) so callers rotating distinct
 * weight buffers across rounds need no hidden counter state. */
typedef int (*mlx_perf_build_graph_for_round_fn)(mlx_vector_array fresh_outputs,
                                                 int round_index,
                                                 void* builder_payload);

/* Headline numbers, in microseconds unless named otherwise. */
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

/* Caller-declared data movement and arithmetic for one custom kernel (#65).
 * `kernel_name` matches either MLX's full captured kernel name or the author's
 * bare kernel name after "custom_kernel_". Each `has_*` flag selects whether
 * that field overrides MLX's inferred value (0 leaves it inferred). */
typedef struct mlx_perf_kernel_work_declaration {
  const char* kernel_name;
  int has_bytes_read;
  uint64_t bytes_read;
  int has_bytes_written;
  uint64_t bytes_written;
  int has_arithmetic_operations;
  double arithmetic_operations;
} mlx_perf_kernel_work_declaration;

/* Optional callback invoked for each CustomKernel node during roofline
 * attribution. Return non-zero after filling `declaration_out` to override
 * the node's work; return 0 to fall back to static declarations or inferred
 * work. */
typedef int (*mlx_perf_kernel_work_fn)(
    const char* kernel_name,
    const int* output_shape,
    size_t output_ndim,
    mlx_perf_kernel_work_declaration* declaration_out,
    void* callback_payload);

/* Severity values for mlx_perf_advisor_finding.severity (#103). */
enum {
  MLX_PERF_ADVISOR_SEVERITY_INFO = 0,
  MLX_PERF_ADVISOR_SEVERITY_WARNING = 1,
  MLX_PERF_ADVISOR_SEVERITY_HIGH_IMPACT = 2
};

/* Read-only view of one Plan Advisor finding (#103). UTF-8 string pointers
 * stay valid during an advisor callback or until the next profile call on the
 * calling thread. Never freed by the caller. */
typedef struct mlx_perf_advisor_finding {
  const char* rule_id;
  const char* category;
  const char* kernel_family;
  int severity; /* an MLX_PERF_ADVISOR_SEVERITY_* value */
  double estimated_savings_us;
  uint64_t estimated_savings_bytes;
  const char* title;
  const char* summary;
  const char* recommendation;
  size_t node_count;
  int grouped;
  size_t group_size;
} mlx_perf_advisor_finding;

/* Aggregate Plan Advisor counts for one profile run (#103). */
typedef struct mlx_perf_advisor_summary {
  size_t advisor_finding_count;
  size_t grouped_finding_count;
  size_t high_impact_finding_count;
  size_t warning_finding_count;
  size_t info_finding_count;
} mlx_perf_advisor_summary;

/* Optional callback invoked once per ranked Plan Advisor finding during
 * profiling (#103). `finding` and its strings are valid for the call. */
typedef void (*mlx_perf_advisor_finding_fn)(const mlx_perf_advisor_finding* finding,
                                            void* callback_payload);

/* Options for mlx_perf_profile_to_report_with_options and
 * mlx_perf_profile_to_measurements_with_options. Always zero-initialize and
 * set `struct_size = sizeof(mlx_perf_profile_options)` so newer library
 * releases can append fields without breaking compiled callers. */
typedef struct mlx_perf_profile_options {
  size_t struct_size;
  const mlx_perf_kernel_work_declaration* kernel_work_declarations;
  size_t kernel_work_declaration_count;
  mlx_perf_kernel_work_fn kernel_work_callback;
  void* kernel_work_callback_payload;
  /* Non-zero runs an untimed >SLC memory sweep before every timed round and
   * before the timeline pass so small jobs start cold in unified memory (#66). */
  int cold_memory;
  /* Optional round-indexed graph builder; when non-NULL, called instead of
   * `build_graph` with the timed round index (or -1 for non-round passes). */
  mlx_perf_build_graph_for_round_fn build_graph_for_round;
  /* Optional callback invoked once per ranked Plan Advisor finding (#103). */
  mlx_perf_advisor_finding_fn advisor_finding_callback;
  void* advisor_finding_callback_payload;
  /* Optional output filled with aggregate Plan Advisor counts (#103). */
  mlx_perf_advisor_summary* advisor_summary_out;
  /* Non-zero drops per-node hover payloads from the embedded HTML graph store
   * while keeping stages, timelines, advisor, and summary intact (#100). */
  int compact_report;
  /* Non-zero fails immediately if `build_graph` triggers a GPU evaluation or
   * blocking wait before returning `fresh_outputs` (#125). */
  int forbid_mid_build_eval;
} mlx_perf_profile_options;

/* Measures the job and writes its HTML report and its measurement file
 * (`<report_file_base>.json`). `summary` may be NULL. */
int mlx_perf_profile_to_report(mlx_perf_build_graph_fn build_graph,
                               void* builder_payload,
                               const char* variant_name,
                               const char* report_title,
                               const char* output_directory,
                               const char* report_file_base,
                               mlx_perf_job_summary* summary);

/* Same as mlx_perf_profile_to_report, with explicit options (`options` may be
 * NULL for the defaults). */
int mlx_perf_profile_to_report_with_options(mlx_perf_build_graph_fn build_graph,
                                            void* builder_payload,
                                            const char* variant_name,
                                            const char* report_title,
                                            const char* output_directory,
                                            const char* report_file_base,
                                            const mlx_perf_profile_options* options,
                                            mlx_perf_job_summary* summary);

/* Measures the job and writes only its measurement file,
 * `<output_directory>/<measurements_file_base>.json`: no DOT, SVG or HTML.
 * `summary` may be NULL. */
int mlx_perf_profile_to_measurements(mlx_perf_build_graph_fn build_graph,
                                     void* builder_payload,
                                     const char* variant_name,
                                     const char* output_directory,
                                     const char* measurements_file_base,
                                     mlx_perf_job_summary* summary);

/* Same as mlx_perf_profile_to_measurements, with explicit options (`options`
 * may be NULL for the defaults). */
int mlx_perf_profile_to_measurements_with_options(mlx_perf_build_graph_fn build_graph,
                                                  void* builder_payload,
                                                  const char* variant_name,
                                                  const char* output_directory,
                                                  const char* measurements_file_base,
                                                  const mlx_perf_profile_options* options,
                                                  mlx_perf_job_summary* summary);

/* Populates `summary_out` with Plan Advisor counts from the calling thread's
 * most recent profile call (all zero before any profile runs on this thread) (#103). */
int mlx_perf_last_advisor_summary(mlx_perf_advisor_summary* summary_out);

/* Populates `finding_out` with a read-only view of the `finding_index`-th
 * ranked Plan Advisor finding from the calling thread's most recent profile
 * call (#103). Fails when `finding_out` is NULL or `finding_index` is out of range. */
int mlx_perf_last_advisor_finding(size_t finding_index,
                                  mlx_perf_advisor_finding* finding_out);

/* One implementation to compare: a name for the reports (also part of its
 * file names, so it must be non-empty, contain no '/', and differ from the
 * other variant's) and its graph callback with that callback's payload. */
typedef struct mlx_perf_variant {
  const char* variant_name;
  mlx_perf_build_graph_fn build_graph;
  void* builder_payload;
} mlx_perf_variant;

/* Values of mlx_perf_metric_comparison.verdict. Lower is better. The verdict
 * is judged on the per-round differences (candidate − baseline, 12 rounds,
 * order flipped every round): other than "within spread" only when the
 * whole interval for the median difference lies below (or above) zero,
 * i.e. the candidate won (or lost) at least 10 of 12 rounds. Two identical
 * variants are called different under 4% of the time per metric. */
enum {
  MLX_PERF_VERDICT_CANDIDATE_FASTER = -1,
  MLX_PERF_VERDICT_WITHIN_SPREAD = 0,
  MLX_PERF_VERDICT_CANDIDATE_SLOWER = 1
};

/* One metric across the paired rounds, in microseconds. */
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
  double median_difference_us; /* median per-round candidate − baseline: negative is faster */
  double difference_interval_low_us;  /* interval for the median difference */
  double difference_interval_high_us;
  double difference_interval_coverage; /* e.g. 0.961 for 12 rounds */
  double sign_test_p_value;            /* exact, two-sided, non-zero rounds */
  double relative_difference;  /* median_difference_us / baseline median */
  int verdict;                 /* an MLX_PERF_VERDICT_* value */
  int rounds_candidate_faster;
  int round_count;
} mlx_perf_metric_comparison;

typedef struct mlx_perf_comparison_summary {
  mlx_perf_job_summary baseline;
  mlx_perf_job_summary candidate;
  mlx_perf_metric_comparison job_wall;        /* uninstrumented runs */
  mlx_perf_metric_comparison gpu_span;        /* whole job as one timed unit */
  mlx_perf_metric_comparison host_submission; /* inside the uninstrumented async_eval */
  double max_absolute_output_difference;
} mlx_perf_comparison_summary;

/* Options for mlx_perf_compare_to_report_with_options. Always zero-initialize
 * and set `struct_size = sizeof(mlx_perf_compare_options)` so newer library
 * releases can append fields without breaking compiled callers. */
typedef struct mlx_perf_compare_options {
  size_t struct_size;
  /* Non-zero skips the output count, shape and dtype guard so two jobs that
   * deliberately do different amounts of work can be compared. Both jobs still
   * evaluate all of their outputs; the report labels the verdict as a cost
   * difference, `output_agreement` is null in JSON, and
   * `summary->max_absolute_output_difference` is NaN. */
  int allow_different_outputs;
  /* Optional custom-kernel work declarations applied to both variants (#65). */
  const mlx_perf_kernel_work_declaration* kernel_work_declarations;
  size_t kernel_work_declaration_count;
  mlx_perf_kernel_work_fn kernel_work_callback;
  void* kernel_work_callback_payload;
  /* Non-zero runs an untimed >SLC memory sweep before every timed round (#66). */
  int cold_memory;
  /* Optional round-indexed graph builders overriding baseline/candidate
   * `build_graph` with the timed round index (or -1 for non-round passes). */
  mlx_perf_build_graph_for_round_fn baseline_build_graph_for_round;
  mlx_perf_build_graph_for_round_fn candidate_build_graph_for_round;
  /* Non-zero drops per-node hover payloads from embedded HTML graph stores
   * while keeping stages, timelines, and verdicts intact (#100). */
  int compact_report;
  /* Non-zero fails immediately if either variant's `build_graph` triggers a
   * GPU evaluation or blocking wait before returning `fresh_outputs` (#125). */
  int forbid_mid_build_eval;
} mlx_perf_compare_options;

/* Measures two implementations of one job with their passes interleaved
 * (order flipped every round) and writes `<report_file_base>.html` (the
 * comparison, opening with its verdict), `<report_file_base>.json` (the
 * comparison as data) and, per variant, `<report_file_base>_<name>.html`
 * and `.json`. Fails, writing nothing, when the two jobs' outputs differ in
 * count, shape or dtype. `summary` may be NULL. */
int mlx_perf_compare_to_report(const mlx_perf_variant* baseline,
                               const mlx_perf_variant* candidate,
                               const char* report_title,
                               const char* output_directory,
                               const char* report_file_base,
                               mlx_perf_comparison_summary* summary);

/* Same as mlx_perf_compare_to_report, with explicit options (`options` may be
 * NULL for the defaults). */
int mlx_perf_compare_to_report_with_options(const mlx_perf_variant* baseline,
                                            const mlx_perf_variant* candidate,
                                            const char* report_title,
                                            const char* output_directory,
                                            const char* report_file_base,
                                            const mlx_perf_compare_options* options,
                                            mlx_perf_comparison_summary* summary);

/* Options for mlx_perf_measure_sweep_to_report (#67). Always zero-initialize
 * and set `struct_size = sizeof(mlx_perf_sweep_options)`. `round_count == 0`
 * defaults to 12 rotated interleaved rounds. */
typedef struct mlx_perf_sweep_options {
  size_t struct_size;
  int round_count;
  int cold_memory;
  const mlx_perf_kernel_work_declaration* kernel_work_declarations;
  size_t kernel_work_declaration_count;
  mlx_perf_kernel_work_fn kernel_work_callback;
  void* kernel_work_callback_payload;
} mlx_perf_sweep_options;

/* One point's headline scaling numbers from mlx_perf_measure_sweep_to_report.
 * Unmeasured ratios or shares are NaN. */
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

/* Measures N named jobs in one interleaved scaling sweep (each round visits
 * all N points in rotated order; output shapes and dtypes may differ across
 * points) and writes `<output_directory>/<report_file_base>.html` and `.json`
 * (`"kind": "sweep"`). `options` and `point_summaries` may be NULL; when
 * `point_summaries` is non-NULL it must hold `point_count` entries. */
int mlx_perf_measure_sweep_to_report(const mlx_perf_variant* points,
                                     size_t point_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     const mlx_perf_sweep_options* options,
                                     mlx_perf_sweep_point_summary* point_summaries);

/* One step of a procedure: returns 0 on success. Any other value ends the
 * comparison, writing nothing, with "procedure <name>: run returned <n>"
 * (or "prepare returned <n>") in mlx_perf_last_error(). */
typedef int (*mlx_perf_procedure_step_fn)(void* procedure_payload);

/* A procedure: any code that does MLX work, however many graphs and
 * evaluations it makes (a decode loop, a pipeline with host logic between
 * evaluations). `run` is measured whole, from its start until every command
 * buffer it committed has completed. `prepare` (may be NULL) runs before
 * every run, untimed: put setup there (fresh inputs, a reset cache), and
 * evaluate what it creates before returning, so that work is not left to the
 * timed run. Both are called on the calling thread; `run` may hand its MLX
 * work to other threads (an engine's owner thread), because every command
 * buffer, wait and launch anywhere in the process while it runs is counted
 * as its own, so use MLX for nothing else meanwhile. The name
 * follows the rules of mlx_perf_variant.variant_name. */
typedef struct mlx_perf_procedure {
  const char* procedure_name;
  mlx_perf_procedure_step_fn prepare;
  mlx_perf_procedure_step_fn run;
  void* procedure_payload;
} mlx_perf_procedure;

/* One procedure's hand-offs: medians over the 12 rounds, and its kernel
 * launches from one extra observed run. */
typedef struct mlx_perf_procedure_summary {
  double median_command_buffer_count;  /* MLX's submissions to the GPU */
  double median_blocking_wait_count;   /* evals and synchronizes that blocked */
  double median_blocking_wait_us;      /* host time spent blocked */
  int kernel_launch_count;
  /* Launches with fewer threadgroups than the GPU has cores; -1 when the
   * core count is unknown. */
  int launches_unable_to_fill_gpu;
} mlx_perf_procedure_summary;

/* One memory figure across the paired rounds, in bytes, judged like time:
 * lower is better. `verdict` is an MLX_PERF_VERDICT_* value, where
 * CANDIDATE_FASTER means the candidate used less. */
typedef struct mlx_perf_memory_comparison {
  double baseline_median_bytes;
  double candidate_median_bytes;
  double median_difference_bytes; /* median per-round candidate − baseline: negative is less */
  double difference_interval_low_bytes;
  double difference_interval_high_bytes;
  double relative_difference;     /* median_difference_bytes / baseline median */
  int verdict;
  int rounds_candidate_less;
  int round_count;
} mlx_perf_memory_comparison;

typedef struct mlx_perf_procedure_comparison_summary {
  mlx_perf_procedure_summary baseline;
  mlx_perf_procedure_summary candidate;
  mlx_perf_metric_comparison duration; /* run() until its GPU work completed */
  mlx_perf_metric_comparison gpu_busy; /* at least one of its buffers on the GPU */
  mlx_perf_metric_comparison gpu_idle; /* the rest: the GPU waiting on the host */
  /* Memory on the same rounds, read just before and after each run (#46). */
  mlx_perf_memory_comparison peak_mlx_active_added; /* MLX peak active less active at the start */
  mlx_perf_memory_comparison mlx_held_change;          /* MLX active + cache, end less start */
  mlx_perf_memory_comparison system_wired_at_end;
  /* Rounds whose run crossed the wire limit (the kernel refused wire requests
   * over it, or the wired total ended over it), and rounds in which the system
   * compressed memory (any program's). */
  int baseline_rounds_crossing_wire_limit;
  int candidate_rounds_crossing_wire_limit;
  int baseline_rounds_with_compression;
  int candidate_rounds_with_compression;
} mlx_perf_procedure_comparison_summary;

/* Measures two procedures the way mlx_perf_compare_to_report measures two
 * jobs (one warm-up and one observed run each, then 12 rounds, order flipped
 * every round) and writes `<report_file_base>.html` (the verdict, the
 * hand-offs per run, and the kernel launches by kernel function) and
 * `<report_file_base>.json` (`"kind": "procedure_comparison"`). Use it when
 * an implementation is more than one graph; for one graph,
 * mlx_perf_compare_to_report shows more. `summary` may be NULL. */
int mlx_perf_compare_procedures_to_report(const mlx_perf_procedure* baseline,
                                          const mlx_perf_procedure* candidate,
                                          const char* report_title,
                                          const char* output_directory,
                                          const char* report_file_base,
                                          mlx_perf_procedure_comparison_summary* summary);

/* Marks the completion of one logical step inside a procedure's `run`
 * callback (e.g. at the end of each decode step), recording per-step
 * duration, command buffers, kernel launches, blocking waits, and MLX
 * active/cache memory on the observed pass (#129). `optional_step_label`
 * may be NULL for default `"step_<index>"` naming. Zero-cost no-op during
 * the 12 judged rounds and outside procedure comparisons. */
void mlx_perf_procedure_mark_step(const char* optional_step_label);

/* One instant's wired memory: the system's wired total and the line macOS
 * keeps it under (vm.global_user_wire_limit), beside MLX's own holding
 * (active arrays plus buffer cache). On Apple silicon the GPU's memory is
 * wired, so `wire_headroom_bytes` is the room left before macOS stops keeping
 * more of it wired. `wired_outside_mlx_bytes` is the figure an engine sizes
 * against. macOS wires memory when the GPU uses it, un-wires memory MLX
 * released a fraction of a second later (see
 * mlx_perf_measure_wire_release_lag), and un-wires memory MLX still holds
 * after about a second without GPU use, wiring it again on its next use. So
 * that figure is too high just after a release and too low while MLX's
 * memory sits idle. */
typedef struct mlx_perf_wired_memory {
  uint64_t system_wired_bytes;
  uint64_t wire_limit_bytes;      /* 0 when unknown */
  uint64_t mlx_active_bytes;
  uint64_t mlx_cache_bytes;
  int64_t wired_outside_mlx_bytes; /* system wired − (MLX active + cache) */
  int64_t wire_headroom_bytes;     /* limit − system wired; 0 when the limit is unknown */
} mlx_perf_wired_memory;

/* Reads the wired memory now: two system calls and MLX's two counters, cheap
 * enough to call after every evaluation. Fails when the kernel refuses the
 * read. Thread-safe. */
int mlx_perf_read_wired_memory(mlx_perf_wired_memory* reading);

/* How long macOS takes, on this Mac, to un-wire memory after MLX releases
 * it. Lags are NaN when no repetition resolved. */
typedef struct mlx_perf_wire_release_lag {
  uint64_t allocation_bytes;     /* as measured: rounded down to float32 elements */
  uint64_t wire_limit_bytes;     /* 0 when unknown */
  int64_t median_wired_rise_bytes; /* how far the system's wired total rose per allocation */
  double median_release_lag_us;
  double largest_release_lag_us;
  int repetition_count;
  int resolved_count;            /* repetitions whose un-wiring was seen in time */
} mlx_perf_wire_release_lag;

/* Allocates and evaluates `allocation_bytes` (under 8 GiB) on the GPU,
 * releases it and clears MLX's cache, then times from MLX's holding falling
 * to the system's wired total falling by at least half the allocation;
 * `repetition_count` times (a fraction of a second each). Each
 * repetition first waits for the wired total to settle (at most 3 s) and
 * then for the lag, so the library prints progress with an ETA. Run it with
 * nothing else using MLX. */
int mlx_perf_measure_wire_release_lag(uint64_t allocation_bytes, int repetition_count,
                                      mlx_perf_wire_release_lag* result);

/* Switches the library's console output on (non-zero, the default) or off
 * (0): progress and file lines on stdout, error lines on stderr. Off, the
 * library writes nothing to either; failures still come back as return
 * codes and mlx_perf_last_error(). Process-wide and thread-safe. */
void mlx_perf_set_console_output(int is_enabled);

/* Optional: starts observing the kernel launches MLX encodes, so that every
 * kernel MLX compiles from now on is named in the launch records
 * (`kernel_dispatches[].kernel_function_name` in the measurement file). Call
 * it before your program's first MLX evaluation. Without it the first
 * profile starts the observer, and kernels compiled earlier are recorded
 * unnamed on Metal (their shapes are still recorded; on CUDA every launch is
 * named whenever the observer starts). It never changes what MLX computes.
 * Returns 1 when observing, 0 when the GPU could not be observed (Metal: its
 * classes lack the expected methods; CUDA: CUPTI refused the subscription,
 * for example inside another CUDA profiler); launch records are then empty.
 * Safe to call repeatedly. */
int mlx_perf_install_launch_recorder(void);

/* Summary returned by mlx_perf_doctor (#98). */
typedef struct mlx_perf_doctor_summary {
  int candidate_count;
  int ready_candidate_count;
  int tested_candidate_count;
  int has_recommended_prefix;
} mlx_perf_doctor_summary;

/* Searches standard local directories (plus `extra_search_path` when non-NULL)
 * for prebuilt MLX prefixes, compares each release against the tested set, and
 * writes a human-readable report and fix-it list into `report_buffer` (or
 * prints via console_output when `report_buffer` is NULL) (#98). Never reads
 * MLX_PREFIX from the environment. */
int mlx_perf_doctor(const char* extra_search_path,
                    mlx_perf_doctor_summary* summary_out,
                    char* report_buffer,
                    size_t report_buffer_size);

/* The library version, "MAJOR.MINOR.PATCH" (MLX_PERF_VERSION_STRING of the
 * build that produced the library). Compare it with the header's macro to
 * catch a header and an archive from different releases. Static storage. */
const char* mlx_perf_version(void);

/* The last failure's message on this thread ("" if none). Valid until the
 * next mlx_perf_* call on the same thread. */
const char* mlx_perf_last_error(void);

/* Scoped host-side phase markers (#78, #73, #131): emit lightweight host
 * timing spans (e.g. "storage_read", "host_routing") and optional storage I/O
 * byte/syscall counts inside graph builders, CPU-stream callbacks, procedure
 * runs, or round stages. Zero-cost no-op outside an active profiler scope. */
void mlx_perf_begin_host_span(const char* span_name);
void mlx_perf_end_host_span(void);
void mlx_perf_record_host_span_io(uint64_t bytes_read,
                                  uint64_t bytes_written,
                                  uint32_t io_operation_count);

/* Opaque handle for multi-stage round profiling (#73). */
typedef struct mlx_perf_round mlx_perf_round;

/* Headline numbers returned by mlx_perf_round_finish_to_report (#73). */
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

/* Creates a multi-stage round profiler handle; returns NULL on failure. */
mlx_perf_round* mlx_perf_round_create(const char* round_name);

/* Opens a named stage inside `round` (closing any previously open stage). */
int mlx_perf_round_begin_stage(mlx_perf_round* round, const char* stage_name);

/* Closes the currently open stage inside `round`. */
int mlx_perf_round_end_stage(mlx_perf_round* round);

/* Finishes the round, writes `<output_directory>/<report_file_base>.html` and
 * `.json`, and fills `summary_out` when non-NULL. */
int mlx_perf_round_finish_to_report(mlx_perf_round* round,
                                    const char* report_title,
                                    const char* output_directory,
                                    const char* report_file_base,
                                    mlx_perf_round_summary* summary_out);

/* Frees a round handle created by mlx_perf_round_create (NULL is a no-op). */
void mlx_perf_round_destroy(mlx_perf_round* round);

/* Summary returned by mlx_perf_diff_measurement_files (#74).
 * overall_verdict: -1 = faster, 0 = unchanged, 1 = regressed. */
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

/* Compares two schema-v2 measurement JSON files and writes
 * `<output_directory>/<report_file_base>.{json,html,md}` (#74).
 * `summary_out` may be NULL. */
int mlx_perf_diff_measurement_files(const char* baseline_json_path,
                                    const char* candidate_json_path,
                                    const char* report_title,
                                    const char* output_directory,
                                    const char* report_file_base,
                                    double relative_threshold,
                                    double absolute_threshold_us,
                                    mlx_perf_profile_diff_summary* summary_out);

/* Summary returned by mlx_perf_audit_multi_row_scaling (#79). */
typedef struct mlx_perf_multi_row_audit_summary {
  int base_executed_node_count;
  int wide_executed_node_count;
  int vanished_custom_kernel_count;
  int finding_count;
} mlx_perf_multi_row_audit_summary;

/* Audits M=base_rows vs M=wide_rows measurement JSON files for weight re-reads,
 * multi-row fallbacks, and MoE expert deduplication potential, writing
 * `<output_directory>/<report_file_base>.{json,html}` (#79). */
int mlx_perf_audit_multi_row_scaling(const char* base_json_path,
                                     const char* wide_json_path,
                                     int base_row_count,
                                     int wide_row_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     mlx_perf_multi_row_audit_summary* summary_out);

/* Inputs and summary for the cost-based speculative decoding simulator (#77). */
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

typedef struct mlx_perf_speculative_plan_summary {
  int optimal_depth;
  int recommended_verify_width_cap;
  int should_auto_park;
  double plain_decode_tokens_per_second;
  double optimal_tokens_per_second;
  double speedup_vs_plain_decode;
  double break_even_acceptance_probability;
} mlx_perf_speculative_plan_summary;

/* Evaluates candidate draft depths and writes
 * `<output_directory>/<report_file_base>.{json,html}` (#77). */
int mlx_perf_simulate_speculative_plan_to_report(
    const mlx_perf_speculative_plan_input* input,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    mlx_perf_speculative_plan_summary* summary_out);

/* Parameterized graph builder callback for crossover search (#84). */
typedef int (*mlx_perf_build_graph_for_param_fn)(mlx_vector_array fresh_outputs,
                                                 double parameter_value,
                                                 void* builder_payload);

/* Summary returned by mlx_perf_find_crossover_to_report (#84).
 * status: 0 = found, 1 = always_faster, 2 = always_slower, 3 = inconclusive. */
typedef struct mlx_perf_crossover_summary {
  int status;
  int probe_count;
  double last_baseline_win;
  double first_candidate_win;
} mlx_perf_crossover_summary;

/* Runs bracketed binary interleaved comparison search over [range_low, range_high]
 * and writes `<output_directory>/<report_file_base>.{json,html}` (#84). */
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

/* Summary returned by mlx_perf_sweep_kernel_variants_to_report (#87). */
typedef struct mlx_perf_kernel_variant_sweep_summary {
  int variant_count;
  int winning_index;
  double best_speedup_vs_baseline;
} mlx_perf_kernel_variant_sweep_summary;

/* Runs an interleaved template-parameter sweep of baseline + N candidate jobs,
 * checks output agreement, annotates barrier-vs-SRAM tradeoffs, and writes
 * `<output_directory>/<report_file_base>.{json,html}` (#87). */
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

/* Imports an MLX exported function (`.mlxfn`) with optional materialized
 * inputs from a safetensors file (`arg_0`, `arg_1`, ..., `kw_<name>`),
 * profiles it, and writes `<output_directory>/<report_file_base>.{html,json}`
 * (#97). `inputs_safetensors_path` and `summary` may be NULL. */
int mlx_perf_profile_exported_function_to_report(
    const char* mlxfn_path,
    const char* inputs_safetensors_path,
    const char* variant_name,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    int compact_report,
    mlx_perf_job_summary* summary);

/* Imports two MLX exported functions (`.mlxfn`) with optional materialized
 * safetensors inputs, compares them in interleaved paired rounds, and writes
 * the full comparison report bundle into `output_directory` (#97). Input paths
 * and `summary` may be NULL. */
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

/* Two-parameter graph builder callback for 2D regime mapping (#130). */
typedef int (*mlx_perf_build_graph_for_2d_fn)(mlx_vector_array fresh_outputs,
                                              double x_value,
                                              double y_value,
                                              void* builder_payload);

/* One candidate implementation for mlx_perf_map_2d_regime_to_report (#130). */
typedef struct mlx_perf_2d_variant {
  const char* variant_name;
  mlx_perf_build_graph_for_2d_fn build_graph;
  void* builder_payload;
} mlx_perf_2d_variant;

/* Options for mlx_perf_map_2d_regime_to_report (#130). Always zero-initialize
 * and set `struct_size = sizeof(mlx_perf_regime_map_options)`. */
typedef struct mlx_perf_regime_map_options {
  size_t struct_size;
  int round_count;
  int screening_round_count;
  int disable_adaptive_sampling;
  int allow_different_outputs;
  double max_allowed_output_difference;
} mlx_perf_regime_map_options;

/* Headline counts returned by mlx_perf_map_2d_regime_to_report (#130). */
typedef struct mlx_perf_regime_map_summary {
  int variant_count;
  int total_cell_count;
  int evaluated_cell_count;
  int frontier_cell_count;
  int interpolated_cell_count;
  int dispatch_rule_count;
} mlx_perf_regime_map_summary;

/* Maps the fastest variant across a 2D parameter grid (`x_values[0..x_count-1]`
 * by `y_values[0..y_count-1]`) using coarse-to-fine adaptive frontier sampling,
 * synthesizes a piecewise dispatch table, and writes
 * `<output_directory>/<report_file_base>.{json,html}` (#130).
 * `options` and `summary_out` may be NULL. */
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

#ifdef __cplusplus
}
#endif
