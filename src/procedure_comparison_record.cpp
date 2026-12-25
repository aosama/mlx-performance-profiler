#include "procedure_comparison_record.h"

#include "blocking_wait_summary.h"
#include "buffer_cache_analysis.h"
#include "comparison_record.h"
#include "procedure_step_analysis.h"
#include "run_memory_record.h"
#include "kernel_launch_summary.h"
#include "measurement_document.h"
#include "storage_io_attribution.h"
#include "wired_memory_record.h"

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue run_record(const ProcedureRun& procedure_run) {
  return JsonValue(Object{
      {"memory", build_run_memory_record(procedure_run.memory_figures)},
      {"duration_us", json_number(procedure_run.duration_microseconds)},
      {"gpu_busy_us", json_number(procedure_run.gpu_busy_microseconds)},
      {"gpu_idle_us", json_number(procedure_run.gpu_idle_microseconds)},
      {"command_buffer_count", json_number(procedure_run.command_buffer_count)},
      {"blocking_wait_count", json_number(procedure_run.blocking_wait_count)},
      {"blocking_wait_us", json_number(procedure_run.blocking_wait_microseconds)}});
}

// Unknown coverage (core count unknown) is null, never 0.
JsonValue launch_summary_record(const KernelLaunchSummary& function_summary) {
  const bool is_coverage_known = function_summary.lowest_core_coverage >= 0.0;
  return JsonValue(Object{
      {"kernel_function_name", json_text(function_summary.kernel_key)},
      {"launch_count", json_number(function_summary.launch_count)},
      {"fewest_threadgroups", json_number(static_cast<double>(function_summary.fewest_threadgroups))},
      {"most_threadgroups", json_number(static_cast<double>(function_summary.most_threadgroups))},
      {"lowest_gpu_core_coverage",
       is_coverage_known ? json_number(function_summary.lowest_core_coverage) : JsonValue()},
      {"has_launch_unable_to_fill_gpu",
       is_coverage_known ? JsonValue(function_summary.has_launch_unable_to_fill_gpu) : JsonValue()}});
}

JsonValue blocking_wait_breakdown_record(const std::vector<BlockingWaitEvent>& wait_events) {
  const BlockingWaitBreakdown breakdown = summarize_blocking_waits(wait_events);
  Array category_records;
  for (const BlockingWaitCategorySummary& category_summary : breakdown.by_category) {
    category_records.push_back(JsonValue(Object{
        {"category", json_text(std::string(blocking_wait_category_name(category_summary.category)))},
        {"wait_count", json_number(category_summary.wait_count)},
        {"total_wait_us", json_number(category_summary.total_wait_microseconds)},
        {"max_wait_us", json_number(category_summary.max_wait_microseconds)}}));
  }
  Array kernel_records;
  for (const BlockingWaitKernelAttribution& kernel_attribution : breakdown.top_preceding_kernels) {
    kernel_records.push_back(JsonValue(Object{
        {"kernel_function_name", json_text(kernel_attribution.kernel_function_name)},
        {"wait_count", json_number(kernel_attribution.wait_count)},
        {"total_wait_us", json_number(kernel_attribution.total_wait_microseconds)}}));
  }
  Array call_site_records;
  for (const BlockingWaitCallSiteAttribution& site_attribution : breakdown.top_call_sites) {
    call_site_records.push_back(JsonValue(Object{
        {"caller_symbol", json_text(site_attribution.caller_symbol)},
        {"top_preceding_kernel_name",
         site_attribution.top_preceding_kernel_name.empty()
             ? JsonValue()
             : json_text(site_attribution.top_preceding_kernel_name)},
        {"wait_count", json_number(site_attribution.wait_count)},
        {"total_wait_us", json_number(site_attribution.total_wait_microseconds)}}));
  }
  return JsonValue(Object{
      {"total_wait_count", json_number(breakdown.total_wait_count)},
      {"total_wait_us", json_number(breakdown.total_wait_microseconds)},
      {"zero_submission_wait_count", json_number(breakdown.zero_submission_wait_count)},
      {"single_submission_wait_count", json_number(breakdown.single_submission_wait_count)},
      {"batched_submission_wait_count", json_number(breakdown.batched_submission_wait_count)},
      {"by_category", JsonValue(std::move(category_records))},
      {"top_preceding_kernels", JsonValue(std::move(kernel_records))},
      {"top_call_sites", JsonValue(std::move(call_site_records))}});
}

JsonValue buffer_cache_record(const ProcedureMeasurement& procedure_measurement) {
  const BufferCacheAnalysis analysis = analyze_buffer_cache_behavior(
      procedure_measurement.observed_wired_memory,
      procedure_measurement.observed_run.memory_figures);
  return JsonValue(Object{
      {"regime", json_text(std::string(buffer_cache_regime_name(analysis.regime)))},
      {"evaluation_boundary_count", json_number(analysis.evaluation_boundary_count)},
      {"peak_cache_bytes", json_number(static_cast<double>(analysis.peak_cache_bytes))},
      {"median_boundary_cache_bytes",
       json_number(static_cast<double>(analysis.median_boundary_cache_bytes))},
      {"minimum_post_warmup_cache_bytes",
       json_number(static_cast<double>(analysis.minimum_post_warmup_cache_bytes))},
      {"cache_flush_count", json_number(analysis.cache_flush_count)},
      {"total_cache_flushed_bytes",
       json_number(static_cast<double>(analysis.total_cache_flushed_bytes))},
      {"post_warmup_growth_step_count", json_number(analysis.post_warmup_growth_step_count)},
      {"post_warmup_cache_growth_bytes",
       json_number(static_cast<double>(analysis.post_warmup_cache_growth_bytes))},
      {"summary", json_text(analysis.summary)},
      {"recommendation",
       analysis.recommendation.empty() ? JsonValue() : json_text(analysis.recommendation)}});
}

JsonValue step_series_record(const std::vector<ProcedureStepSample>& observed_steps) {
  const ProcedureStepAnalysis analysis = analyze_procedure_steps(observed_steps);
  Array step_records;
  for (const ProcedureStepSample& step : observed_steps) {
    step_records.push_back(JsonValue(Object{
        {"step_index", json_number(step.step_index)},
        {"step_label", json_text(step.step_label)},
        {"duration_us", json_number(step.duration_microseconds)},
        {"command_buffer_count", json_number(step.command_buffer_count)},
        {"kernel_launch_count", json_number(step.kernel_launch_count)},
        {"blocking_wait_count", json_number(step.blocking_wait_count)},
        {"blocking_wait_us", json_number(step.blocking_wait_microseconds)},
        {"mlx_active_bytes", json_number(static_cast<double>(step.mlx_active_bytes))},
        {"mlx_cache_bytes", json_number(static_cast<double>(step.mlx_cache_bytes))}}));
  }
  const bool split = analysis.has_steady_state_split;
  const bool has_cliff = analysis.regime_cliff_step_index >= 0;
  return JsonValue(Object{
      {"step_count", json_number(analysis.step_count)},
      {"has_steady_state_split", JsonValue(split)},
      {"has_step_zero_spike", JsonValue(analysis.has_step_zero_spike)},
      {"step_zero_duration_us",
       split ? json_number(analysis.step_zero_duration_microseconds) : JsonValue()},
      {"steady_state_median_duration_us",
       split ? json_number(analysis.steady_state_median_duration_microseconds) : JsonValue()},
      {"steady_state_iqr_duration_us",
       split ? json_number(analysis.steady_state_iqr_duration_microseconds) : JsonValue()},
      {"step_zero_to_steady_duration_ratio",
       split ? json_number(analysis.step_zero_to_steady_duration_ratio) : JsonValue()},
      {"steady_state_median_kernel_launch_count",
       split ? json_number(analysis.steady_state_median_kernel_launch_count) : JsonValue()},
      {"steady_state_median_blocking_wait_count",
       split ? json_number(analysis.steady_state_median_blocking_wait_count) : JsonValue()},
      {"steady_state_median_mlx_active_bytes",
       split ? json_number(static_cast<double>(analysis.steady_state_median_mlx_active_bytes))
             : JsonValue()},
      {"has_sawtooth_oscillation", JsonValue(analysis.has_sawtooth_oscillation)},
      {"oscillating_metric",
       analysis.oscillating_metric.empty() ? JsonValue() : json_text(analysis.oscillating_metric)},
      {"lag1_autocorrelation",
       analysis.has_lag1_autocorrelation ? json_number(analysis.lag1_autocorrelation)
                                         : JsonValue()},
      {"regime_cliff_step_index",
       has_cliff ? json_number(analysis.regime_cliff_step_index) : JsonValue()},
      {"regime_cliff_ratio",
       has_cliff ? json_number(analysis.regime_cliff_ratio) : JsonValue()},
      {"summary", json_text(analysis.summary)},
      {"recommendation",
       analysis.recommendation.empty() ? JsonValue() : json_text(analysis.recommendation)},
      {"steps", JsonValue(std::move(step_records))}});
}

JsonValue procedure_record(const ProcedureMeasurement& procedure_measurement, int gpu_core_count) {
  Array round_records;
  for (const ProcedureRun& procedure_run : procedure_measurement.rounds) {
    round_records.push_back(run_record(procedure_run));
  }
  Array launch_records;
  for (const KernelLaunchSummary& function_summary :
       summarize_launches_by_function(procedure_measurement.observed_launches, gpu_core_count)) {
    launch_records.push_back(launch_summary_record(function_summary));
  }
  return JsonValue(Object{
      {"procedure_name", json_text(procedure_measurement.procedure_name)},
      {"rounds", JsonValue(std::move(round_records))},
      {"observed_run", run_record(procedure_measurement.observed_run)},
      {"blocking_wait_breakdown",
       blocking_wait_breakdown_record(procedure_measurement.observed_blocking_waits)},
      {"kernel_launch_count", json_number(static_cast<double>(procedure_measurement.observed_launches.size()))},
      {"kernel_launches", JsonValue(std::move(launch_records))},
      {"rounds_crossing_wire_limit", json_number(count_rounds_crossing_wire_limit(procedure_measurement))},
      {"rounds_with_compression", json_number(count_rounds_with_compression(procedure_measurement))},
      {"buffer_cache", buffer_cache_record(procedure_measurement)},
      {"step_series", step_series_record(procedure_measurement.observed_steps)},
      {"storage_io", build_storage_io_summary_record(
                         summarize_storage_io_spans(procedure_measurement.observed_host_spans),
                         procedure_measurement.observed_host_spans)},
      {"wired_memory", build_wired_memory_record(procedure_measurement.observed_wired_memory)}});
}

JsonValue metric_record(const PairedComparison& paired_comparison, const PairedProcedureMeasurement& paired_measurement,
                 double ProcedureRun::*round_field) {
  return build_metric_record(paired_comparison, collect_round_values(paired_measurement.baseline, round_field),
                             collect_round_values(paired_measurement.candidate, round_field));
}

template <typename ByteField>
JsonValue memory_metric_record(const PairedComparison& paired_comparison,
                               const PairedProcedureMeasurement& paired_measurement, ByteField byte_field) {
  return build_metric_record(paired_comparison, collect_round_bytes(paired_measurement.baseline, byte_field),
                             collect_round_bytes(paired_measurement.candidate, byte_field), "_bytes");
}

} // namespace

JsonValue build_procedure_comparison_record(const PairedProcedureMeasurement& paired_measurement,
                                            const ProcedureComparisons& procedure_comparisons) {
  const GpuDeviceFacts& gpu_device_facts = paired_measurement.gpu_device_facts;
  const int gpu_core_count = gpu_device_facts.gpu_core_count;
  return JsonValue(Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("procedure_comparison")},
      {"gpu", JsonValue(Object{
          {"name", gpu_device_facts.gpu_name.empty() ? JsonValue() : json_text(gpu_device_facts.gpu_name)},
          {"core_count", gpu_core_count > 0 ? json_number(gpu_core_count) : JsonValue()}})},
      {"baseline", procedure_record(paired_measurement.baseline, gpu_core_count)},
      {"candidate", procedure_record(paired_measurement.candidate, gpu_core_count)},
      {"metrics", JsonValue(Object{
          {"duration_us", metric_record(procedure_comparisons.duration, paired_measurement,
                                 &ProcedureRun::duration_microseconds)},
          {"gpu_busy_us", metric_record(procedure_comparisons.gpu_busy, paired_measurement,
                                 &ProcedureRun::gpu_busy_microseconds)},
          {"gpu_idle_us", metric_record(procedure_comparisons.gpu_idle, paired_measurement,
                                 &ProcedureRun::gpu_idle_microseconds)},
          {"peak_mlx_active_added_bytes",
           memory_metric_record(procedure_comparisons.peak_mlx_active_added, paired_measurement,
                                &RunMemoryFigures::peak_mlx_active_added_bytes)},
          {"mlx_held_change_bytes", memory_metric_record(procedure_comparisons.mlx_held_change, paired_measurement,
                                                         &RunMemoryFigures::mlx_held_change_bytes)},
          {"system_wired_at_end_bytes",
           memory_metric_record(procedure_comparisons.system_wired_at_end, paired_measurement,
                                &RunMemoryFigures::system_wired_at_end_bytes)}})}});
}

} // namespace mlx_perf
