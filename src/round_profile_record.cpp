#include "round_profile_record.h"

#include "measurement_document.h"

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue build_host_spans_array(const std::vector<HostSpan>& host_spans) {
  Array span_records;
  for (const HostSpan& span : host_spans) {
    span_records.push_back(JsonValue(Object{
        {"name", json_text(span.name)},
        {"start_us", json_number(span.start_microseconds)},
        {"end_us", json_number(span.end_microseconds)},
        {"duration_us", json_number(span.duration_microseconds())},
        {"depth", json_number(span.depth)},
        {"bytes_read", json_number(static_cast<double>(span.bytes_read))},
        {"bytes_written", json_number(static_cast<double>(span.bytes_written))},
        {"io_operation_count", json_number(span.io_operation_count)},
        {"is_worker_thread", JsonValue(span.is_worker_thread)}}));
  }
  return JsonValue(std::move(span_records));
}

JsonValue build_stage_record(const RoundStageMetrics& stage) {
  return JsonValue(Object{
      {"stage_name", json_text(stage.stage_name)},
      {"start_us", json_number(stage.start_microseconds)},
      {"end_us", json_number(stage.end_microseconds)},
      {"wall_us", json_number(stage.wall_microseconds)},
      {"gpu_busy_us", json_number(stage.gpu_busy_microseconds)},
      {"gpu_idle_us", json_number(stage.gpu_idle_microseconds)},
      {"blocking_wait_us", json_number(stage.blocking_wait_microseconds)},
      {"blocking_wait_count", json_number(stage.blocking_wait_count)},
      {"host_span_us", json_number(stage.host_span_microseconds)},
      {"command_buffer_count", json_number(stage.command_buffer_count)},
      {"kernel_dispatch_count", json_number(stage.kernel_dispatch_count)},
      {"host_spans", build_host_spans_array(stage.host_spans)}});
}

JsonValue build_repeated_projections_array(
    const std::vector<RepeatedProjectionWarning>& repeated_projections) {
  Array warning_records;
  for (const RepeatedProjectionWarning& warning : repeated_projections) {
    Array stage_names;
    for (const std::string& stage_name : warning.stage_names) {
      stage_names.push_back(json_text(stage_name));
    }
    warning_records.push_back(JsonValue(Object{
        {"kernel_function_name", json_text(warning.kernel_function_name)},
        {"stage_names", JsonValue(std::move(stage_names))},
        {"total_launch_count", json_number(warning.total_launch_count)}}));
  }
  return JsonValue(std::move(warning_records));
}

} // namespace

JsonValue build_round_profile_record(const RoundProfileResult& round_profile) {
  Array stage_records;
  for (const RoundStageMetrics& stage : round_profile.stages) {
    stage_records.push_back(build_stage_record(stage));
  }
  return JsonValue(Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("round_profile")},
      {"round_name", json_text(round_profile.round_name)},
      {"round_wall_us", json_number(round_profile.round_wall_microseconds)},
      {"total_gpu_busy_us", json_number(round_profile.total_gpu_busy_microseconds)},
      {"total_gpu_idle_us", json_number(round_profile.total_gpu_idle_microseconds)},
      {"gpu_utilization_share", json_number(round_profile.gpu_utilization_share)},
      {"total_blocking_wait_us", json_number(round_profile.total_blocking_wait_microseconds)},
      {"total_blocking_wait_count", json_number(round_profile.total_blocking_wait_count)},
      {"total_host_span_us", json_number(round_profile.total_host_span_microseconds)},
      {"total_command_buffer_count", json_number(round_profile.total_command_buffer_count)},
      {"total_kernel_dispatch_count", json_number(round_profile.total_kernel_dispatch_count)},
      {"stages", JsonValue(std::move(stage_records))},
      {"repeated_projections",
       build_repeated_projections_array(round_profile.repeated_projections)}});
}

} // namespace mlx_perf
