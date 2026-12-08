#include "profile_diff_record.h"

#include "measurement_document.h"

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue build_metric_delta_json(const MetricDelta& delta) {
  return JsonValue(Object{
      {"baseline_us", json_number(delta.baseline_value)},
      {"candidate_us", json_number(delta.candidate_value)},
      {"delta_us", json_number(delta.delta_value)},
      {"relative_change",
       delta.has_relative_change ? json_number(delta.relative_change) : JsonValue()},
      {"verdict", json_text(profile_diff_verdict_name(delta.verdict))}});
}

JsonValue build_operation_group_json(const OperationGroupDiff& group) {
  return JsonValue(Object{
      {"op_name", json_text(group.op_name)},
      {"kernel_name", json_text(group.kernel_name)},
      {"output_shape", json_text(group.output_shape)},
      {"output_dtype", json_text(group.output_dtype)},
      {"baseline_node_count", json_number(group.baseline_node_count)},
      {"candidate_node_count", json_number(group.candidate_node_count)},
      {"node_count_delta", json_number(group.node_count_delta)},
      {"baseline_compute_us", json_number(group.baseline_compute_microseconds)},
      {"candidate_compute_us", json_number(group.candidate_compute_microseconds)},
      {"delta_us", json_number(group.delta_microseconds)},
      {"relative_change",
       group.has_relative_change ? json_number(group.relative_change) : JsonValue()},
      {"baseline_data_movement_share",
       group.baseline_data_movement_share >= 0.0 ? json_number(group.baseline_data_movement_share)
                                                 : JsonValue()},
      {"candidate_data_movement_share",
       group.candidate_data_movement_share >= 0.0 ? json_number(group.candidate_data_movement_share)
                                                  : JsonValue()},
      {"baseline_arithmetic_share",
       group.baseline_arithmetic_share >= 0.0 ? json_number(group.baseline_arithmetic_share)
                                              : JsonValue()},
      {"candidate_arithmetic_share",
       group.candidate_arithmetic_share >= 0.0 ? json_number(group.candidate_arithmetic_share)
                                               : JsonValue()},
      {"verdict", json_text(profile_diff_verdict_name(group.verdict))}});
}

JsonValue build_findings_array(const std::vector<AdvisorFindingKey>& findings) {
  Array records;
  for (const AdvisorFindingKey& finding : findings) {
    records.push_back(JsonValue(Object{
        {"rule_id", json_text(finding.rule_id)},
        {"title", json_text(finding.title)},
        {"severity", json_text(finding.severity)},
        {"estimated_savings_us", json_number(finding.estimated_savings_microseconds)}}));
  }
  return JsonValue(std::move(records));
}

} // namespace

JsonValue build_profile_diff_record(const ProfileDiffResult& diff_result) {
  Array group_records;
  for (const OperationGroupDiff& group : diff_result.operation_groups) {
    group_records.push_back(build_operation_group_json(group));
  }
  return JsonValue(Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("profile_diff")},
      {"baseline_variant", json_text(diff_result.baseline_variant_name)},
      {"candidate_variant", json_text(diff_result.candidate_variant_name)},
      {"overall_verdict", json_text(profile_diff_verdict_name(diff_result.overall_verdict))},
      {"thresholds", JsonValue(Object{
                         {"relative_change", json_number(diff_result.thresholds.relative_change_threshold)},
                         {"absolute_us", json_number(diff_result.thresholds.absolute_microseconds_threshold)}})},
      {"top_level", JsonValue(Object{
                        {"job_wall_us", build_metric_delta_json(diff_result.job_wall_microseconds)},
                        {"gpu_execution_us", build_metric_delta_json(diff_result.gpu_execution_microseconds)},
                        {"cross_stream_stall_us",
                         build_metric_delta_json(diff_result.cross_stream_stall_microseconds)},
                        {"baseline_executed_node_count", json_number(diff_result.baseline_executed_node_count)},
                        {"candidate_executed_node_count", json_number(diff_result.candidate_executed_node_count)},
                        {"executed_node_count_delta", json_number(diff_result.executed_node_count_delta)},
                        {"baseline_command_buffer_count", json_number(diff_result.baseline_command_buffer_count)},
                        {"candidate_command_buffer_count", json_number(diff_result.candidate_command_buffer_count)},
                        {"command_buffer_count_delta", json_number(diff_result.command_buffer_count_delta)}})},
      {"operation_groups", JsonValue(std::move(group_records))},
      {"regressed_group_count", json_number(static_cast<double>(diff_result.regressed_groups.size()))},
      {"improved_group_count", json_number(static_cast<double>(diff_result.improved_groups.size()))},
      {"advisor_diff", JsonValue(Object{
                           {"resolved_findings", build_findings_array(diff_result.resolved_findings)},
                           {"persisting_findings", build_findings_array(diff_result.persisting_findings)},
                           {"new_findings", build_findings_array(diff_result.new_findings)}})}});
}

} // namespace mlx_perf
