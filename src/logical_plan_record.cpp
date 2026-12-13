#include "logical_plan_record.h"

#include <string>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue rows_or_null(std::int64_t row_count) {
  return row_count < 0 ? JsonValue() : json_number(static_cast<double>(row_count));
}

JsonValue build_annotations_array(const std::vector<LogicalPlanAnnotation>& annotations) {
  Array annotation_records;
  for (const LogicalPlanAnnotation& annotation : annotations) {
    annotation_records.push_back(JsonValue(Object{
        {"rule_id", json_text(annotation.rule_id)},
        {"severity", json_text(std::string(advisor_severity_name(annotation.severity)))},
        {"title", json_text(annotation.title)},
    }));
  }
  return JsonValue(std::move(annotation_records));
}

JsonValue build_node_record(const LogicalPlanNode& logical_node) {
  Array position_values;
  for (const int position : logical_node.node_positions) {
    position_values.push_back(json_number(position));
  }
  return JsonValue(Object{
      {"logical_id", json_number(logical_node.logical_id)},
      {"parent_logical_id", logical_node.parent_logical_id < 0
                                ? JsonValue()
                                : json_number(logical_node.parent_logical_id)},
      {"depth", json_number(logical_node.depth)},
      {"kind", json_text(std::string(logical_operator_kind_name(logical_node.kind)))},
      {"relational_label", json_text(logical_node.relational_label)},
      {"relational_description", json_text(logical_node.relational_description)},
      {"primitive_summary", json_text(logical_node.primitive_summary)},
      {"node_positions", JsonValue(std::move(position_values))},
      {"rows_in", rows_or_null(logical_node.rows_in)},
      {"rows_out", rows_or_null(logical_node.rows_out)},
      {"gpu_time_us", json_number(logical_node.gpu_time_microseconds)},
      {"bytes_moved", json_number(static_cast<double>(logical_node.bytes_moved))},
      {"advisor_annotations", build_annotations_array(logical_node.advisor_annotations)},
  });
}

} // namespace

JsonValue build_logical_plan_record(const LogicalPlan& logical_plan) {
  Array node_records;
  for (const LogicalPlanNode& logical_node : logical_plan.nodes) {
    node_records.push_back(build_node_record(logical_node));
  }
  return JsonValue(Object{
      {"workload_phase",
       json_text(std::string(workload_phase_name(logical_plan.workload_phase)))},
      {"workload_summary", json_text(logical_plan.workload_summary)},
      {"physical_node_count", json_number(static_cast<double>(logical_plan.physical_node_count))},
      {"logical_node_count", json_number(static_cast<double>(logical_plan.nodes.size()))},
      {"explain_text", json_text(format_explain_text(logical_plan, true))},
      {"nodes", JsonValue(std::move(node_records))},
  });
}

} // namespace mlx_perf
