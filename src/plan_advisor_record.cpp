#include "plan_advisor_record.h"

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue build_node_positions_array(const std::vector<int>& node_positions) {
  Array position_values;
  for (const int node_position : node_positions) {
    position_values.push_back(json_number(static_cast<double>(node_position)));
  }
  return JsonValue(std::move(position_values));
}

JsonValue build_evidence_object(const std::map<std::string, std::string>& evidence) {
  Object evidence_record;
  for (const auto& [evidence_key, evidence_value] : evidence) {
    evidence_record[evidence_key] = json_text(evidence_value);
  }
  return JsonValue(std::move(evidence_record));
}

JsonValue build_finding_record(const AdvisorFinding& finding) {
  return JsonValue(Object{
      {"rule_id", json_text(finding.rule_id)},
      {"category", json_text(finding.category)},
      {"severity", json_text(std::string(advisor_severity_name(finding.severity)))},
      {"title", json_text(finding.title)},
      {"summary", json_text(finding.summary)},
      {"recommendation", json_text(finding.recommendation)},
      {"node_positions", build_node_positions_array(finding.node_positions)},
      {"estimated_savings_us", json_number(finding.estimated_savings_microseconds)},
      {"estimated_savings_bytes",
       json_number(static_cast<double>(finding.estimated_savings_bytes))},
      {"evidence", build_evidence_object(finding.evidence)}});
}

} // namespace

JsonValue build_plan_advisor_record(const std::vector<AdvisorFinding>& findings) {
  Array finding_records;
  for (const AdvisorFinding& finding : findings) {
    finding_records.push_back(build_finding_record(finding));
  }
  return JsonValue(Object{
      {"finding_count", json_number(static_cast<double>(findings.size()))},
      {"findings", JsonValue(std::move(finding_records))}});
}

} // namespace mlx_perf
