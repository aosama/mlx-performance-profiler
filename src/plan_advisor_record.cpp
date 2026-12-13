#include "plan_advisor_record.h"

#include "advisor_grouping.h"

#include <map>
#include <utility>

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

JsonValue build_finding_record(const AdvisorFinding& finding,
                               const std::string& kernel_family,
                               std::size_t group_size) {
  return JsonValue(Object{
      {"rule_id", json_text(finding.rule_id)},
      {"category", json_text(finding.category)},
      {"kernel_family", json_text(kernel_family)},
      {"grouped", JsonValue(group_size > 1)},
      {"group_size", json_number(static_cast<double>(group_size))},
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

JsonValue build_plan_advisor_record(const std::vector<AdvisorFinding>& findings,
                                    const GpuTimeline* gpu_timeline) {
  const std::vector<GroupedAdvisorFinding> grouped_findings =
      group_and_rank_advisor_findings(findings, gpu_timeline);
  std::vector<std::size_t> finding_index_to_group_size(findings.size(), 1);
  std::vector<std::string> finding_index_to_kernel_family(findings.size());
  for (const GroupedAdvisorFinding& group : grouped_findings) {
    for (const std::size_t finding_index : group.member_indices) {
      finding_index_to_group_size[finding_index] = group.occurrence_count;
      finding_index_to_kernel_family[finding_index] = group.kernel_family;
    }
  }
  // Keep every individual finding in the JSON so scripts and agents lose nothing;
  // grouped/group_size mark which findings collapse together in the HTML report (#96).
  Array finding_records;
  for (std::size_t finding_index = 0; finding_index < findings.size(); ++finding_index) {
    finding_records.push_back(build_finding_record(
        findings[finding_index], finding_index_to_kernel_family[finding_index],
        finding_index_to_group_size[finding_index]));
  }
  return JsonValue(Object{
      {"finding_count", json_number(static_cast<double>(findings.size()))},
      {"grouped_finding_count", json_number(static_cast<double>(grouped_findings.size()))},
      {"findings", JsonValue(std::move(finding_records))}});
}

} // namespace mlx_perf
