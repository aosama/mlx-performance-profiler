#include "advisor_grouping.h"

#include "text_format.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace mlx_perf {
namespace {

constexpr std::size_t MAX_SEQUENCE_FAMILY_PARTS = 3;

int severity_rank(AdvisorSeverity severity) {
  switch (severity) {
    case AdvisorSeverity::high_impact: return 2;
    case AdvisorSeverity::warning: return 1;
    case AdvisorSeverity::info: break;
  }
  return 0;
}

bool is_better_representative(const AdvisorFinding& candidate, const AdvisorFinding& incumbent) {
  if (candidate.estimated_savings_microseconds != incumbent.estimated_savings_microseconds) {
    return candidate.estimated_savings_microseconds > incumbent.estimated_savings_microseconds;
  }
  if (candidate.estimated_savings_bytes != incumbent.estimated_savings_bytes) {
    return candidate.estimated_savings_bytes > incumbent.estimated_savings_bytes;
  }
  if (severity_rank(candidate.severity) != severity_rank(incumbent.severity)) {
    return severity_rank(candidate.severity) > severity_rank(incumbent.severity);
  }
  return std::tie(candidate.title, candidate.node_positions) <
         std::tie(incumbent.title, incumbent.node_positions);
}

std::string node_family_label(const GraphNode& graph_node) {
  if (!graph_node.kernel_name.empty()) {
    return normalize_custom_kernel_name(graph_node.kernel_name);
  }
  return graph_node.op_name.empty() ? graph_node.label : graph_node.op_name;
}

std::string derive_family_from_nodes(const AdvisorFinding& finding,
                                     const GpuTimeline& gpu_timeline) {
  std::vector<std::string> observed_labels;
  std::set<std::string> distinct_labels;
  for (const int node_position : finding.node_positions) {
    if (node_position < 0 ||
        static_cast<std::size_t>(node_position) >= gpu_timeline.nodes.size() ||
        gpu_timeline.nodes[node_position].node == nullptr) {
      continue;
    }
    const std::string label = node_family_label(*gpu_timeline.nodes[node_position].node);
    if (!label.empty()) {
      observed_labels.push_back(label);
      distinct_labels.insert(label);
    }
  }
  if (observed_labels.empty()) {
    return "graph";
  }
  if (distinct_labels.size() == 1) {
    return observed_labels.front();
  }
  // Multi-op patterns (chains, pushdowns) use a bounded op signature so repeated
  // identical motifs across decoder layers collapse into one group.
  std::string sequence_family;
  const std::size_t part_count = std::min(observed_labels.size(), MAX_SEQUENCE_FAMILY_PARTS);
  for (std::size_t part_index = 0; part_index < part_count; ++part_index) {
    if (part_index > 0) {
      sequence_family += "->";
    }
    sequence_family += observed_labels[part_index];
  }
  if (observed_labels.size() > MAX_SEQUENCE_FAMILY_PARTS) {
    sequence_family += "->...";
  }
  return sequence_family;
}

void merge_node_positions(std::vector<int>& destination, const std::vector<int>& source) {
  destination.insert(destination.end(), source.begin(), source.end());
  std::sort(destination.begin(), destination.end());
  destination.erase(std::unique(destination.begin(), destination.end()), destination.end());
}

void merge_finding_into_group(GroupedAdvisorFinding& group,
                              const AdvisorFinding& finding,
                              const std::string& kernel_family,
                              std::size_t finding_index) {
  ++group.occurrence_count;
  group.total_estimated_savings_microseconds += std::max(0.0, finding.estimated_savings_microseconds);
  group.total_estimated_savings_bytes += finding.estimated_savings_bytes;
  merge_node_positions(group.all_node_positions, finding.node_positions);
  group.member_indices.push_back(finding_index);
  if (is_better_representative(finding, group.representative)) {
    group.representative = finding;
    group.representative.kernel_family = kernel_family;
  }
}

bool ranks_ahead_of(const GroupedAdvisorFinding& left, const GroupedAdvisorFinding& right) {
  if (left.total_estimated_savings_microseconds != right.total_estimated_savings_microseconds) {
    return left.total_estimated_savings_microseconds > right.total_estimated_savings_microseconds;
  }
  if (left.total_estimated_savings_bytes != right.total_estimated_savings_bytes) {
    return left.total_estimated_savings_bytes > right.total_estimated_savings_bytes;
  }
  if (left.representative.estimated_savings_microseconds !=
      right.representative.estimated_savings_microseconds) {
    return left.representative.estimated_savings_microseconds >
           right.representative.estimated_savings_microseconds;
  }
  if (severity_rank(left.representative.severity) !=
      severity_rank(right.representative.severity)) {
    return severity_rank(left.representative.severity) >
           severity_rank(right.representative.severity);
  }
  return std::tie(left.rule_id, left.kernel_family) <
         std::tie(right.rule_id, right.kernel_family);
}

} // namespace

std::string derive_finding_kernel_family(const AdvisorFinding& finding,
                                         const GpuTimeline* gpu_timeline) {
  if (!finding.kernel_family.empty()) {
    return normalize_custom_kernel_name(finding.kernel_family);
  }
  constexpr std::array<const char*, 4> EVIDENCE_FAMILY_KEYS = {
      "kernel_family", "kernel_name", "op_name", "gemm_op"};
  for (const char* evidence_key : EVIDENCE_FAMILY_KEYS) {
    const auto entry = finding.evidence.find(evidence_key);
    if (entry != finding.evidence.end() && !entry->second.empty()) {
      return normalize_custom_kernel_name(entry->second);
    }
  }
  if (gpu_timeline != nullptr && !finding.node_positions.empty()) {
    return derive_family_from_nodes(finding, *gpu_timeline);
  }
  return "graph";
}

std::vector<GroupedAdvisorFinding> group_and_rank_advisor_findings(
    const std::vector<AdvisorFinding>& findings,
    const GpuTimeline* gpu_timeline) {
  using GroupKey = std::pair<std::string, std::string>;
  std::map<GroupKey, std::size_t> group_key_to_index;
  std::vector<GroupedAdvisorFinding> grouped_findings;

  for (std::size_t finding_index = 0; finding_index < findings.size(); ++finding_index) {
    const AdvisorFinding& finding = findings[finding_index];
    const std::string kernel_family = derive_finding_kernel_family(finding, gpu_timeline);
    const GroupKey group_key{finding.rule_id, kernel_family};
    const auto [iterator, inserted] =
        group_key_to_index.emplace(group_key, grouped_findings.size());
    if (inserted) {
      GroupedAdvisorFinding group;
      group.rule_id = finding.rule_id;
      group.kernel_family = kernel_family;
      group.representative = finding;
      group.representative.kernel_family = kernel_family;
      group.occurrence_count = 1;
      group.total_estimated_savings_microseconds =
          std::max(0.0, finding.estimated_savings_microseconds);
      group.total_estimated_savings_bytes = finding.estimated_savings_bytes;
      group.all_node_positions = finding.node_positions;
      merge_node_positions(group.all_node_positions, {});
      group.member_indices.push_back(finding_index);
      grouped_findings.push_back(std::move(group));
      continue;
    }
    merge_finding_into_group(
        grouped_findings[iterator->second], finding, kernel_family, finding_index);
  }

  std::sort(grouped_findings.begin(), grouped_findings.end(), ranks_ahead_of);
  return grouped_findings;
}

} // namespace mlx_perf
