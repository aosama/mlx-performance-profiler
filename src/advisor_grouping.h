#pragma once

// Advisor finding grouping: one concern only — collapse repeated findings
// sharing (rule_id, kernel_family) into ranked groups carrying an occurrence
// count, combined estimated savings, and the worst instance as representative
// (#96). Pure: no HTML, no JSON, no GPU.

#include "gpu_timeline.h"
#include "plan_advisor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mlx_perf {

constexpr std::size_t DEFAULT_MAX_VISIBLE_ADVISOR_GROUPS = 10;

struct GroupedAdvisorFinding {
  std::string rule_id;
  std::string kernel_family;
  // Highest-savings instance within the group, used as the representative card.
  AdvisorFinding representative;
  std::size_t occurrence_count = 1;
  double total_estimated_savings_microseconds = 0.0;
  std::uint64_t total_estimated_savings_bytes = 0;
  // Sorted deduplicated union of every participating node across the group.
  std::vector<int> all_node_positions;
  // Indices into the input raw findings list that belong to this group.
  std::vector<std::size_t> member_indices;
};

// Derives a stable op/kernel family label for a finding from its explicit
// kernel_family field, evidence keys, or backing timeline nodes.
std::string derive_finding_kernel_family(const AdvisorFinding& finding,
                                         const GpuTimeline* gpu_timeline = nullptr);

// Groups findings by (rule_id, kernel_family) and ranks groups descending by
// combined estimated GPU time savings, then combined memory traffic savings.
std::vector<GroupedAdvisorFinding> group_and_rank_advisor_findings(
    const std::vector<AdvisorFinding>& findings,
    const GpuTimeline* gpu_timeline = nullptr);

} // namespace mlx_perf
