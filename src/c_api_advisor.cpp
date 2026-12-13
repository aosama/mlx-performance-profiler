#include "c_api_advisor.h"

#include "advisor_grouping.h"

#include <stdexcept>
#include <string>

namespace mlx_perf {
namespace {

struct ThreadAdvisorSnapshot {
  std::vector<AdvisorFinding> findings;
  std::vector<std::string> kernel_families;
  std::vector<std::size_t> group_sizes;
  mlx_perf_advisor_summary summary{};
};

// Thread-local storage mirrors mlx_perf_last_error(): C callers read UTF-8
// pointers without freeing them, valid until the next profile call on this thread.
thread_local ThreadAdvisorSnapshot thread_advisor_snapshot;

int to_c_advisor_severity(AdvisorSeverity severity) {
  switch (severity) {
    case AdvisorSeverity::high_impact: return MLX_PERF_ADVISOR_SEVERITY_HIGH_IMPACT;
    case AdvisorSeverity::warning: return MLX_PERF_ADVISOR_SEVERITY_WARNING;
    case AdvisorSeverity::info: break;
  }
  return MLX_PERF_ADVISOR_SEVERITY_INFO;
}

mlx_perf_advisor_finding make_c_finding_view(const ThreadAdvisorSnapshot& snapshot,
                                             std::size_t finding_index) {
  const AdvisorFinding& finding = snapshot.findings[finding_index];
  const std::size_t group_size = snapshot.group_sizes[finding_index];
  mlx_perf_advisor_finding finding_view{};
  finding_view.rule_id = finding.rule_id.c_str();
  finding_view.category = finding.category.c_str();
  finding_view.kernel_family = snapshot.kernel_families[finding_index].c_str();
  finding_view.severity = to_c_advisor_severity(finding.severity);
  finding_view.estimated_savings_us = finding.estimated_savings_microseconds;
  finding_view.estimated_savings_bytes = finding.estimated_savings_bytes;
  finding_view.title = finding.title.c_str();
  finding_view.summary = finding.summary.c_str();
  finding_view.recommendation = finding.recommendation.c_str();
  finding_view.node_count = finding.node_positions.size();
  finding_view.grouped = group_size > 1 ? 1 : 0;
  finding_view.group_size = group_size;
  return finding_view;
}

mlx_perf_advisor_summary summarize_snapshot(const std::vector<AdvisorFinding>& findings,
                                            std::size_t grouped_finding_count) {
  mlx_perf_advisor_summary summary{};
  summary.advisor_finding_count = findings.size();
  summary.grouped_finding_count = grouped_finding_count;
  for (const AdvisorFinding& finding : findings) {
    switch (finding.severity) {
      case AdvisorSeverity::high_impact:
        ++summary.high_impact_finding_count;
        break;
      case AdvisorSeverity::warning:
        ++summary.warning_finding_count;
        break;
      case AdvisorSeverity::info:
        ++summary.info_finding_count;
        break;
    }
  }
  return summary;
}

} // namespace

void publish_last_advisor_findings(
    const std::vector<AdvisorFinding>& findings,
    const GpuTimeline* gpu_timeline,
    mlx_perf_advisor_summary* summary_out,
    mlx_perf_advisor_finding_fn finding_callback,
    void* finding_callback_payload) {
  const std::vector<GroupedAdvisorFinding> grouped_findings =
      group_and_rank_advisor_findings(findings, gpu_timeline);
  ThreadAdvisorSnapshot next_snapshot;
  next_snapshot.findings = findings;
  next_snapshot.kernel_families.resize(findings.size());
  next_snapshot.group_sizes.assign(findings.size(), 1);
  for (const GroupedAdvisorFinding& group : grouped_findings) {
    for (const std::size_t member_index : group.member_indices) {
      next_snapshot.kernel_families[member_index] = group.kernel_family;
      next_snapshot.group_sizes[member_index] = group.occurrence_count;
    }
  }
  next_snapshot.summary = summarize_snapshot(next_snapshot.findings, grouped_findings.size());
  thread_advisor_snapshot = std::move(next_snapshot);

  if (summary_out != nullptr) {
    *summary_out = thread_advisor_snapshot.summary;
  }
  if (finding_callback != nullptr) {
    for (std::size_t finding_index = 0; finding_index < thread_advisor_snapshot.findings.size();
         ++finding_index) {
      const mlx_perf_advisor_finding finding_view =
          make_c_finding_view(thread_advisor_snapshot, finding_index);
      finding_callback(&finding_view, finding_callback_payload);
    }
  }
}

void fill_last_advisor_summary(mlx_perf_advisor_summary& summary_out) {
  summary_out = thread_advisor_snapshot.summary;
}

void fill_last_advisor_finding(std::size_t finding_index,
                               mlx_perf_advisor_finding& finding_out) {
  if (finding_index >= thread_advisor_snapshot.findings.size()) {
    throw std::out_of_range("mlx_perf_last_advisor_finding: finding_index " +
                            std::to_string(finding_index) + " out of range (finding_count is " +
                            std::to_string(thread_advisor_snapshot.findings.size()) + ")");
  }
  finding_out = make_c_finding_view(thread_advisor_snapshot, finding_index);
}

void clear_last_advisor_findings() {
  thread_advisor_snapshot = ThreadAdvisorSnapshot{};
}

} // namespace mlx_perf
