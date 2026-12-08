#include "advisor_rules/command_buffer_fragmentation_rule.h"

#include "text_format.h"

#include <cstdio>
#include <string>

namespace mlx_perf {
namespace {

constexpr double MIN_FRAGMENTATION_GAP_MICROSECONDS = 100.0;
constexpr double MIN_FRAGMENTATION_GPU_SHARE = 0.02;
constexpr double MIN_FORCED_COMMIT_GAP_MICROSECONDS = 50.0;

std::string format_percent_share(double fraction) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", fraction * 100.0);
  return formatted_percent;
}

} // namespace

void evaluate_command_buffer_fragmentation_rule(const PlanAdvisorContext& advisor_context,
                                                std::vector<AdvisorFinding>& findings) {
  const SubmissionRecord& submission = advisor_context.unsplit_submission_record;
  if (submission.command_buffers.size() <= 1) {
    return;
  }
  int forced_commit_count = 0;
  double forced_commit_gap_us = 0.0;
  std::uint64_t peak_bound_bytes = 0;
  for (std::size_t buffer_index = 0; buffer_index < submission.command_buffers.size();
       ++buffer_index) {
    const CommandBufferRecord& buffer_record = submission.command_buffers[buffer_index];
    if (!buffer_record.forced_commit_reason.empty()) {
      ++forced_commit_count;
      // Only charge inter-buffer GPU gaps that actually occur after a forced
      // commit, not gaps before an unrelated final buffer or cross-stream sync.
      if (buffer_index + 1 < submission.command_buffers.size()) {
        forced_commit_gap_us += submission.command_buffers[buffer_index + 1]
                                    .gpu_gap_before_microseconds;
      }
    }
    if (buffer_record.bound_input_bytes > peak_bound_bytes) {
      peak_bound_bytes = buffer_record.bound_input_bytes;
    }
  }
  const double total_gap_us = submission.total_command_buffer_gap_microseconds;
  const double gpu_share = advisor_context.total_reference_microseconds > 0.0
      ? total_gap_us / advisor_context.total_reference_microseconds
      : 0.0;
  // Always require a material inter-buffer GPU idle gap; overlapping command
  // buffers with ~0 µs gap are not a bottleneck even if MLX flushed early.
  if (total_gap_us < MIN_FRAGMENTATION_GAP_MICROSECONDS ||
      gpu_share < MIN_FRAGMENTATION_GPU_SHARE) {
    return;
  }
  const bool forced_commits_caused_gap =
      forced_commit_count > 0 && forced_commit_gap_us >= MIN_FORCED_COMMIT_GAP_MICROSECONDS;

  AdvisorFinding finding;
  finding.rule_id = "command_buffer_fragmentation";
  finding.category = "submission_overhead";
  finding.severity = classify_savings_severity(
      total_gap_us, advisor_context.total_reference_microseconds, 0);
  finding.title = "Unsplit eval fragmented into " +
                  std::to_string(submission.command_buffers.size()) + " command buffers (" +
                  format_microseconds(total_gap_us) + " inter-buffer GPU gap)";
  finding.summary = "A single uninstrumented eval committed " +
                    std::to_string(submission.command_buffers.size()) + " command buffers with " +
                    format_microseconds(total_gap_us) + " of inter-buffer GPU idle gaps" +
                    (forced_commits_caused_gap
                         ? " (" + std::to_string(forced_commit_count) +
                               " forced by bound_input_bytes_exceeded >= 50 MiB, causing " +
                               format_microseconds(forced_commit_gap_us) + " of gap)."
                         : ".");
  finding.recommendation = forced_commits_caused_gap
      ? "Avoid binding full stacked multi-hundred-MB weight tensors per layer (use compact offset "
        "views or split large expert tables) so MLX does not flush a command buffer every 50 MiB."
      : "Reduce mid-graph stream switches or oversized bound inputs that split a single eval into "
        "multiple GPU command buffers.";
  finding.estimated_savings_microseconds = total_gap_us;
  finding.evidence = {
      {"command_buffer_count", std::to_string(submission.command_buffers.size())},
      {"forced_commit_count", std::to_string(forced_commit_count)},
      {"gpu_gap_share", format_percent_share(gpu_share)},
      {"total_command_buffer_gap_us", format_microseconds(total_gap_us)},
  };
  if (peak_bound_bytes > 0) {
    finding.evidence["peak_bound_input_bytes"] = std::to_string(peak_bound_bytes);
  }
  findings.push_back(std::move(finding));
}

} // namespace mlx_perf
