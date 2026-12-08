#include "advisor_rules/cross_stream_stall_rule.h"

#include "mixed_stream_overlap.h"
#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <utility>

namespace mlx_perf {
namespace {

constexpr double MIN_CROSS_STREAM_STALL_MICROSECONDS = 250.0;
constexpr double MIN_CROSS_STREAM_STALL_SHARE = 0.05;
constexpr double MIN_REPORTED_PRODUCER_STALL_MICROSECONDS = 10.0;
constexpr double MIN_REPORTED_PRODUCER_STALL_SHARE = 0.01;

std::string format_percent_share(double fraction) {
  char formatted[24];
  std::snprintf(formatted, sizeof(formatted), "%.1f%%", fraction * 100.0);
  return formatted;
}

struct BlockingCpuSummary {
  double total_gpu_stall_microseconds = 0.0;
  std::vector<int> participating_positions;
  std::vector<std::pair<std::string, double>> top_cpu_producers;
};

void collect_stalled_cpu_gpu_edges(const PlanAdvisorContext& advisor_context,
                                   std::set<int>& blocking_cpu_positions,
                                   std::set<int>& stalled_gpu_positions,
                                   double& summed_gpu_stall_microseconds) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const NodeTimeline& node_timeline = timeline_nodes[node_position];
    const GraphNode* graph_node = node_timeline.node;
    if (graph_node == nullptr || !is_gpu_stream(advisor_context.gpu_timeline, graph_node->stream_index)) {
      continue;
    }
    const double stall_us = node_timeline.breakdown.wait_on_dependency_microseconds;
    if (stall_us <= 0.0) {
      continue;
    }
    bool waited_on_cpu_producer = false;
    for (const int producer_position : node_timeline.cross_stream_producer_positions) {
      if (producer_position < 0 ||
          static_cast<std::size_t>(producer_position) >= timeline_nodes.size()) {
        continue;
      }
      const GraphNode* producer_node = timeline_nodes[producer_position].node;
      if (producer_node != nullptr &&
          !is_gpu_stream(advisor_context.gpu_timeline, producer_node->stream_index)) {
        blocking_cpu_positions.insert(producer_position);
        waited_on_cpu_producer = true;
      }
    }
    if (waited_on_cpu_producer) {
      summed_gpu_stall_microseconds += stall_us;
      stalled_gpu_positions.insert(node_position);
    }
  }
}

BlockingCpuSummary collect_blocking_cpu_producers(const PlanAdvisorContext& advisor_context) {
  BlockingCpuSummary summary;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(advisor_context.gpu_timeline);
  std::set<int> blocking_cpu_positions;
  std::set<int> stalled_gpu_positions;
  collect_stalled_cpu_gpu_edges(advisor_context, blocking_cpu_positions, stalled_gpu_positions,
                                summary.total_gpu_stall_microseconds);
  // Cap summed per-node waits by the interval-union mixed-stream stall so
  // concurrent GPU streams never double-count the same CPU wait interval.
  if (overlap.is_mixed() && overlap.gpu_stalled_on_cpu_microseconds > 0.0) {
    summary.total_gpu_stall_microseconds = std::min(
        summary.total_gpu_stall_microseconds, overlap.gpu_stalled_on_cpu_microseconds);
  }

  for (const int cpu_position : blocking_cpu_positions) {
    summary.participating_positions.push_back(cpu_position);
    const GraphNode* producer_node = timeline_nodes[cpu_position].node;
    double attributed_us = advisor_context.node_position_to_cost_microseconds[cpu_position];
    if (static_cast<std::size_t>(cpu_position) < overlap.node_position_to_overlap.size() &&
        overlap.node_position_to_overlap[cpu_position].is_measured) {
      attributed_us =
          overlap.node_position_to_overlap[cpu_position].critical_path_gpu_stall_microseconds;
    }
    summary.top_cpu_producers.push_back(
        {producer_node->label + " (" + producer_node->op_name + ")", attributed_us});
  }
  for (const int gpu_position : stalled_gpu_positions) {
    summary.participating_positions.push_back(gpu_position);
  }
  std::sort(summary.top_cpu_producers.begin(), summary.top_cpu_producers.end(),
            [](const auto& left, const auto& right) { return left.second > right.second; });
  return summary;
}

std::string format_top_producers(const std::vector<std::pair<std::string, double>>& producers,
                                 double total_stall_us) {
  std::string text;
  std::size_t shown_count = 0;
  for (const auto& [producer_label, producer_us] : producers) {
    if (shown_count >= 3) {
      break;
    }
    const bool is_material = producer_us >= MIN_REPORTED_PRODUCER_STALL_MICROSECONDS &&
                             producer_us >= total_stall_us * MIN_REPORTED_PRODUCER_STALL_SHARE;
    if (shown_count > 0 && !is_material) {
      break;
    }
    if (shown_count > 0) {
      text += ", ";
    }
    text += producer_label + " " + format_microseconds(producer_us);
    ++shown_count;
  }
  return text;
}

} // namespace

void evaluate_cross_stream_stall_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings) {
  const BlockingCpuSummary summary = collect_blocking_cpu_producers(advisor_context);
  const double stall_us = summary.total_gpu_stall_microseconds;
  if (stall_us < MIN_CROSS_STREAM_STALL_MICROSECONDS) {
    return;
  }
  const double reference_us = advisor_context.total_reference_microseconds + stall_us;
  const double stall_share = reference_us > 0.0 ? stall_us / reference_us : 0.0;
  if (stall_share < MIN_CROSS_STREAM_STALL_SHARE) {
    return;
  }

  const std::string producers_text =
      format_top_producers(summary.top_cpu_producers, stall_us);
  AdvisorFinding finding;
  finding.rule_id = "cross_stream_cpu_stall";
  finding.category = "host_gpu_pipelining";
  finding.severity = classify_savings_severity(stall_us, reference_us, 0);
  finding.title = "GPU stalled " + format_microseconds(stall_us) + " (" +
                  format_percent_share(stall_share) + ") waiting on CPU stream producers";
  finding.summary = "GPU kernels waited " + format_microseconds(stall_us) +
                    " on cross-stream CPU dependencies (" + producers_text +
                    ") before launching.";
  finding.recommendation = "Prefetch or overlap CPU stream operations (such as streaming weight "
                           "Loads) ahead of the consuming GPU layer so cross-stream dependencies "
                           "are already satisfied when GPU kernels launch.";
  finding.node_positions = summary.participating_positions;
  finding.estimated_savings_microseconds = stall_us;
  finding.evidence = {
      {"blocking_cpu_producer_count", std::to_string(summary.top_cpu_producers.size())},
      {"gpu_stall_share", format_percent_share(stall_share)},
      {"gpu_stalled_on_cpu_us", format_microseconds(stall_us)},
      {"top_cpu_producers", producers_text},
  };
  findings.push_back(std::move(finding));
}

} // namespace mlx_perf
