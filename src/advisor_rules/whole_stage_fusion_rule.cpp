#include "advisor_rules/whole_stage_fusion_rule.h"

#include "text_format.h"

#include <algorithm>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

constexpr std::size_t MINIMUM_FUSION_CHAIN_LENGTH = 3;
constexpr double UNDER_OCCUPIED_CORE_COVERAGE_THRESHOLD = 0.25;
constexpr std::size_t SMALL_INTERMEDIATE_MAX_BYTES = 4ULL * 1024ULL * 1024ULL;
constexpr double FALLBACK_FUSION_TIME_SAVINGS_RATIO = 0.4;

const std::set<std::string_view> HEAVYWEIGHT_NON_FUSIBLE_OPS = {
    "Matmul", "MatMul", "AddMM", "QuantizedMatmul", "GatherMM", "GatherQMM",
    "ScaledDotProductAttention", "Convolution"};

// A node is eligible for whole-stage fusion when it is a non-heavyweight
// launched kernel with small intermediates that either underfills GPU cores
// (<25% core coverage) or is neither bandwidth- nor arithmetic-limited.
bool is_fusion_candidate(const PlanAdvisorContext& advisor_context, int node_position) {
  const GraphNode* graph_node = advisor_context.gpu_timeline.nodes[node_position].node;
  const NodeExecutionProfile& profile = advisor_context.node_position_to_profile[node_position];
  if (graph_node == nullptr || HEAVYWEIGHT_NON_FUSIBLE_OPS.contains(graph_node->op_name) ||
      profile.semantics.is_opaque_custom_kernel) {
    return false;
  }
  // Zero-launch views (Reshape, Broadcast) already cost no dispatch.
  if (profile.launch_count == 0) {
    return false;
  }
  if (graph_node->output_bytes > SMALL_INTERMEDIATE_MAX_BYTES) {
    return false;
  }
  const bool is_under_occupied =
      profile.highest_core_coverage >= 0.0 &&
      profile.highest_core_coverage < UNDER_OCCUPIED_CORE_COVERAGE_THRESHOLD;
  const bool is_launch_bound =
      profile.work_stats_status == WorkStatisticsStatus::complete &&
      advisor_context.node_position_to_work_judgement[node_position].limited_by ==
          WorkLimit::neither;
  return is_under_occupied || is_launch_bound;
}

int find_next_chain_consumer(const PlanAdvisorContext& advisor_context,
                             const std::vector<bool>& is_candidate,
                             const std::vector<bool>& is_visited,
                             int node_position) {
  const int node_stream = advisor_context.gpu_timeline.nodes[node_position].node->stream_index;
  int next_consumer = -1;
  for (const int consumer_position : advisor_context.node_position_to_consumers[node_position]) {
    if (is_candidate[consumer_position] && !is_visited[consumer_position] &&
        advisor_context.gpu_timeline.nodes[consumer_position].node->stream_index == node_stream) {
      if (next_consumer != -1) {
        return -1;
      }
      next_consumer = consumer_position;
    }
  }
  return next_consumer;
}

double estimate_chain_savings_microseconds(const PlanAdvisorContext& advisor_context,
                                           const std::vector<int>& chain_positions,
                                           std::uint64_t intermediate_traffic_bytes,
                                           double chain_cost_microseconds) {
  double scheduling_saved_us = 0.0;
  for (std::size_t chain_index = 1; chain_index < chain_positions.size(); ++chain_index) {
    scheduling_saved_us +=
        advisor_context.gpu_timeline.nodes[chain_positions[chain_index]]
            .breakdown.scheduler_delay_microseconds;
  }
  double bandwidth_saved_us = 0.0;
  if (advisor_context.machine_ceilings.is_measured &&
      advisor_context.machine_ceilings.memory_read_bytes_per_second > 0.0) {
    bandwidth_saved_us = static_cast<double>(intermediate_traffic_bytes) /
                         advisor_context.machine_ceilings.memory_read_bytes_per_second * 1e6;
  }
  const double modeled_savings = scheduling_saved_us + bandwidth_saved_us;
  if (modeled_savings > 0.0) {
    return chain_cost_microseconds > 0.0
        ? std::min(modeled_savings, chain_cost_microseconds * 0.75)
        : modeled_savings;
  }
  return chain_cost_microseconds * FALLBACK_FUSION_TIME_SAVINGS_RATIO;
}

AdvisorFinding build_fusion_chain_finding(const PlanAdvisorContext& advisor_context,
                                          const std::vector<int>& chain_positions) {
  double chain_cost_microseconds = 0.0;
  std::uint64_t intermediate_traffic_bytes = 0;
  std::string op_sequence;
  for (std::size_t chain_index = 0; chain_index < chain_positions.size(); ++chain_index) {
    const int position = chain_positions[chain_index];
    const GraphNode* graph_node = advisor_context.gpu_timeline.nodes[position].node;
    chain_cost_microseconds += advisor_context.node_position_to_cost_microseconds[position];
    if (chain_index + 1 < chain_positions.size()) {
      // Each internal intermediate is written by its producer and read back by its consumer.
      intermediate_traffic_bytes += 2ULL * static_cast<std::uint64_t>(graph_node->output_bytes);
    }
    if (chain_index > 0) {
      op_sequence += " -> ";
    }
    op_sequence += graph_node->op_name;
  }
  const double saved_microseconds = estimate_chain_savings_microseconds(
      advisor_context, chain_positions, intermediate_traffic_bytes, chain_cost_microseconds);
  const std::size_t eliminated_launches = chain_positions.size() - 1;

  AdvisorFinding finding;
  finding.rule_id = "whole_stage_fusion";
  finding.category = "kernel_fusion";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds,
      intermediate_traffic_bytes);
  finding.title = "Unfused chain of " + std::to_string(chain_positions.size()) +
                  " launch-bound ops (" +
                  advisor_context.gpu_timeline.nodes[chain_positions.front()].node->label + ".." +
                  advisor_context.gpu_timeline.nodes[chain_positions.back()].node->label + ")";
  finding.summary = "Chain (" + op_sequence + ") executes " +
                    std::to_string(chain_positions.size()) +
                    " separate under-occupied or launch-bound kernels totalling " +
                    format_microseconds(chain_cost_microseconds) + " and moving " +
                    format_bytes(static_cast<std::size_t>(intermediate_traffic_bytes)) +
                    " of intermediate traffic.";
  finding.recommendation = "Fuse this sequence with mlx::core::compile or a single custom fused "
                           "kernel to eliminate " + std::to_string(eliminated_launches) +
                           " kernel launch(es) and keep intermediates in registers.";
  finding.node_positions = chain_positions;
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = intermediate_traffic_bytes;
  finding.evidence = {
      {"chain_length", std::to_string(chain_positions.size())},
      {"eliminated_launches", std::to_string(eliminated_launches)},
      {"op_sequence", op_sequence},
  };
  return finding;
}

} // namespace

void evaluate_whole_stage_fusion_rule(const PlanAdvisorContext& advisor_context,
                                      std::vector<AdvisorFinding>& findings) {
  const std::size_t node_count = advisor_context.gpu_timeline.nodes.size();
  std::vector<bool> is_candidate(node_count, false);
  for (std::size_t position = 0; position < node_count; ++position) {
    is_candidate[position] = is_fusion_candidate(advisor_context, static_cast<int>(position));
  }
  std::vector<bool> is_visited(node_count, false);
  // Nodes are topologically ordered, so any unvisited candidate is the head of
  // a maximal linear chain (including branches immediately after a fan-out).
  for (std::size_t start_position = 0; start_position < node_count; ++start_position) {
    if (!is_candidate[start_position] || is_visited[start_position]) {
      continue;
    }
    std::vector<int> chain_positions;
    int current_position = static_cast<int>(start_position);
    while (current_position != -1 && !is_visited[current_position]) {
      is_visited[current_position] = true;
      chain_positions.push_back(current_position);
      current_position = find_next_chain_consumer(
          advisor_context, is_candidate, is_visited, current_position);
    }
    if (chain_positions.size() >= MINIMUM_FUSION_CHAIN_LENGTH) {
      findings.push_back(build_fusion_chain_finding(advisor_context, chain_positions));
    }
  }
}

} // namespace mlx_perf
