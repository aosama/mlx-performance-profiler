#include "advisor_rules/sibling_projection_fusion_rule.h"

#include "text_format.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

const std::set<std::string_view> SIBLING_PROJECTION_OPS = {
    "Matmul", "MatMul", "AddMM", "QuantizedMatmul"};

// Conservative fallback scheduling overhead per eliminated launch when per-node
// GPU scheduling was not individually measured (e.g., per_stage runs).
constexpr double FALLBACK_LAUNCH_OVERHEAD_MICROSECONDS = 5.0;

struct SiblingGroupKey {
  int producer_position = -1;
  int stream_index = 0;
  std::string op_name;
  std::string dtype_string;

  auto operator<=>(const SiblingGroupKey&) const = default;
};

double estimate_sibling_savings_microseconds(const PlanAdvisorContext& advisor_context,
                                             const std::vector<int>& sibling_positions,
                                             std::uint64_t redundant_activation_bytes) {
  double bandwidth_saved_microseconds = 0.0;
  if (advisor_context.machine_ceilings.is_measured &&
      advisor_context.machine_ceilings.memory_read_bytes_per_second > 0.0) {
    bandwidth_saved_microseconds =
        static_cast<double>(redundant_activation_bytes) /
        advisor_context.machine_ceilings.memory_read_bytes_per_second * 1e6;
  }
  double launch_saved_microseconds = 0.0;
  double total_sibling_cost_microseconds = 0.0;
  for (std::size_t sibling_index = 0; sibling_index < sibling_positions.size(); ++sibling_index) {
    const int position = sibling_positions[sibling_index];
    total_sibling_cost_microseconds +=
        advisor_context.node_position_to_cost_microseconds[position];
    if (sibling_index == 0) {
      continue;
    }
    const double scheduling_us =
        advisor_context.gpu_timeline.nodes[position].breakdown.scheduler_delay_microseconds;
    launch_saved_microseconds += scheduling_us > 0.0
        ? scheduling_us
        : FALLBACK_LAUNCH_OVERHEAD_MICROSECONDS;
  }
  const double raw_savings = bandwidth_saved_microseconds + launch_saved_microseconds;
  if (total_sibling_cost_microseconds > 0.0) {
    return std::min(raw_savings, total_sibling_cost_microseconds * 0.5);
  }
  return raw_savings;
}

std::string join_sibling_labels(const PlanAdvisorContext& advisor_context,
                                const std::vector<int>& sibling_positions) {
  std::string joined_labels;
  for (std::size_t sibling_index = 0; sibling_index < sibling_positions.size(); ++sibling_index) {
    if (sibling_index > 0) {
      joined_labels += ", ";
    }
    joined_labels += advisor_context.gpu_timeline.nodes[sibling_positions[sibling_index]].node->label;
  }
  return joined_labels;
}

AdvisorFinding build_sibling_finding(const PlanAdvisorContext& advisor_context,
                                     const SiblingGroupKey& group_key,
                                     const std::vector<int>& sibling_positions) {
  const GraphNode* producer_node =
      advisor_context.gpu_timeline.nodes[group_key.producer_position].node;
  const std::size_t sibling_count = sibling_positions.size();
  const std::uint64_t redundant_activation_bytes =
      static_cast<std::uint64_t>(sibling_count - 1) *
      static_cast<std::uint64_t>(producer_node->output_bytes);
  const double saved_microseconds = estimate_sibling_savings_microseconds(
      advisor_context, sibling_positions, redundant_activation_bytes);
  const std::string sibling_labels = join_sibling_labels(advisor_context, sibling_positions);

  AdvisorFinding finding;
  finding.rule_id = "sibling_projection_fusion";
  finding.category = "kernel_fusion";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds,
      redundant_activation_bytes);
  finding.title = std::to_string(sibling_count) + " sibling " + group_key.op_name +
                  " projections share input " + producer_node->label;
  finding.summary = "Nodes " + sibling_labels + " execute " + std::to_string(sibling_count) +
                    " separate " + group_key.op_name + " launches on stream " +
                    std::to_string(group_key.stream_index) + " reading the same producer tensor " +
                    producer_node->label + " (" + producer_node->shape_string + ", " +
                    format_bytes(producer_node->output_bytes) + "), causing " +
                    std::to_string(sibling_count - 1) + " redundant activation read(s) (" +
                    format_bytes(static_cast<std::size_t>(redundant_activation_bytes)) + ").";
  finding.recommendation = "Concatenate the sibling projection weights along the output dimension "
                           "into one fused " + group_key.op_name +
                           " (for example fused QKV or Gate+Up) followed by a zero-copy Split.";
  finding.node_positions = sibling_positions;
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = redundant_activation_bytes;
  finding.evidence = {
      {"op_name", group_key.op_name},
      {"producer_bytes", std::to_string(producer_node->output_bytes)},
      {"producer_node", producer_node->label},
      {"producer_shape", producer_node->shape_string},
      {"sibling_count", std::to_string(sibling_count)},
  };
  return finding;
}

} // namespace

void evaluate_sibling_projection_fusion_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings) {
  std::map<SiblingGroupKey, std::vector<int>> group_to_siblings;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const NodeTimeline& node_timeline = timeline_nodes[node_position];
    if (node_timeline.node == nullptr ||
        !SIBLING_PROJECTION_OPS.contains(node_timeline.node->op_name) ||
        node_timeline.input_positions.empty()) {
      continue;
    }
    const int activation_producer = node_timeline.input_positions.front();
    if (activation_producer < 0 ||
        static_cast<std::size_t>(activation_producer) >= timeline_nodes.size() ||
        timeline_nodes[activation_producer].node == nullptr ||
        timeline_nodes[activation_producer].node->output_bytes == 0) {
      continue;
    }
    const SiblingGroupKey group_key{activation_producer, node_timeline.node->stream_index,
                                    node_timeline.node->op_name, node_timeline.node->dtype_string};
    group_to_siblings[group_key].push_back(node_position);
  }
  for (const auto& [group_key, sibling_positions] : group_to_siblings) {
    if (sibling_positions.size() >= 2) {
      findings.push_back(build_sibling_finding(advisor_context, group_key, sibling_positions));
    }
  }
}

} // namespace mlx_perf
