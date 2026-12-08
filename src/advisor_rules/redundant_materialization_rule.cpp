#include "advisor_rules/redundant_materialization_rule.h"

#include "text_format.h"

#include <algorithm>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

constexpr std::size_t OVERSIZED_MATERIALIZATION_MIN_BYTES = 1ULL * 1024ULL * 1024ULL;
constexpr std::size_t MINIMUM_REDUCTION_SHRINK_RATIO = 32;

const std::set<std::string_view> TINY_REDUCTION_OPS = {
    "ArgMax", "ArgMin", "ArgPartition", "TopK", "ArgSort", "Reduce", "Sum", "Mean", "Max", "Min"};

AdvisorFinding build_oversized_reduction_finding(const PlanAdvisorContext& advisor_context,
                                                 int producer_position,
                                                 int consumer_position) {
  const GraphNode* producer_node = advisor_context.gpu_timeline.nodes[producer_position].node;
  const GraphNode* consumer_node = advisor_context.gpu_timeline.nodes[consumer_position].node;
  const std::uint64_t avoided_traffic_bytes =
      2ULL * static_cast<std::uint64_t>(producer_node->output_bytes);
  const double consumer_cost = advisor_context.node_position_to_cost_microseconds[consumer_position];
  double saved_microseconds = consumer_cost;
  if (advisor_context.machine_ceilings.is_measured &&
      advisor_context.machine_ceilings.memory_read_bytes_per_second > 0.0) {
    const double traffic_time_us =
        static_cast<double>(avoided_traffic_bytes) /
        advisor_context.machine_ceilings.memory_read_bytes_per_second * 1e6;
    saved_microseconds = std::max(saved_microseconds, traffic_time_us);
  }
  const std::size_t shrink_ratio = consumer_node->output_bytes > 0
      ? producer_node->output_bytes / consumer_node->output_bytes
      : producer_node->output_bytes;

  AdvisorFinding finding;
  finding.rule_id = "oversized_reduction_materialization";
  finding.category = "memory_traffic";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds, avoided_traffic_bytes);
  finding.title = "Large " + format_bytes(producer_node->output_bytes) + " tensor " +
                  producer_node->label + " materialized solely for " + consumer_node->op_name;
  finding.summary = "Node " + producer_node->label + " (" + producer_node->op_name + ", " +
                    producer_node->shape_string + ") writes " +
                    format_bytes(producer_node->output_bytes) +
                    " to unified memory, but its sole consumer " + consumer_node->label + " (" +
                    consumer_node->op_name + ") immediately reduces it by " +
                    std::to_string(shrink_ratio) + "x to " +
                    format_bytes(consumer_node->output_bytes) + ".";
  finding.recommendation = "Fuse " + consumer_node->op_name + " into " + producer_node->op_name +
                           " (for example tiled online ArgMax/TopK or chunked projection) so the "
                           "full intermediate buffer never round-trips through unified memory.";
  finding.node_positions = {producer_position, consumer_position};
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = avoided_traffic_bytes;
  finding.evidence = {
      {"consumer_bytes", std::to_string(consumer_node->output_bytes)},
      {"consumer_op", consumer_node->op_name},
      {"producer_bytes", std::to_string(producer_node->output_bytes)},
      {"producer_op", producer_node->op_name},
      {"shrink_ratio", std::to_string(shrink_ratio) + "x"},
  };
  return finding;
}

AdvisorFinding build_redundant_astype_finding(const PlanAdvisorContext& advisor_context,
                                              int producer_position,
                                              int cast_position) {
  const GraphNode* producer_node = advisor_context.gpu_timeline.nodes[producer_position].node;
  const GraphNode* cast_node = advisor_context.gpu_timeline.nodes[cast_position].node;
  const double saved_microseconds = advisor_context.node_position_to_cost_microseconds[cast_position];
  const std::uint64_t moved_bytes = cast_node->work.bytes_read + cast_node->work.bytes_written > 0
      ? cast_node->work.bytes_read + cast_node->work.bytes_written
      : 2ULL * static_cast<std::uint64_t>(cast_node->output_bytes);

  AdvisorFinding finding;
  finding.rule_id = "redundant_astype";
  finding.category = "dead_work";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds, moved_bytes);
  finding.title = "No-op AsType on " + cast_node->label + " (" + cast_node->dtype_string +
                  " -> " + cast_node->dtype_string + ")";
  finding.summary = "Node " + cast_node->label + " casts tensor " + producer_node->label +
                    " from " + producer_node->dtype_string + " to the identical dtype " +
                    cast_node->dtype_string + ", spending " +
                    format_microseconds(saved_microseconds) + " and moving " +
                    format_bytes(static_cast<std::size_t>(moved_bytes)) + ".";
  finding.recommendation = "Guard or remove the redundant astype() call when the input already "
                           "has dtype " + cast_node->dtype_string + ".";
  finding.node_positions = {producer_position, cast_position};
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = moved_bytes;
  finding.evidence = {
      {"dtype", cast_node->dtype_string},
      {"node", cast_node->label},
      {"producer_node", producer_node->label},
  };
  return finding;
}

void check_oversized_reduction(const PlanAdvisorContext& advisor_context,
                               int producer_position,
                               std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const GraphNode* producer_node = timeline_nodes[producer_position].node;
  const auto& consumers = advisor_context.node_position_to_consumers[producer_position];
  if (consumers.size() != 1 || producer_node->output_bytes < OVERSIZED_MATERIALIZATION_MIN_BYTES) {
    return;
  }
  const int consumer_position = consumers.front();
  const GraphNode* consumer_node = timeline_nodes[consumer_position].node;
  const bool shrinks_enough = consumer_node != nullptr &&
      (consumer_node->output_bytes == 0 ||
       producer_node->output_bytes / MINIMUM_REDUCTION_SHRINK_RATIO >=
           consumer_node->output_bytes);
  if (shrinks_enough && TINY_REDUCTION_OPS.contains(consumer_node->op_name)) {
    findings.push_back(
        build_oversized_reduction_finding(advisor_context, producer_position, consumer_position));
  }
}

void check_redundant_astype(const PlanAdvisorContext& advisor_context,
                            int cast_position,
                            std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const NodeTimeline& node_timeline = timeline_nodes[cast_position];
  const GraphNode* cast_node = node_timeline.node;
  if (cast_node->op_name != "AsType" || node_timeline.input_positions.empty() ||
      advisor_context.node_position_to_launch_count[cast_position] == 0 ||
      cast_node->dtype_string.empty()) {
    return;
  }
  const int producer_position = node_timeline.input_positions.front();
  if (producer_position >= 0 &&
      static_cast<std::size_t>(producer_position) < timeline_nodes.size() &&
      timeline_nodes[producer_position].node != nullptr &&
      timeline_nodes[producer_position].node->dtype_string == cast_node->dtype_string) {
    findings.push_back(
        build_redundant_astype_finding(advisor_context, producer_position, cast_position));
  }
}

} // namespace

void evaluate_redundant_materialization_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    if (timeline_nodes[node_position].node == nullptr) {
      continue;
    }
    check_oversized_reduction(advisor_context, node_position, findings);
    check_redundant_astype(advisor_context, node_position, findings);
  }
}

} // namespace mlx_perf
