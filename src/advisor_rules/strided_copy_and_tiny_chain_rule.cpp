#include "advisor_rules/strided_copy_and_tiny_chain_rule.h"

#include "text_format.h"

#include <algorithm>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

constexpr double MIN_STRIDED_CUSTOM_KERNEL_COST_MICROSECONDS = 50.0;
constexpr std::uint64_t MIN_STRIDED_CONSUMER_BYTES = 256ULL * 1024ULL;
constexpr double MIN_HIDDEN_COPY_COST_MICROSECONDS = 20.0;
constexpr std::size_t MIN_OVERHEAD_CHAIN_LENGTH = 3;
constexpr std::size_t SMALL_OP_MAX_OUTPUT_BYTES = 4ULL * 1024ULL * 1024ULL;
// Minimum recoverable inter-kernel gap across the chain's N - 1 internal edges.
constexpr double MIN_CHAIN_INTERNAL_GAP_MICROSECONDS = 20.0;

const std::set<std::string_view> HEAVYWEIGHT_OPS = {
    "Matmul", "MatMul", "AddMM", "QuantizedMatmul", "GatherMM", "GatherQMM",
    "ScaledDotProductAttention", "Convolution"};

bool has_strided_input(const PlanAdvisorContext& advisor_context, int node_position) {
  const NodeTimeline& node_timeline = advisor_context.gpu_timeline.nodes[node_position];
  if (node_timeline.node->has_non_contiguous_input) {
    return true;
  }
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (const int input_position : node_timeline.input_positions) {
    if (input_position >= 0 &&
        static_cast<std::size_t>(input_position) < timeline_nodes.size() &&
        timeline_nodes[input_position].node != nullptr &&
        !timeline_nodes[input_position].node->is_row_contiguous) {
      return true;
    }
  }
  return false;
}

int find_first_strided_producer(const PlanAdvisorContext& advisor_context, int node_position) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (const int input_position : timeline_nodes[node_position].input_positions) {
    if (input_position >= 0 &&
        static_cast<std::size_t>(input_position) < timeline_nodes.size() &&
        timeline_nodes[input_position].node != nullptr &&
        !timeline_nodes[input_position].node->is_row_contiguous) {
      return input_position;
    }
  }
  return -1;
}

AdvisorFinding build_strided_input_finding(const PlanAdvisorContext& advisor_context,
                                           int node_position,
                                           int strided_producer,
                                           bool is_hidden_copy) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const GraphNode* graph_node = timeline_nodes[node_position].node;
  const double node_cost_us = advisor_context.node_position_to_cost_microseconds[node_position];
  const std::uint64_t copy_bytes =
      graph_node->work.bytes_read + graph_node->work.bytes_written > 0
          ? graph_node->work.bytes_read + graph_node->work.bytes_written
          : 2ULL * static_cast<std::uint64_t>(graph_node->output_bytes);
  const double saved_us = is_hidden_copy ? node_cost_us : node_cost_us * 0.35;
  const std::uint64_t saved_bytes = is_hidden_copy ? copy_bytes : 0;
  const std::string op_display =
      graph_node->kernel_name.empty() ? graph_node->op_name : graph_node->kernel_name;

  AdvisorFinding finding;
  finding.rule_id = "non_contiguous_input_or_copy";
  finding.category = "memory_layout";
  finding.severity = classify_savings_severity(
      saved_us, advisor_context.total_reference_microseconds, saved_bytes);
  finding.title = is_hidden_copy
      ? "Hidden contiguity copy on " + graph_node->label + " from strided input"
      : op_display + " (" + graph_node->label + ") reads a non-row-contiguous input";
  finding.summary = is_hidden_copy
      ? "Node " + graph_node->label + " (" + graph_node->op_name +
            ") materializes a contiguous copy of a strided view, spending " +
            format_microseconds(node_cost_us) + " and moving " +
            format_bytes(static_cast<std::size_t>(copy_bytes)) + "."
      : "Node " + graph_node->label + " (" + op_display +
            ") consumes a non-row-contiguous tensor (" + format_microseconds(node_cost_us) +
            "), which defeats coalesced loads or forces internal strided indexing.";
  finding.recommendation = "Split along an outer axis or adjust upstream projection layout so "
                           "the consumer receives a row-contiguous view without an extra copy.";
  if (strided_producer >= 0) {
    finding.node_positions.push_back(strided_producer);
  }
  finding.node_positions.push_back(node_position);
  finding.estimated_savings_microseconds = saved_us;
  finding.estimated_savings_bytes = saved_bytes;
  finding.evidence = {
      {"copy_or_moved_bytes", std::to_string(copy_bytes)},
      {"is_hidden_copy", is_hidden_copy ? "true" : "false"},
      {"node", graph_node->label},
      {"op_name", op_display},
  };
  if (strided_producer >= 0) {
    finding.evidence["strided_producer"] = timeline_nodes[strided_producer].node->label;
  }
  return finding;
}

void evaluate_non_contiguous_inputs(const PlanAdvisorContext& advisor_context,
                                    std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const GraphNode* graph_node = timeline_nodes[node_position].node;
    if (graph_node == nullptr || !has_strided_input(advisor_context, node_position)) {
      continue;
    }
    const bool is_hidden_copy =
        graph_node->op_name == "Copy" || graph_node->op_name == "Contiguous";
    const bool is_strided_custom_or_compiled =
        graph_node->op_name == "CustomKernel" || graph_node->op_name.rfind("Compiled", 0) == 0;
    const double node_cost_us = advisor_context.node_position_to_cost_microseconds[node_position];
    const std::uint64_t copy_bytes =
        graph_node->work.bytes_read + graph_node->work.bytes_written > 0
            ? graph_node->work.bytes_read + graph_node->work.bytes_written
            : 2ULL * static_cast<std::uint64_t>(graph_node->output_bytes);
    if (is_hidden_copy) {
      if (node_cost_us < MIN_HIDDEN_COPY_COST_MICROSECONDS &&
          copy_bytes < MIN_STRIDED_CONSUMER_BYTES) {
        continue;
      }
    } else if (!is_strided_custom_or_compiled ||
               node_cost_us < MIN_STRIDED_CUSTOM_KERNEL_COST_MICROSECONDS ||
               copy_bytes < MIN_STRIDED_CONSUMER_BYTES) {
      continue;
    }
    const int strided_producer = find_first_strided_producer(advisor_context, node_position);
    findings.push_back(build_strided_input_finding(
        advisor_context, node_position, strided_producer, is_hidden_copy));
  }
}

// Measures only the uncovered GPU dispatch gap between two consecutive chain
// nodes, never queue wait accumulated behind an unrelated heavy predecessor.
double compute_internal_edge_gap_microseconds(const PlanAdvisorContext& advisor_context,
                                              int producer_position,
                                              int consumer_position) {
  const NodeTimeline& producer = advisor_context.gpu_timeline.nodes[producer_position];
  const NodeTimeline& consumer = advisor_context.gpu_timeline.nodes[consumer_position];
  const double consumer_scheduler_delay_us =
      std::max(0.0, consumer.breakdown.scheduler_delay_microseconds);
  if (producer.timestamps.has_gpu_window && consumer.timestamps.has_gpu_window) {
    const double raw_gap_us = std::max(
        0.0,
        consumer.timestamps.gpu_started_microseconds -
            producer.timestamps.gpu_finished_microseconds);
    // If another unrelated kernel ran between producer and consumer on this
    // stream, raw_gap_us includes that kernel's compute; bound by scheduler delay.
    if (consumer.previous_on_stream_position >= 0 &&
        consumer.previous_on_stream_position != producer_position) {
      return std::min(raw_gap_us, consumer_scheduler_delay_us);
    }
    return raw_gap_us;
  }
  return consumer_scheduler_delay_us;
}

double compute_node_dispatch_overhead_microseconds(const PlanAdvisorContext& advisor_context,
                                                   int node_position) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const NodeTimeline& node_timeline = timeline_nodes[node_position];
  double max_dispatch_gap_us = std::max(0.0, node_timeline.breakdown.scheduler_delay_microseconds);
  const int node_stream = node_timeline.node->stream_index;
  for (const int input_position : node_timeline.input_positions) {
    if (input_position >= 0 &&
        static_cast<std::size_t>(input_position) < timeline_nodes.size() &&
        timeline_nodes[input_position].node != nullptr &&
        timeline_nodes[input_position].node->stream_index == node_stream) {
      max_dispatch_gap_us = std::max(
          max_dispatch_gap_us,
          compute_internal_edge_gap_microseconds(advisor_context, input_position, node_position));
    }
  }
  // A chain head queued behind a heavy predecessor may start with zero delay of
  // its own while still creating a dispatch gap to its immediate same-stream consumer.
  for (const int consumer_position : advisor_context.node_position_to_consumers[node_position]) {
    if (timeline_nodes[consumer_position].node != nullptr &&
        timeline_nodes[consumer_position].node->stream_index == node_stream) {
      max_dispatch_gap_us = std::max(
          max_dispatch_gap_us,
          compute_internal_edge_gap_microseconds(advisor_context, node_position, consumer_position));
    }
  }
  return max_dispatch_gap_us;
}

bool is_tiny_chain_node(const PlanAdvisorContext& advisor_context, int node_position) {
  const GraphNode* graph_node = advisor_context.gpu_timeline.nodes[node_position].node;
  if (graph_node == nullptr || HEAVYWEIGHT_OPS.contains(graph_node->op_name) ||
      advisor_context.node_position_to_launch_count[node_position] == 0 ||
      graph_node->output_bytes > SMALL_OP_MAX_OUTPUT_BYTES) {
    return false;
  }
  // Exclude stream-queue wait behind unrelated predecessors: require the node's
  // own dispatch gap (not wait_on_gpu) to exceed its compute cost.
  const double dispatch_overhead_us =
      compute_node_dispatch_overhead_microseconds(advisor_context, node_position);
  return dispatch_overhead_us > 0.0 &&
         dispatch_overhead_us > advisor_context.node_position_to_cost_microseconds[node_position];
}

int find_next_tiny_chain_consumer(const PlanAdvisorContext& advisor_context,
                                  const std::vector<bool>& is_eligible,
                                  const std::vector<bool>& is_visited,
                                  int node_position) {
  const int node_stream = advisor_context.gpu_timeline.nodes[node_position].node->stream_index;
  int next_consumer = -1;
  for (const int consumer_position : advisor_context.node_position_to_consumers[node_position]) {
    if (is_eligible[consumer_position] && !is_visited[consumer_position] &&
        advisor_context.gpu_timeline.nodes[consumer_position].node->stream_index == node_stream) {
      if (next_consumer != -1) {
        return -1;
      }
      next_consumer = consumer_position;
    }
  }
  return next_consumer;
}

struct TinyChainMetrics {
  double sum_compute_us = 0.0;
  double sum_internal_gap_us = 0.0;
  std::uint64_t intermediate_traffic_bytes = 0;
  double recoverable_us = 0.0;
};

TinyChainMetrics compute_tiny_chain_metrics(const PlanAdvisorContext& advisor_context,
                                            const std::vector<int>& chain_positions) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  TinyChainMetrics metrics;
  for (std::size_t chain_index = 0; chain_index < chain_positions.size(); ++chain_index) {
    const int position = chain_positions[chain_index];
    metrics.sum_compute_us += advisor_context.node_position_to_cost_microseconds[position];
    if (chain_index + 1 < chain_positions.size()) {
      const int next_position = chain_positions[chain_index + 1];
      metrics.sum_internal_gap_us +=
          compute_internal_edge_gap_microseconds(advisor_context, position, next_position);
      if (advisor_context.node_position_to_consumers[position].size() == 1) {
        metrics.intermediate_traffic_bytes +=
            2ULL * static_cast<std::uint64_t>(timeline_nodes[position].node->output_bytes);
      }
    }
  }
  double bandwidth_saved_us = 0.0;
  if (advisor_context.machine_ceilings.is_measured &&
      advisor_context.machine_ceilings.memory_read_bytes_per_second > 0.0) {
    bandwidth_saved_us =
        static_cast<double>(metrics.intermediate_traffic_bytes) /
        advisor_context.machine_ceilings.memory_read_bytes_per_second * 1e6;
    // Eliminated intermediate memory traffic cannot save more compute time than
    // the chain itself spent executing on the GPU (including 0 µs chains).
    bandwidth_saved_us = std::min(bandwidth_saved_us, std::max(0.0, metrics.sum_compute_us));
  }
  metrics.recoverable_us = metrics.sum_internal_gap_us + bandwidth_saved_us;
  return metrics;
}

AdvisorFinding build_tiny_chain_finding(const PlanAdvisorContext& advisor_context,
                                        const std::vector<int>& chain_positions,
                                        const TinyChainMetrics& metrics) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const std::size_t internal_transitions = chain_positions.size() - 1;
  AdvisorFinding finding;
  finding.rule_id = "tiny_kernel_fusion_chain";
  finding.category = "kernel_fusion";
  finding.severity = classify_savings_severity(
      metrics.recoverable_us, advisor_context.total_reference_microseconds,
      metrics.intermediate_traffic_bytes);
  finding.title = "Launch-overhead-dominated chain of " +
                  std::to_string(chain_positions.size()) + " tiny ops (" +
                  timeline_nodes[chain_positions.front()].node->label + ".." +
                  timeline_nodes[chain_positions.back()].node->label + ")";
  finding.summary = "Chain loses " + format_microseconds(metrics.sum_internal_gap_us) +
                    " in inter-kernel GPU dispatch gaps across " +
                    std::to_string(internal_transitions) +
                    " internal transitions versus only " +
                    format_microseconds(metrics.sum_compute_us) + " in GPU compute across " +
                    std::to_string(chain_positions.size()) + " launches.";
  finding.recommendation = "Fuse this tiny sequential chain with mlx::core::compile or a single "
                           "custom fused kernel to eliminate " +
                           std::to_string(internal_transitions) + " command dispatches.";
  finding.node_positions = chain_positions;
  finding.estimated_savings_microseconds = metrics.recoverable_us;
  finding.estimated_savings_bytes = metrics.intermediate_traffic_bytes;
  finding.evidence = {
      {"chain_length", std::to_string(chain_positions.size())},
      {"internal_gap_us", format_microseconds(metrics.sum_internal_gap_us)},
      {"intermediate_traffic_bytes", std::to_string(metrics.intermediate_traffic_bytes)},
      {"sum_compute_us", format_microseconds(metrics.sum_compute_us)},
      {"sum_overhead_us", format_microseconds(metrics.sum_internal_gap_us)},
  };
  return finding;
}

void evaluate_launch_overhead_chains(const PlanAdvisorContext& advisor_context,
                                     std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const std::size_t node_count = timeline_nodes.size();
  std::vector<bool> is_eligible(node_count, false);
  for (std::size_t node_position = 0; node_position < node_count; ++node_position) {
    is_eligible[node_position] =
        is_tiny_chain_node(advisor_context, static_cast<int>(node_position));
  }
  std::vector<bool> is_visited(node_count, false);
  for (std::size_t start_position = 0; start_position < node_count; ++start_position) {
    if (!is_eligible[start_position] || is_visited[start_position]) {
      continue;
    }
    std::vector<int> chain_positions;
    int current_position = static_cast<int>(start_position);
    while (current_position != -1 && !is_visited[current_position]) {
      is_visited[current_position] = true;
      chain_positions.push_back(current_position);
      current_position = find_next_tiny_chain_consumer(
          advisor_context, is_eligible, is_visited, current_position);
    }
    if (chain_positions.size() < MIN_OVERHEAD_CHAIN_LENGTH) {
      continue;
    }
    const TinyChainMetrics metrics = compute_tiny_chain_metrics(advisor_context, chain_positions);
    if (metrics.sum_internal_gap_us > metrics.sum_compute_us &&
        metrics.sum_internal_gap_us >= MIN_CHAIN_INTERNAL_GAP_MICROSECONDS) {
      findings.push_back(build_tiny_chain_finding(advisor_context, chain_positions, metrics));
    }
  }
}

} // namespace

void evaluate_strided_copy_and_tiny_chain_rule(const PlanAdvisorContext& advisor_context,
                                               std::vector<AdvisorFinding>& findings) {
  evaluate_non_contiguous_inputs(advisor_context, findings);
  evaluate_launch_overhead_chains(advisor_context, findings);
}

} // namespace mlx_perf
