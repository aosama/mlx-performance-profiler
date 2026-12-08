#include "advisor_rules/sparse_gather_amplification_rule.h"

#include "text_format.h"

#include <cstdio>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

const std::set<std::string_view> GATHER_CONSUMER_OPS = {
    "ScaledDotProductAttention", "Matmul", "MatMul", "QuantizedMatmul"};

const std::set<std::string_view> TRANSPARENT_VIEW_OPS = {
    "Reshape", "Transpose", "Broadcast", "BroadcastAxes", "ExpandDims", "Squeeze"};

// Walks backwards through zero-launch view ops to find an upstream Gather/Take.
int trace_back_to_gather(const PlanAdvisorContext& advisor_context, int start_position) {
  int current_position = start_position;
  std::set<int> visited_positions;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  while (current_position >= 0 &&
         static_cast<std::size_t>(current_position) < timeline_nodes.size() &&
         visited_positions.insert(current_position).second) {
    const GraphNode* current_node = timeline_nodes[current_position].node;
    if (current_node == nullptr) {
      return -1;
    }
    if (current_node->op_name == "Gather" || current_node->op_name == "Take") {
      return current_position;
    }
    if (!TRANSPARENT_VIEW_OPS.contains(current_node->op_name) ||
        timeline_nodes[current_position].input_positions.empty()) {
      return -1;
    }
    current_position = timeline_nodes[current_position].input_positions.front();
  }
  return -1;
}

std::uint64_t resolve_gather_source_bytes(const PlanAdvisorContext& advisor_context,
                                          int gather_position) {
  const NodeTimeline& gather_timeline = advisor_context.gpu_timeline.nodes[gather_position];
  if (!gather_timeline.input_positions.empty()) {
    const int source_position = gather_timeline.input_positions.front();
    if (source_position >= 0 &&
        static_cast<std::size_t>(source_position) < advisor_context.gpu_timeline.nodes.size() &&
        advisor_context.gpu_timeline.nodes[source_position].node != nullptr) {
      return static_cast<std::uint64_t>(
          advisor_context.gpu_timeline.nodes[source_position].node->output_bytes);
    }
  }
  return static_cast<std::uint64_t>(gather_timeline.node->primary_input_bytes);
}

std::string format_ratio(double ratio) {
  char formatted_ratio[24];
  std::snprintf(formatted_ratio, sizeof(formatted_ratio), "%.2fx", ratio);
  return formatted_ratio;
}

struct GatherPipelineTotals {
  std::vector<int> gather_positions;
  std::uint64_t gather_pipeline_bytes = 0;
  std::uint64_t single_scan_bytes = 0;
  double gather_cost_microseconds = 0.0;
};

GatherPipelineTotals collect_gather_inputs(const PlanAdvisorContext& advisor_context,
                                           int consumer_position) {
  GatherPipelineTotals totals;
  std::set<int> seen_gathers;
  std::set<std::uintptr_t> seen_source_ids;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (const int input_position : timeline_nodes[consumer_position].input_positions) {
    const int gather_position = trace_back_to_gather(advisor_context, input_position);
    if (gather_position == -1 || !seen_gathers.insert(gather_position).second) {
      continue;
    }
    const GraphNode* gather_node = timeline_nodes[gather_position].node;
    const std::uint64_t source_bytes = resolve_gather_source_bytes(advisor_context, gather_position);
    if (source_bytes == 0 || gather_node->output_bytes == 0) {
      continue;
    }
    // Materializing a gathered tensor moves: read source + write gathered + consumer read.
    const std::uint64_t gather_rw_bytes =
        gather_node->work.bytes_read + gather_node->work.bytes_written > 0
            ? gather_node->work.bytes_read + gather_node->work.bytes_written
            : 2ULL * static_cast<std::uint64_t>(gather_node->output_bytes);
    totals.gather_pipeline_bytes +=
        gather_rw_bytes + static_cast<std::uint64_t>(gather_node->output_bytes);
    totals.gather_cost_microseconds +=
        advisor_context.node_position_to_cost_microseconds[gather_position];
    totals.gather_positions.push_back(gather_position);

    const std::uintptr_t source_key = gather_node->primary_input_array_id != 0
        ? gather_node->primary_input_array_id
        : static_cast<std::uintptr_t>(gather_position + 1);
    if (seen_source_ids.insert(source_key).second) {
      totals.single_scan_bytes += source_bytes;
    }
  }
  return totals;
}

AdvisorFinding build_gather_amplification_finding(const PlanAdvisorContext& advisor_context,
                                                  int consumer_position,
                                                  const GatherPipelineTotals& totals) {
  const GraphNode* consumer_node = advisor_context.gpu_timeline.nodes[consumer_position].node;
  const std::uint64_t excess_bytes = totals.gather_pipeline_bytes - totals.single_scan_bytes;
  const double amplification_ratio = static_cast<double>(totals.gather_pipeline_bytes) /
                                     static_cast<double>(totals.single_scan_bytes);
  double saved_microseconds = totals.gather_cost_microseconds *
                              (static_cast<double>(excess_bytes) /
                               static_cast<double>(totals.gather_pipeline_bytes));
  if (advisor_context.machine_ceilings.is_measured &&
      advisor_context.machine_ceilings.memory_read_bytes_per_second > 0.0) {
    const double bandwidth_time_us =
        static_cast<double>(excess_bytes) /
        advisor_context.machine_ceilings.memory_read_bytes_per_second * 1e6;
    if (bandwidth_time_us > saved_microseconds) {
      saved_microseconds = bandwidth_time_us;
    }
  }

  AdvisorFinding finding;
  finding.rule_id = "sparse_gather_amplification";
  finding.category = "memory_traffic";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds, excess_bytes);
  finding.title = "Gather before " + consumer_node->op_name + " (" + consumer_node->label +
                  ") amplifies memory traffic " + format_ratio(amplification_ratio) +
                  " over a single scan";
  finding.summary = std::to_string(totals.gather_positions.size()) +
                    " Gather/Take op(s) feeding " + consumer_node->label + " (" +
                    consumer_node->op_name + ") move " +
                    format_bytes(static_cast<std::size_t>(totals.gather_pipeline_bytes)) +
                    " (read + write + consume) versus " +
                    format_bytes(static_cast<std::size_t>(totals.single_scan_bytes)) +
                    " for a single masked scan of the un-gathered source tensor(s), adding " +
                    format_bytes(static_cast<std::size_t>(excess_bytes)) + " of excess traffic.";
  finding.recommendation = "Scan the un-gathered source tensor(s) with a mask (or an in-place "
                           "indexed kernel) until context length crosses the break-even point "
                           "(key_count > 3 * budget * query_rows) where gathering saves traffic.";
  finding.node_positions = totals.gather_positions;
  finding.node_positions.push_back(consumer_position);
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = excess_bytes;
  finding.evidence = {
      {"amplification_ratio", format_ratio(amplification_ratio)},
      {"consumer_node", consumer_node->label},
      {"excess_bytes", std::to_string(excess_bytes)},
      {"gather_pipeline_bytes", std::to_string(totals.gather_pipeline_bytes)},
      {"single_scan_bytes", std::to_string(totals.single_scan_bytes)},
  };
  return finding;
}

} // namespace

void evaluate_sparse_gather_amplification_rule(const PlanAdvisorContext& advisor_context,
                                               std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int consumer_position = 0; consumer_position < static_cast<int>(timeline_nodes.size());
       ++consumer_position) {
    const GraphNode* consumer_node = timeline_nodes[consumer_position].node;
    if (consumer_node == nullptr || !GATHER_CONSUMER_OPS.contains(consumer_node->op_name)) {
      continue;
    }
    const GatherPipelineTotals totals = collect_gather_inputs(advisor_context, consumer_position);
    if (!totals.gather_positions.empty() && totals.single_scan_bytes > 0 &&
        totals.gather_pipeline_bytes > totals.single_scan_bytes) {
      findings.push_back(
          build_gather_amplification_finding(advisor_context, consumer_position, totals));
    }
  }
}

} // namespace mlx_perf
