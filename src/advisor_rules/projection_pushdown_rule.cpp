#include "advisor_rules/projection_pushdown_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

// Operations whose output at token row r depends only on input row r (along the
// penultimate sequence axis), so slicing rows before them preserves math.
const std::set<std::string_view> STATELESS_ROW_WISE_OPS = {
    "Matmul", "MatMul", "AddMM", "QuantizedMatmul", "GatherMM", "GatherQMM",
    "RMSNorm", "LayerNorm", "Add", "Subtract", "Multiply", "Divide",
    "Sigmoid", "SiLU", "GELU", "Exp", "Sqrt", "Rsqrt", "Square",
    "Softmax", "AsType", "CustomKernel"};

// Sequence-mixing operations cannot have a downstream row slice pushed across
// them because each output row depends on other sequence positions.
bool is_stateless_row_wise_op(const std::string& op_name) {
  if (STATELESS_ROW_WISE_OPS.contains(op_name)) {
    return true;
  }
  return op_name.rfind("Compiled", 0) == 0;
}

struct RowSliceReduction {
  int row_axis = -1;
  int producer_rows = 0;
  int kept_rows = 0;
};

// Matches a Slice that narrows the sequence/row axis (penultimate dimension for
// rank >= 2, e.g. [B, T, D] -> [B, 1, D] or [T, D] -> [1, D]) while leaving all
// other dimensions unchanged.
bool detect_row_slice_reduction(const std::vector<int>& producer_shape,
                                const std::vector<int>& slice_shape,
                                RowSliceReduction& reduction) {
  if (producer_shape.size() < 2 || producer_shape.size() != slice_shape.size()) {
    return false;
  }
  const std::size_t row_axis = producer_shape.size() - 2;
  if (producer_shape[row_axis] <= 1 || slice_shape[row_axis] <= 0 ||
      slice_shape[row_axis] >= producer_shape[row_axis]) {
    return false;
  }
  for (std::size_t axis_index = 0; axis_index < producer_shape.size(); ++axis_index) {
    if (axis_index != row_axis && producer_shape[axis_index] != slice_shape[axis_index]) {
      return false;
    }
  }
  reduction.row_axis = static_cast<int>(row_axis);
  reduction.producer_rows = producer_shape[row_axis];
  reduction.kept_rows = slice_shape[row_axis];
  return true;
}

bool has_matching_row_count(const GraphNode& graph_node, int row_axis, int expected_rows) {
  return row_axis >= 0 &&
         static_cast<std::size_t>(row_axis) < graph_node.shape_dimensions.size() &&
         graph_node.shape_dimensions[static_cast<std::size_t>(row_axis)] == expected_rows;
}

// Walks upstream from the slice's producer through single-consumer stateless
// row-wise ops that all operate on the full unsliced row count.
std::vector<int> collect_pushable_chain(const PlanAdvisorContext& advisor_context,
                                        int start_producer_position,
                                        int row_axis,
                                        int producer_rows) {
  std::vector<int> chain_positions;
  int current_position = start_producer_position;
  std::set<int> visited_positions;
  while (current_position >= 0 &&
         static_cast<std::size_t>(current_position) < advisor_context.gpu_timeline.nodes.size() &&
         visited_positions.insert(current_position).second) {
    const GraphNode* current_node = advisor_context.gpu_timeline.nodes[current_position].node;
    if (current_node == nullptr || !is_stateless_row_wise_op(current_node->op_name) ||
        !has_matching_row_count(*current_node, row_axis, producer_rows)) {
      break;
    }
    // Only safe to prune rows when no other branch reads the unsliced tensor.
    if (advisor_context.node_position_to_consumers[current_position].size() != 1) {
      break;
    }
    chain_positions.push_back(current_position);
    const std::vector<int>& inputs =
        advisor_context.gpu_timeline.nodes[current_position].input_positions;
    int next_matching_producer = -1;
    for (const int input_position : inputs) {
      if (input_position >= 0 &&
          static_cast<std::size_t>(input_position) < advisor_context.gpu_timeline.nodes.size()) {
        const GraphNode* input_node = advisor_context.gpu_timeline.nodes[input_position].node;
        if (input_node != nullptr && has_matching_row_count(*input_node, row_axis, producer_rows)) {
          next_matching_producer = input_position;
          break;
        }
      }
    }
    current_position = next_matching_producer;
  }
  std::reverse(chain_positions.begin(), chain_positions.end());
  return chain_positions;
}

std::string format_discard_percent(double discarded_fraction) {
  char formatted_discard_percent[24];
  std::snprintf(formatted_discard_percent, sizeof(formatted_discard_percent), "%.1f%%",
                discarded_fraction * 100.0);
  return formatted_discard_percent;
}

struct ChainTotals {
  double cost_microseconds = 0.0;
  std::uint64_t output_bytes = 0;
};

ChainTotals summarize_pushable_chain(const PlanAdvisorContext& advisor_context,
                                     const std::vector<int>& chain_positions) {
  ChainTotals totals;
  for (const int node_position : chain_positions) {
    totals.cost_microseconds += advisor_context.node_position_to_cost_microseconds[node_position];
    const GraphNode* graph_node = advisor_context.gpu_timeline.nodes[node_position].node;
    if (graph_node != nullptr) {
      totals.output_bytes += static_cast<std::uint64_t>(graph_node->output_bytes);
    }
  }
  return totals;
}

AdvisorFinding build_pushdown_finding(const PlanAdvisorContext& advisor_context,
                                      int slice_position,
                                      const std::vector<int>& chain_positions,
                                      const RowSliceReduction& reduction) {
  const ChainTotals chain_totals = summarize_pushable_chain(advisor_context, chain_positions);
  const double discarded_fraction =
      static_cast<double>(reduction.producer_rows - reduction.kept_rows) /
      static_cast<double>(reduction.producer_rows);
  const double saved_microseconds = chain_totals.cost_microseconds * discarded_fraction;
  const std::uint64_t saved_bytes =
      static_cast<std::uint64_t>(static_cast<double>(chain_totals.output_bytes) * discarded_fraction);

  const GraphNode* first_op = advisor_context.gpu_timeline.nodes[chain_positions.front()].node;
  const GraphNode* slice_node = advisor_context.gpu_timeline.nodes[slice_position].node;
  const std::string discard_percent = format_discard_percent(discarded_fraction);

  AdvisorFinding finding;
  finding.rule_id = "projection_pushdown";
  finding.category = "dead_work";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds, saved_bytes);
  finding.title = "Slice discards " + discard_percent + " of rows after " +
                  std::to_string(chain_positions.size()) +
                  (chain_positions.size() == 1 ? " row-wise op" : " row-wise ops");
  finding.summary = "Node " + slice_node->label + " (Slice) reduces axis " +
                    std::to_string(reduction.row_axis) + " from " +
                    std::to_string(reduction.producer_rows) + " to " +
                    std::to_string(reduction.kept_rows) + " rows after " +
                    std::to_string(chain_positions.size()) +
                    " single-consumer row-wise operation(s) starting at " + first_op->label +
                    " (" + first_op->op_name + "), wasting ~" +
                    format_microseconds(saved_microseconds) + " and " +
                    format_bytes(static_cast<std::size_t>(saved_bytes)) + " of intermediate output.";
  finding.recommendation = "Push the row Slice before " + first_op->label + " (" +
                           first_op->op_name + ") so downstream normalization and projection "
                           "kernels execute only on the " +
                           std::to_string(reduction.kept_rows) + " kept row(s).";
  finding.node_positions = chain_positions;
  finding.node_positions.push_back(slice_position);
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = saved_bytes;
  finding.evidence = {
      {"chain_length", std::to_string(chain_positions.size())},
      {"discarded_fraction", discard_percent},
      {"kept_rows", std::to_string(reduction.kept_rows)},
      {"producer_rows", std::to_string(reduction.producer_rows)},
      {"row_axis", std::to_string(reduction.row_axis)},
      {"slice_node", slice_node->label},
  };
  return finding;
}

} // namespace

void evaluate_projection_pushdown_rule(const PlanAdvisorContext& advisor_context,
                                       std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const NodeTimeline& slice_timeline = timeline_nodes[node_position];
    if (slice_timeline.node == nullptr || slice_timeline.node->op_name != "Slice" ||
        slice_timeline.input_positions.empty()) {
      continue;
    }
    const int producer_position = slice_timeline.input_positions.front();
    if (producer_position < 0 ||
        static_cast<std::size_t>(producer_position) >= timeline_nodes.size() ||
        timeline_nodes[producer_position].node == nullptr) {
      continue;
    }
    RowSliceReduction reduction;
    if (!detect_row_slice_reduction(timeline_nodes[producer_position].node->shape_dimensions,
                                    slice_timeline.node->shape_dimensions, reduction)) {
      continue;
    }
    const std::vector<int> chain_positions = collect_pushable_chain(
        advisor_context, producer_position, reduction.row_axis, reduction.producer_rows);
    if (chain_positions.empty()) {
      continue;
    }
    findings.push_back(
        build_pushdown_finding(advisor_context, node_position, chain_positions, reduction));
  }
}

} // namespace mlx_perf
