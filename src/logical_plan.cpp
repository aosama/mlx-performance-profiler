#include "logical_plan.h"

#include "text_format.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_perf {
namespace {

constexpr std::size_t MIN_SERIAL_SLICE_UPDATE_CHAIN = 4;

bool is_slice_update_op_name(const std::string& op_name) {
  return op_name.rfind("SliceUpdate", 0) == 0;
}

bool is_projection_op(const std::string& op_name) {
  return op_name == "Matmul" || op_name == "MatMul" || op_name == "QuantizedMatmul" ||
         op_name == "GatherQMM" || op_name == "GatherMM" || op_name == "AddMM" ||
         op_name == "SegmentedMM";
}

bool is_attention_op(const std::string& op_name) {
  return op_name == "ScaledDotProductAttention" || op_name == "FastScaledDotProductAttention";
}

bool is_filter_op(const std::string& op_name) {
  return op_name == "Slice" || op_name == "Take" || op_name == "TakeAlongAxis" ||
         op_name == "Gather" || op_name == "DynamicSlice";
}

bool is_reduction_op(const std::string& op_name) {
  return op_name == "ArgMax" || op_name == "ArgMin" || op_name == "TopK" ||
         op_name == "ArgPartition" || op_name == "ArgSort" || op_name == "Sort" ||
         op_name == "Softmax" || op_name == "Reduce" || op_name == "Sum" ||
         op_name == "Mean" || op_name == "Max" || op_name == "Min" ||
         op_name == "LogSumExp";
}

bool is_view_op(const std::string& op_name) {
  return op_name == "Reshape" || op_name == "Transpose" || op_name == "Broadcast" ||
         op_name == "ExpandDims" || op_name == "Squeeze" || op_name == "Split" ||
         op_name == "StopGradient" || op_name == "Copy" || op_name == "Contiguous" ||
         op_name == "Flatten" || op_name == "Unflatten";
}

bool is_row_map_op(const std::string& op_name) {
  if (op_name.rfind("Compiled", 0) == 0) {
    return true;
  }
  return op_name == "RMSNorm" || op_name == "LayerNorm" || op_name == "RoPE" ||
         op_name == "SiLU" || op_name == "GELU" || op_name == "ReLU" ||
         op_name == "Add" || op_name == "Subtract" || op_name == "Multiply" ||
         op_name == "Divide" || op_name == "Exp" || op_name == "Sigmoid" ||
         op_name == "Tanh" || op_name == "AsType" || op_name == "Negative" ||
         op_name == "Sqrt" || op_name == "Rsqrt" || op_name == "Square";
}

// Infers the leading row/sequence count for a tensor shape without model-specific
// hardcoding: 2D [T, D] -> T, 3D [B, T, D] -> B*T, 4D [B, H, T, Dh] -> B*T.
std::int64_t infer_row_count(const GraphNode& graph_node) {
  const auto& dimensions = graph_node.shape_dimensions;
  if (dimensions.size() == 2) {
    return static_cast<std::int64_t>(dimensions[0]);
  }
  if (dimensions.size() == 3) {
    return static_cast<std::int64_t>(dimensions[0]) * static_cast<std::int64_t>(dimensions[1]);
  }
  if (dimensions.size() == 4) {
    return static_cast<std::int64_t>(dimensions[0]) * static_cast<std::int64_t>(dimensions[2]);
  }
  return -1;
}

WorkloadPhase classify_workload_phase(const GpuTimeline& gpu_timeline,
                                      std::int64_t& max_observed_rows) {
  bool saw_single_row = false;
  bool saw_multi_row = false;
  bool saw_structured_compute = false;
  max_observed_rows = -1;

  for (const NodeTimeline& node_timeline : gpu_timeline.nodes) {
    if (node_timeline.node == nullptr) {
      continue;
    }
    const GraphNode& graph_node = *node_timeline.node;
    const bool is_llm_indicator = is_projection_op(graph_node.op_name) ||
                                  is_attention_op(graph_node.op_name) ||
                                  graph_node.op_name == "RMSNorm" ||
                                  graph_node.op_name == "LayerNorm" ||
                                  graph_node.op_name == "RoPE";
    if (!is_llm_indicator) {
      continue;
    }
    saw_structured_compute = true;
    const std::int64_t row_count = infer_row_count(graph_node);
    if (row_count <= 0) {
      continue;
    }
    max_observed_rows = std::max(max_observed_rows, row_count);
    if (row_count == 1) {
      saw_single_row = true;
    } else {
      saw_multi_row = true;
    }
  }
  if (!saw_structured_compute || (!saw_single_row && !saw_multi_row)) {
    return WorkloadPhase::generic;
  }
  if (saw_single_row && saw_multi_row) {
    return WorkloadPhase::mixed;
  }
  return saw_multi_row ? WorkloadPhase::batch_prefill : WorkloadPhase::single_row_decode;
}

std::string build_workload_summary(WorkloadPhase workload_phase, std::int64_t max_observed_rows) {
  switch (workload_phase) {
    case WorkloadPhase::batch_prefill:
      return "Batch ETL query over a " + std::to_string(max_observed_rows) +
             "-row activation table (prefill-like)";
    case WorkloadPhase::single_row_decode:
      return "Single-row OLTP point lookup appending to state (decode-like, T=1)";
    case WorkloadPhase::mixed:
      return "Mixed batch and single-row workload (rows up to " +
             std::to_string(max_observed_rows) + ")";
    case WorkloadPhase::generic:
      break;
  }
  return "Generic MLX execution graph";
}

std::string lowercase_ascii(const std::string& raw_text) {
  std::string lowered = raw_text;
  for (char& letter : lowered) {
    letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
  }
  return lowered;
}

std::string readable_node_op_name(const GraphNode& graph_node) {
  if (graph_node.op_name == "CustomKernel" && !graph_node.kernel_name.empty()) {
    return normalize_custom_kernel_name(graph_node.kernel_name);
  }
  return graph_node.op_name;
}

bool contains_any(const std::string& haystack, std::initializer_list<const char*> needles) {
  for (const char* needle : needles) {
    if (haystack.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

// Summarizes backing MLX primitives as "3x QuantizedMatmul" or "RMSNorm -> SiLU -> Multiply".
std::string summarize_primitives(const GpuTimeline& gpu_timeline,
                                 const std::vector<int>& node_positions) {
  if (node_positions.empty()) {
    return "";
  }
  std::vector<std::string> op_names;
  op_names.reserve(node_positions.size());
  for (const int position : node_positions) {
    if (position >= 0 && static_cast<std::size_t>(position) < gpu_timeline.nodes.size() &&
        gpu_timeline.nodes[position].node != nullptr) {
      op_names.push_back(readable_node_op_name(*gpu_timeline.nodes[position].node));
    }
  }
  if (op_names.empty()) {
    return "";
  }
  const bool all_identical = std::all_of(
      op_names.begin(), op_names.end(),
      [&](const std::string& candidate_name) { return candidate_name == op_names.front(); });
  if (all_identical) {
    return op_names.size() == 1
               ? op_names.front()
               : std::to_string(op_names.size()) + "x " + op_names.front();
  }
  constexpr std::size_t MAX_SHOWN_OPS = 4;
  std::ostringstream summary;
  const std::size_t shown_count = std::min(op_names.size(), MAX_SHOWN_OPS);
  for (std::size_t op_index = 0; op_index < shown_count; ++op_index) {
    if (op_index > 0) {
      summary << " -> ";
    }
    summary << op_names[op_index];
  }
  if (op_names.size() > MAX_SHOWN_OPS) {
    summary << " -> ... (+" << (op_names.size() - MAX_SHOWN_OPS) << ")";
  }
  return summary.str();
}

std::int64_t infer_rows_in(const GpuTimeline& gpu_timeline,
                           const std::vector<int>& node_positions) {
  if (node_positions.empty()) {
    return -1;
  }
  const std::set<int> member_positions(node_positions.begin(), node_positions.end());
  for (const int position : node_positions) {
    if (position < 0 || static_cast<std::size_t>(position) >= gpu_timeline.nodes.size()) {
      continue;
    }
    for (const int input_position : gpu_timeline.nodes[position].input_positions) {
      if (member_positions.count(input_position) > 0) {
        continue;
      }
      if (input_position >= 0 &&
          static_cast<std::size_t>(input_position) < gpu_timeline.nodes.size() &&
          gpu_timeline.nodes[input_position].node != nullptr) {
        const std::int64_t producer_rows =
            infer_row_count(*gpu_timeline.nodes[input_position].node);
        if (producer_rows > 0) {
          return producer_rows;
        }
      }
    }
  }
  const int first_position = node_positions.front();
  if (first_position >= 0 &&
      static_cast<std::size_t>(first_position) < gpu_timeline.nodes.size() &&
      gpu_timeline.nodes[first_position].node != nullptr) {
    return infer_row_count(*gpu_timeline.nodes[first_position].node);
  }
  return -1;
}

std::int64_t infer_rows_out(const GpuTimeline& gpu_timeline,
                            const std::vector<int>& node_positions,
                            LogicalOperatorKind operator_kind,
                            std::int64_t rows_in) {
  if (node_positions.empty()) {
    return -1;
  }
  const int last_position = node_positions.back();
  if (last_position >= 0 &&
      static_cast<std::size_t>(last_position) < gpu_timeline.nodes.size() &&
      gpu_timeline.nodes[last_position].node != nullptr) {
    const GraphNode& last_node = *gpu_timeline.nodes[last_position].node;
    // Head-layout reshapes/transposes ([B, T, H, Dh] <-> [B, H, T, Dh]) keep
    // sequence row count unchanged; preserve `rows_in` when either middle axis
    // matches it so EXPLAIN never reports head count as row cardinality.
    if (operator_kind == LogicalOperatorKind::view && rows_in > 0 &&
        last_node.shape_dimensions.size() == 4) {
      const std::int64_t batch_dim = static_cast<std::int64_t>(last_node.shape_dimensions[0]);
      const std::int64_t axis1_rows = batch_dim * static_cast<std::int64_t>(last_node.shape_dimensions[1]);
      const std::int64_t axis2_rows = batch_dim * static_cast<std::int64_t>(last_node.shape_dimensions[2]);
      if (axis1_rows == rows_in || axis2_rows == rows_in) {
        return rows_in;
      }
    }
    return infer_row_count(last_node);
  }
  return -1;
}

// Sums cost and bytes moved over the physical nodes backing one logical node.
void accumulate_logical_metrics(const PlanAdvisorContext& advisor_context,
                                LogicalPlanNode& logical_node) {
  double total_microseconds = 0.0;
  std::uint64_t total_bytes = 0;
  for (const int position : logical_node.node_positions) {
    if (position < 0 ||
        static_cast<std::size_t>(position) >= advisor_context.gpu_timeline.nodes.size()) {
      continue;
    }
    if (static_cast<std::size_t>(position) <
        advisor_context.node_position_to_cost_microseconds.size()) {
      total_microseconds += advisor_context.node_position_to_cost_microseconds[position];
    }
    const GraphNode* graph_node = advisor_context.gpu_timeline.nodes[position].node;
    if (graph_node != nullptr) {
      const bool donated_in_place =
          graph_node->work.is_slice_update &&
          graph_node->work.donation_status == BufferDonationStatus::donated_in_place &&
          graph_node->work.bytes_written > 0;
      total_bytes += donated_in_place
          ? graph_node->work.bytes_written
          : static_cast<std::uint64_t>(graph_node->output_bytes);
    }
  }
  logical_node.gpu_time_microseconds = total_microseconds;
  logical_node.bytes_moved = total_bytes;
}

LogicalOperatorKind classify_custom_kernel(const std::string& kernel_name,
                                           WorkloadPhase workload_phase) {
  const std::string lowered = lowercase_ascii(normalize_custom_kernel_name(kernel_name));
  if (contains_any(lowered, {"sdpa", "attention"})) {
    return LogicalOperatorKind::sequence_window_join;
  }
  if (contains_any(lowered, {"matmul", "qmm", "gemm", "gemv", "gate_up", "down_combine", "proj"})) {
    return workload_phase == WorkloadPhase::generic ? LogicalOperatorKind::cross_axis_join
                                                    : LogicalOperatorKind::parallel_projection_scan;
  }
  if (contains_any(lowered, {"topk", "argmax", "argmin", "softmax", "reduce"})) {
    return LogicalOperatorKind::streaming_reduction;
  }
  if (contains_any(lowered, {"norm", "rope", "silu", "swiglu", "hadamard", "prework",
                             "mix", "gated_delta"})) {
    return LogicalOperatorKind::row_map;
  }
  return LogicalOperatorKind::cross_axis_join;
}

LogicalOperatorKind classify_single_operator(const GraphNode& graph_node,
                                             WorkloadPhase workload_phase) {
  const std::string& op_name = graph_node.op_name;
  if (op_name == "CustomKernel" && !graph_node.kernel_name.empty()) {
    return classify_custom_kernel(graph_node.kernel_name, workload_phase);
  }
  if (is_attention_op(op_name)) {
    return LogicalOperatorKind::sequence_window_join;
  }
  if (is_projection_op(op_name)) {
    return workload_phase == WorkloadPhase::generic ? LogicalOperatorKind::cross_axis_join
                                                    : LogicalOperatorKind::parallel_projection_scan;
  }
  if (is_filter_op(op_name)) {
    return LogicalOperatorKind::row_filter;
  }
  if (is_reduction_op(op_name)) {
    return LogicalOperatorKind::streaming_reduction;
  }
  if (is_view_op(op_name)) {
    return LogicalOperatorKind::view;
  }
  if (is_row_map_op(op_name)) {
    return LogicalOperatorKind::row_map;
  }
  return LogicalOperatorKind::cross_axis_join;
}

std::string format_row_filter_description(std::int64_t rows_in, std::int64_t rows_out) {
  if (rows_in > 0 && rows_out > 0 && rows_out < rows_in) {
    const double discarded_pct =
        100.0 * static_cast<double>(rows_in - rows_out) / static_cast<double>(rows_in);
    char note_text[96];
    std::snprintf(note_text, sizeof(note_text),
                  "Row selection / LIMIT filter (%.1f%% rows discarded)", discarded_pct);
    return note_text;
  }
  return "Row selection / slice filter";
}

void populate_relational_descriptions(LogicalPlanNode& logical_node,
                                      const std::string& custom_kernel_base_name) {
  const std::size_t op_count = logical_node.node_positions.size();
  switch (logical_node.kind) {
    case LogicalOperatorKind::parallel_projection_scan:
      logical_node.relational_label = op_count > 1 ? "RepeatedScan" : "ProjectionScan";
      logical_node.relational_description =
          op_count > 1
              ? "Repeated scan of the same activation table across " + std::to_string(op_count) +
                    " sibling projections"
              : "Linear projection scan over activation rows";
      break;
    case LogicalOperatorKind::sequence_window_join:
      logical_node.relational_label = "CausalWindowJoin";
      logical_node.relational_description =
          "Sequence window self-join OVER (ORDER BY token_pos)";
      break;
    case LogicalOperatorKind::row_filter:
      logical_node.relational_label = "RowFilter";
      logical_node.relational_description =
          format_row_filter_description(logical_node.rows_in, logical_node.rows_out);
      break;
    case LogicalOperatorKind::streaming_reduction:
      logical_node.relational_label = "StreamingReduction";
      logical_node.relational_description = "GROUP BY / ORDER BY LIMIT aggregation";
      break;
    case LogicalOperatorKind::row_map:
      logical_node.relational_label = "RowMap";
      logical_node.relational_description =
          op_count > 1 ? "Row-wise SELECT / MAP pipeline (" + std::to_string(op_count) + " ops)"
                       : "Row-wise SELECT / MAP transform";
      break;
    case LogicalOperatorKind::view:
      logical_node.relational_label = "View";
      logical_node.relational_description =
          op_count > 1 ? "Zero-copy layout / metadata view (" + std::to_string(op_count) + " ops)"
                       : "Zero-copy layout / metadata view";
      break;
    case LogicalOperatorKind::cross_axis_join:
      logical_node.relational_label = "CrossAxisJoin";
      logical_node.relational_description = "Cross-axis tensor join";
      break;
  }
  if (!custom_kernel_base_name.empty()) {
    logical_node.relational_label += "(" + custom_kernel_base_name + ")";
    logical_node.relational_description += " — " + custom_kernel_base_name;
  }
}

// Groups sibling projections that share a common producer node into one
// RepeatedScan, returning all unclaimed positions belonging to the group.
std::vector<int> collect_sibling_projection_group(const PlanAdvisorContext& advisor_context,
                                                  int start_position,
                                                  const std::vector<bool>& is_claimed) {
  const GpuTimeline& gpu_timeline = advisor_context.gpu_timeline;
  const NodeTimeline& start_timeline = gpu_timeline.nodes[start_position];
  if (start_timeline.input_positions.empty()) {
    return {start_position};
  }
  const int shared_producer = start_timeline.input_positions.front();
  if (shared_producer < 0 ||
      static_cast<std::size_t>(shared_producer) >=
          advisor_context.node_position_to_consumers.size()) {
    return {start_position};
  }
  std::vector<int> siblings;
  for (const int consumer_position : advisor_context.node_position_to_consumers[shared_producer]) {
    if (consumer_position < 0 ||
        static_cast<std::size_t>(consumer_position) >= gpu_timeline.nodes.size() ||
        is_claimed[consumer_position] || gpu_timeline.nodes[consumer_position].node == nullptr) {
      continue;
    }
    if (is_projection_op(gpu_timeline.nodes[consumer_position].node->op_name)) {
      siblings.push_back(consumer_position);
    }
  }
  if (siblings.size() < 2) {
    return {start_position};
  }
  std::sort(siblings.begin(), siblings.end());
  return siblings;
}

// Collapses consecutive linear row-wise operations (RMSNorm, RoPE, SiLU, Add,
// Multiply, Compiled*) with matching row count into one RowMap pipeline.
std::vector<int> collect_row_map_pipeline(const PlanAdvisorContext& advisor_context,
                                          int start_position,
                                          const std::vector<bool>& is_claimed) {
  const GpuTimeline& gpu_timeline = advisor_context.gpu_timeline;
  const std::int64_t anchor_rows = infer_row_count(*gpu_timeline.nodes[start_position].node);
  std::vector<int> pipeline{start_position};
  int current_position = start_position;
  while (static_cast<std::size_t>(current_position) <
         advisor_context.node_position_to_consumers.size()) {
    const auto& consumers = advisor_context.node_position_to_consumers[current_position];
    if (consumers.size() != 1) {
      break;
    }
    const int next_position = consumers.front();
    if (next_position <= current_position ||
        static_cast<std::size_t>(next_position) >= gpu_timeline.nodes.size() ||
        is_claimed[next_position] || gpu_timeline.nodes[next_position].node == nullptr) {
      break;
    }
    const GraphNode& next_node = *gpu_timeline.nodes[next_position].node;
    if (!is_row_map_op(next_node.op_name)) {
      break;
    }
    const std::int64_t next_rows = infer_row_count(next_node);
    if (anchor_rows > 0 && next_rows > 0 && next_rows != anchor_rows) {
      break;
    }
    pipeline.push_back(next_position);
    current_position = next_position;
  }
  return pipeline;
}

// Collapses consecutive linear view ops (Reshape -> Transpose -> Reshape) into
// one View logical operator so metadata-only layout chains don't clutter EXPLAIN.
std::vector<int> collect_view_pipeline(const PlanAdvisorContext& advisor_context,
                                       int start_position,
                                       const std::vector<bool>& is_claimed) {
  const GpuTimeline& gpu_timeline = advisor_context.gpu_timeline;
  std::vector<int> pipeline{start_position};
  int current_position = start_position;
  while (static_cast<std::size_t>(current_position) <
         advisor_context.node_position_to_consumers.size()) {
    const auto& consumers = advisor_context.node_position_to_consumers[current_position];
    if (consumers.size() != 1) {
      break;
    }
    const int next_position = consumers.front();
    if (next_position <= current_position ||
        static_cast<std::size_t>(next_position) >= gpu_timeline.nodes.size() ||
        is_claimed[next_position] || gpu_timeline.nodes[next_position].node == nullptr) {
      break;
    }
    if (!is_view_op(gpu_timeline.nodes[next_position].node->op_name)) {
      break;
    }
    pipeline.push_back(next_position);
    current_position = next_position;
  }
  return pipeline;
}

struct SerialUpdateChainGroup {
  std::vector<int> member_positions;
  std::size_t slice_update_count = 0;
  std::size_t feeder_slice_count = 0;
};

struct PrecomputedSerialChains {
  std::vector<int> member_to_tail_position;
  std::unordered_map<int, SerialUpdateChainGroup> tail_to_group;
};

int find_upstream_chain_slice_update(const PlanAdvisorContext& advisor_context, int consumer_pos) {
  const auto& nodes = advisor_context.gpu_timeline.nodes;
  const GraphNode* consumer = nodes[consumer_pos].node;
  if (consumer == nullptr || !is_slice_update_op_name(consumer->op_name)) {
    return -1;
  }
  int matched = -1;
  for (const int input_pos : nodes[consumer_pos].input_positions) {
    if (input_pos < 0 || static_cast<std::size_t>(input_pos) >= nodes.size()) {
      continue;
    }
    const GraphNode* producer = nodes[input_pos].node;
    if (producer == nullptr || producer->op_name != consumer->op_name ||
        producer->output_bytes != consumer->output_bytes ||
        advisor_context.node_position_to_consumers[input_pos].size() != 1) {
      continue;
    }
    if (consumer->primary_input_array_id != 0 && producer->array_id != 0 &&
        consumer->primary_input_array_id != producer->array_id) {
      continue;
    }
    if (matched != -1) {
      return -1;
    }
    matched = input_pos;
  }
  return matched;
}

// Pre-identifies k >= 4 linear SliceUpdate chains (and dedicated single-consumer
// feeder Slice nodes), anchoring emission at the chain's tail position so every
// external producer keeps a smaller logical_id than the folded chain (#127).
PrecomputedSerialChains find_serial_slice_update_chains(
    const PlanAdvisorContext& advisor_context) {
  const auto& nodes = advisor_context.gpu_timeline.nodes;
  PrecomputedSerialChains serial_chains;
  serial_chains.member_to_tail_position.assign(nodes.size(), -1);
  for (int pos = 0; pos < static_cast<int>(nodes.size()); ++pos) {
    if (nodes[pos].node == nullptr || !is_slice_update_op_name(nodes[pos].node->op_name) ||
        find_upstream_chain_slice_update(advisor_context, pos) != -1) {
      continue;
    }
    std::vector<int> updates{pos};
    int cur = pos;
    while (advisor_context.node_position_to_consumers[cur].size() == 1) {
      const int next = advisor_context.node_position_to_consumers[cur].front();
      if (find_upstream_chain_slice_update(advisor_context, next) != cur) {
        break;
      }
      updates.push_back(next);
      cur = next;
    }
    if (updates.size() < MIN_SERIAL_SLICE_UPDATE_CHAIN) {
      continue;
    }
    SerialUpdateChainGroup group;
    group.slice_update_count = updates.size();
    for (std::size_t idx = 0; idx < updates.size(); ++idx) {
      const int update_pos = updates[idx];
      const int prev_pos = idx > 0 ? updates[idx - 1] : -1;
      for (const int input_pos : nodes[update_pos].input_positions) {
        if (input_pos != prev_pos && input_pos >= 0 &&
            static_cast<std::size_t>(input_pos) < nodes.size() &&
            nodes[input_pos].node != nullptr && nodes[input_pos].node->op_name == "Slice" &&
            advisor_context.node_position_to_consumers[input_pos].size() == 1 &&
            serial_chains.member_to_tail_position[input_pos] == -1) {
          group.member_positions.push_back(input_pos);
          ++group.feeder_slice_count;
        }
      }
      group.member_positions.push_back(update_pos);
    }
    std::sort(group.member_positions.begin(), group.member_positions.end());
    const int tail_pos = updates.back();
    for (const int member : group.member_positions) {
      serial_chains.member_to_tail_position[member] = tail_pos;
    }
    serial_chains.tail_to_group.emplace(tail_pos, std::move(group));
  }
  return serial_chains;
}

// Connects each logical node to its primary downstream consumer logical node
// and assigns tree depths from the roots (top-down EXPLAIN ANALYZE style).
void assign_parent_and_depths(const PlanAdvisorContext& advisor_context,
                              const std::vector<int>& physical_to_logical,
                              std::vector<LogicalPlanNode>& logical_nodes) {
  for (LogicalPlanNode& logical_node : logical_nodes) {
    int downstream_logical_id = -1;
    for (const int position : logical_node.node_positions) {
      if (position < 0 ||
          static_cast<std::size_t>(position) >= advisor_context.node_position_to_consumers.size()) {
        continue;
      }
      for (const int consumer_position : advisor_context.node_position_to_consumers[position]) {
        if (consumer_position >= 0 &&
            static_cast<std::size_t>(consumer_position) < physical_to_logical.size()) {
          const int candidate_logical_id = physical_to_logical[consumer_position];
          if (candidate_logical_id > logical_node.logical_id) {
            downstream_logical_id = candidate_logical_id;
          }
        }
      }
    }
    logical_node.parent_logical_id = downstream_logical_id;
  }

  for (int logical_index = static_cast<int>(logical_nodes.size()) - 1; logical_index >= 0;
       --logical_index) {
    const int parent_id = logical_nodes[logical_index].parent_logical_id;
    if (parent_id >= 0 && static_cast<std::size_t>(parent_id) < logical_nodes.size()) {
      logical_nodes[logical_index].depth = std::min(logical_nodes[parent_id].depth + 1, 16);
    } else {
      logical_nodes[logical_index].depth = 0;
    }
  }
}

void attach_advisor_annotations(const std::vector<int>& physical_to_logical,
                                const std::vector<AdvisorFinding>& advisor_findings,
                                std::vector<LogicalPlanNode>& logical_nodes) {
  for (const AdvisorFinding& finding : advisor_findings) {
    std::set<int> touched_logical_ids;
    for (const int position : finding.node_positions) {
      if (position >= 0 && static_cast<std::size_t>(position) < physical_to_logical.size()) {
        const int logical_id = physical_to_logical[position];
        if (logical_id >= 0) {
          touched_logical_ids.insert(logical_id);
        }
      }
    }
    for (const int logical_id : touched_logical_ids) {
      auto& annotations = logical_nodes[logical_id].advisor_annotations;
      const bool already_attached = std::any_of(
          annotations.begin(), annotations.end(), [&](const LogicalPlanAnnotation& existing) {
            return existing.rule_id == finding.rule_id && existing.title == finding.title;
          });
      if (!already_attached) {
        annotations.push_back({finding.rule_id, finding.severity, finding.title});
      }
    }
  }
}

} // namespace

std::string_view workload_phase_name(WorkloadPhase workload_phase) {
  switch (workload_phase) {
    case WorkloadPhase::batch_prefill: return "batch_prefill";
    case WorkloadPhase::single_row_decode: return "single_row_decode";
    case WorkloadPhase::mixed: return "mixed";
    case WorkloadPhase::generic: break;
  }
  return "generic";
}

std::string_view logical_operator_kind_name(LogicalOperatorKind operator_kind) {
  switch (operator_kind) {
    case LogicalOperatorKind::row_map: return "row_map";
    case LogicalOperatorKind::parallel_projection_scan: return "parallel_projection_scan";
    case LogicalOperatorKind::sequence_window_join: return "sequence_window_join";
    case LogicalOperatorKind::row_filter: return "row_filter";
    case LogicalOperatorKind::streaming_reduction: return "streaming_reduction";
    case LogicalOperatorKind::cross_axis_join: return "cross_axis_join";
    case LogicalOperatorKind::view: break;
  }
  return "view";
}

LogicalPlan lift_logical_plan(const PlanAdvisorContext& advisor_context,
                              const std::vector<AdvisorFinding>& advisor_findings) {
  LogicalPlan plan;
  const GpuTimeline& gpu_timeline = advisor_context.gpu_timeline;
  plan.physical_node_count = gpu_timeline.nodes.size();
  std::int64_t max_observed_rows = -1;
  plan.workload_phase = classify_workload_phase(gpu_timeline, max_observed_rows);
  plan.workload_summary = build_workload_summary(plan.workload_phase, max_observed_rows);

  const PrecomputedSerialChains serial_chains =
      find_serial_slice_update_chains(advisor_context);
  std::vector<bool> is_claimed(gpu_timeline.nodes.size(), false);
  std::vector<int> physical_to_logical(gpu_timeline.nodes.size(), -1);

  for (std::size_t position = 0; position < gpu_timeline.nodes.size(); ++position) {
    if (is_claimed[position] || gpu_timeline.nodes[position].node == nullptr) {
      continue;
    }
    const int chain_tail = serial_chains.member_to_tail_position[position];
    if (chain_tail >= 0 && chain_tail != static_cast<int>(position)) {
      continue;
    }
    if (chain_tail == static_cast<int>(position)) {
      const SerialUpdateChainGroup& chain_group = serial_chains.tail_to_group.at(chain_tail);
      LogicalPlanNode chain_node;
      chain_node.logical_id = static_cast<int>(plan.nodes.size());
      chain_node.kind = LogicalOperatorKind::row_map;
      chain_node.node_positions = chain_group.member_positions;
      chain_node.relational_label =
          "SerialSliceUpdateChain × " + std::to_string(chain_group.slice_update_count);
      chain_node.relational_description =
          "Unrolled serial slot/row update chain (" +
          std::to_string(chain_group.slice_update_count) + " sequential SliceUpdate ops" +
          (chain_group.feeder_slice_count > 0
               ? " + " + std::to_string(chain_group.feeder_slice_count) + " feeder Slice ops"
               : "") +
          ")";
      chain_node.primitive_summary =
          chain_group.feeder_slice_count > 0
              ? std::to_string(chain_group.feeder_slice_count) + "x Slice + " +
                    std::to_string(chain_group.slice_update_count) + "x SliceUpdate"
              : std::to_string(chain_group.slice_update_count) + "x SliceUpdate";
      chain_node.rows_in = infer_rows_in(gpu_timeline, chain_group.member_positions);
      chain_node.rows_out = infer_rows_out(
          gpu_timeline, chain_group.member_positions, chain_node.kind, chain_node.rows_in);
      accumulate_logical_metrics(advisor_context, chain_node);
      for (const int member_position : chain_group.member_positions) {
        is_claimed[member_position] = true;
        physical_to_logical[member_position] = chain_node.logical_id;
      }
      plan.nodes.push_back(std::move(chain_node));
      continue;
    }
    const GraphNode& start_node = *gpu_timeline.nodes[position].node;
    const std::string& op_name = start_node.op_name;
    LogicalOperatorKind kind = classify_single_operator(start_node, plan.workload_phase);
    std::vector<int> group_positions;
    if (is_projection_op(op_name)) {
      group_positions =
          collect_sibling_projection_group(advisor_context, static_cast<int>(position), is_claimed);
      if (group_positions.size() > 1) {
        kind = LogicalOperatorKind::parallel_projection_scan;
      }
    } else if (kind == LogicalOperatorKind::row_map && op_name != "CustomKernel") {
      group_positions =
          collect_row_map_pipeline(advisor_context, static_cast<int>(position), is_claimed);
    } else if (kind == LogicalOperatorKind::view) {
      group_positions =
          collect_view_pipeline(advisor_context, static_cast<int>(position), is_claimed);
    } else {
      group_positions = {static_cast<int>(position)};
    }

    LogicalPlanNode logical_node;
    logical_node.logical_id = static_cast<int>(plan.nodes.size());
    logical_node.kind = kind;
    logical_node.node_positions = group_positions;
    logical_node.primitive_summary = summarize_primitives(gpu_timeline, group_positions);
    logical_node.rows_in = infer_rows_in(gpu_timeline, group_positions);
    logical_node.rows_out =
        infer_rows_out(gpu_timeline, group_positions, kind, logical_node.rows_in);
    accumulate_logical_metrics(advisor_context, logical_node);
    const std::string custom_base_name =
        (op_name == "CustomKernel" && !start_node.kernel_name.empty())
            ? normalize_custom_kernel_name(start_node.kernel_name)
            : std::string();
    populate_relational_descriptions(logical_node, custom_base_name);

    for (const int member_position : group_positions) {
      is_claimed[member_position] = true;
      physical_to_logical[member_position] = logical_node.logical_id;
    }
    plan.nodes.push_back(std::move(logical_node));
  }

  assign_parent_and_depths(advisor_context, physical_to_logical, plan.nodes);
  attach_advisor_annotations(physical_to_logical, advisor_findings, plan.nodes);
  return plan;
}

std::string format_explain_text(const LogicalPlan& logical_plan, bool use_relational_names) {
  std::ostringstream explain_stream;
  explain_stream << "== Execution Plan (" << workload_phase_name(logical_plan.workload_phase)
                 << ": " << logical_plan.workload_summary << ") ==\n";
  if (logical_plan.nodes.empty()) {
    explain_stream << "(empty plan)\n";
    return explain_stream.str();
  }
  for (int node_index = static_cast<int>(logical_plan.nodes.size()) - 1; node_index >= 0;
       --node_index) {
    const LogicalPlanNode& logical_node = logical_plan.nodes[node_index];
    explain_stream << std::string(static_cast<std::size_t>(logical_node.depth) * 2, ' ');
    if (logical_node.depth > 0) {
      explain_stream << "+- ";
    }
    explain_stream << (use_relational_names ? logical_node.relational_label
                                            : logical_node.primitive_summary);
    if (logical_node.rows_in > 0 && logical_node.rows_out > 0) {
      explain_stream << " [rows " << logical_node.rows_in << "->" << logical_node.rows_out << "]";
    }
    explain_stream << " (gpu=" << format_microseconds(logical_node.gpu_time_microseconds)
                   << ", bytes=" << format_bytes(static_cast<std::size_t>(logical_node.bytes_moved))
                   << ", ops=" << logical_node.node_positions.size() << ")";
    if (!logical_node.advisor_annotations.empty()) {
      explain_stream << "  -- advisor: " << logical_node.advisor_annotations.front().rule_id;
    }
    explain_stream << "\n";
  }
  return explain_stream.str();
}

} // namespace mlx_perf
