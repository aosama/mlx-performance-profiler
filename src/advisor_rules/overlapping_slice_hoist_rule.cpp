#include "advisor_rules/overlapping_slice_hoist_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <string_view>

namespace mlx_perf {
namespace {

constexpr double OVERLAP_BYTES_TO_PARENT_RATIO = 1.25;
constexpr double OVERLAP_BYTES_TO_MAX_SLICE_RATIO = 1.5;

const std::set<std::string_view> HOISTABLE_TRANSFORM_OPS = {
    "AsType", "Transpose", "RMSNorm", "LayerNorm", "RoPE"};

const std::set<std::string_view> VIEW_LINEAGE_OPS = {
    "Slice", "Reshape", "Broadcast", "BroadcastAxes"};

struct SliceLineage {
  bool passed_through_slice = false;
  std::uintptr_t root_array_id = 0;
  std::uint64_t parent_bytes = 0;
  std::uint64_t slice_output_bytes = 0;
};

// Traces backwards from a transform's input through Slice / view ops to its
// immutable root parent tensor (which may be a primitive node or an input leaf).
SliceLineage trace_slice_lineage(const PlanAdvisorContext& advisor_context, int start_position) {
  SliceLineage lineage;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  int current_position = start_position;
  std::set<int> visited_positions;
  while (current_position >= 0 &&
         static_cast<std::size_t>(current_position) < timeline_nodes.size() &&
         visited_positions.insert(current_position).second) {
    const NodeTimeline& current_timeline = timeline_nodes[current_position];
    const GraphNode* current_node = current_timeline.node;
    if (current_node == nullptr) {
      return {};
    }
    if (current_node->op_name == "Slice") {
      lineage.passed_through_slice = true;
      if (lineage.slice_output_bytes == 0) {
        lineage.slice_output_bytes = static_cast<std::uint64_t>(current_node->output_bytes);
      }
      if (current_timeline.input_positions.empty()) {
        lineage.root_array_id = current_node->primary_input_array_id;
        lineage.parent_bytes = static_cast<std::uint64_t>(current_node->primary_input_bytes);
        return lineage;
      }
      current_position = current_timeline.input_positions.front();
      continue;
    }
    if (VIEW_LINEAGE_OPS.contains(current_node->op_name) &&
        !current_timeline.input_positions.empty()) {
      current_position = current_timeline.input_positions.front();
      continue;
    }
    if (lineage.passed_through_slice) {
      lineage.root_array_id = current_node->array_id != 0
          ? current_node->array_id
          : static_cast<std::uintptr_t>(current_position + 1);
      lineage.parent_bytes = static_cast<std::uint64_t>(current_node->output_bytes);
    }
    return lineage;
  }
  return {};
}

struct HoistGroupKey {
  std::uintptr_t root_array_id = 0;
  std::string op_name;
  std::string output_dtype;
  std::size_t output_rank = 0;

  auto operator<=>(const HoistGroupKey&) const = default;
};

struct HoistGroupAccumulator {
  std::vector<int> node_positions;
  std::uint64_t parent_bytes = 0;
  std::uint64_t summed_slice_bytes = 0;
  std::uint64_t max_slice_bytes = 0;
  std::uint64_t summed_traffic_bytes = 0;
  std::uint64_t max_single_traffic_bytes = 0;
  double summed_cost_microseconds = 0.0;
};

std::string format_overlap_ratio(double ratio) {
  char formatted_ratio[24];
  std::snprintf(formatted_ratio, sizeof(formatted_ratio), "%.2fx", ratio);
  return formatted_ratio;
}

AdvisorFinding build_overlapping_slice_finding(const PlanAdvisorContext& advisor_context,
                                               const HoistGroupKey& group_key,
                                               const HoistGroupAccumulator& accumulator) {
  const std::uint64_t reference_span_bytes =
      accumulator.parent_bytes > 0 ? accumulator.parent_bytes : accumulator.max_slice_bytes;
  // Scale single-hoisted traffic by the transform's observed traffic-to-input ratio
  // (e.g. 3x for bf16->fp32 widening, 2x for same-width Transpose).
  const double traffic_per_slice_byte =
      static_cast<double>(accumulator.summed_traffic_bytes) /
      static_cast<double>(accumulator.summed_slice_bytes);
  const std::uint64_t single_hoisted_traffic = std::min(
      accumulator.summed_traffic_bytes,
      static_cast<std::uint64_t>(static_cast<double>(reference_span_bytes) *
                                 traffic_per_slice_byte));
  const std::uint64_t saved_bytes = accumulator.summed_traffic_bytes > single_hoisted_traffic
      ? accumulator.summed_traffic_bytes - single_hoisted_traffic
      : 0;
  const double saved_fraction = static_cast<double>(saved_bytes) /
                                static_cast<double>(accumulator.summed_traffic_bytes);
  const double saved_microseconds = accumulator.summed_cost_microseconds * saved_fraction;
  const double overlap_ratio = static_cast<double>(accumulator.summed_slice_bytes) /
                               static_cast<double>(reference_span_bytes);

  AdvisorFinding finding;
  finding.rule_id = "overlapping_slice_hoist";
  finding.category = "memory_traffic";
  finding.severity = classify_savings_severity(
      saved_microseconds, advisor_context.total_reference_microseconds, saved_bytes);
  finding.title = std::to_string(accumulator.node_positions.size()) + " overlapping-slice " +
                  group_key.op_name + " ops re-process " + format_overlap_ratio(overlap_ratio) +
                  " of one parent tensor";
  finding.summary = std::to_string(accumulator.node_positions.size()) + " " + group_key.op_name +
                    " launches transform overlapping slices of the same parent buffer (" +
                    format_bytes(static_cast<std::size_t>(accumulator.summed_slice_bytes)) +
                    " total sliced vs. " +
                    format_bytes(static_cast<std::size_t>(reference_span_bytes)) +
                    " parent span), wasting ~" + format_microseconds(saved_microseconds) +
                    " and " + format_bytes(static_cast<std::size_t>(saved_bytes)) + ".";
  finding.recommendation = "Hoist " + group_key.op_name +
                           " once above the sub-block loop on the parent tensor and slice the "
                           "transformed output per sub-block instead.";
  finding.node_positions = accumulator.node_positions;
  finding.estimated_savings_microseconds = saved_microseconds;
  finding.estimated_savings_bytes = saved_bytes;
  finding.evidence = {
      {"op_name", group_key.op_name},
      {"output_dtype", group_key.output_dtype},
      {"overlap_ratio", format_overlap_ratio(overlap_ratio)},
      {"repeated_count", std::to_string(accumulator.node_positions.size())},
      {"summed_slice_bytes", std::to_string(accumulator.summed_slice_bytes)},
  };
  return finding;
}

void evaluate_overlapping_slice_groups(const PlanAdvisorContext& advisor_context,
                                       std::vector<AdvisorFinding>& findings) {
  std::map<HoistGroupKey, HoistGroupAccumulator> group_to_accumulator;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;

  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const NodeTimeline& node_timeline = timeline_nodes[node_position];
    const GraphNode* graph_node = node_timeline.node;
    if (graph_node == nullptr || !HOISTABLE_TRANSFORM_OPS.contains(graph_node->op_name) ||
        node_timeline.input_positions.empty()) {
      continue;
    }
    const SliceLineage lineage =
        trace_slice_lineage(advisor_context, node_timeline.input_positions.front());
    if (!lineage.passed_through_slice || lineage.root_array_id == 0 ||
        lineage.slice_output_bytes == 0) {
      continue;
    }
    const HoistGroupKey group_key{lineage.root_array_id, graph_node->op_name,
                                  graph_node->dtype_string, graph_node->shape_dimensions.size()};
    HoistGroupAccumulator& accumulator = group_to_accumulator[group_key];
    accumulator.node_positions.push_back(node_position);
    accumulator.parent_bytes = std::max(accumulator.parent_bytes, lineage.parent_bytes);
    accumulator.summed_slice_bytes += lineage.slice_output_bytes;
    accumulator.max_slice_bytes = std::max(accumulator.max_slice_bytes, lineage.slice_output_bytes);
    const std::uint64_t traffic_bytes =
        graph_node->work.bytes_read + graph_node->work.bytes_written > 0
            ? graph_node->work.bytes_read + graph_node->work.bytes_written
            : 2ULL * static_cast<std::uint64_t>(graph_node->output_bytes);
    accumulator.summed_traffic_bytes += traffic_bytes;
    accumulator.max_single_traffic_bytes =
        std::max(accumulator.max_single_traffic_bytes, traffic_bytes);
    accumulator.summed_cost_microseconds +=
        advisor_context.node_position_to_cost_microseconds[node_position];
  }

  for (const auto& [group_key, accumulator] : group_to_accumulator) {
    if (accumulator.node_positions.size() < 2 || accumulator.summed_traffic_bytes == 0 ||
        accumulator.summed_slice_bytes == 0) {
      continue;
    }
    // Comparing summed slice bytes against parent tensor bytes separates true
    // overlapping prefix/window slices from disjoint non-overlapping shards.
    const bool is_overlapping = accumulator.parent_bytes > 0
        ? static_cast<double>(accumulator.summed_slice_bytes) >
              OVERLAP_BYTES_TO_PARENT_RATIO * static_cast<double>(accumulator.parent_bytes)
        : static_cast<double>(accumulator.summed_slice_bytes) >
              OVERLAP_BYTES_TO_MAX_SLICE_RATIO * static_cast<double>(accumulator.max_slice_bytes);
    if (is_overlapping) {
      findings.push_back(build_overlapping_slice_finding(advisor_context, group_key, accumulator));
    }
  }
}

void evaluate_redundant_cast_chains(const PlanAdvisorContext& advisor_context,
                                    std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int second_position = 0; second_position < static_cast<int>(timeline_nodes.size());
       ++second_position) {
    const NodeTimeline& second_timeline = timeline_nodes[second_position];
    const GraphNode* second_node = second_timeline.node;
    if (second_node == nullptr || second_node->op_name != "AsType" ||
        second_timeline.input_positions.empty()) {
      continue;
    }
    const int first_position = second_timeline.input_positions.front();
    if (first_position < 0 ||
        static_cast<std::size_t>(first_position) >= timeline_nodes.size()) {
      continue;
    }
    const GraphNode* first_node = timeline_nodes[first_position].node;
    if (first_node == nullptr || first_node->op_name != "AsType" ||
        advisor_context.node_position_to_consumers[first_position].size() != 1) {
      continue;
    }
    const double saved_microseconds =
        advisor_context.node_position_to_cost_microseconds[first_position];
    const std::uint64_t saved_bytes =
        first_node->work.bytes_read + first_node->work.bytes_written > 0
            ? first_node->work.bytes_read + first_node->work.bytes_written
            : 2ULL * static_cast<std::uint64_t>(first_node->output_bytes);

    AdvisorFinding finding;
    finding.rule_id = "redundant_cast_chain";
    finding.category = "dead_work";
    finding.severity = classify_savings_severity(
        saved_microseconds, advisor_context.total_reference_microseconds, saved_bytes);
    finding.title = "Back-to-back AsType chain (" + first_node->label + " -> " +
                    second_node->label + " -> " + second_node->dtype_string + ")";
    finding.summary = "Node " + first_node->label + " casts to " + first_node->dtype_string +
                      ", whose sole consumer " + second_node->label + " immediately casts to " +
                      second_node->dtype_string + ", adding an extra pass of " +
                      format_microseconds(saved_microseconds) + " and " +
                      format_bytes(static_cast<std::size_t>(saved_bytes)) + ".";
    finding.recommendation = "Collapse consecutive AsType casts into a single direct cast (or "
                             "remove both if the final dtype matches the original input).";
    finding.node_positions = {first_position, second_position};
    finding.estimated_savings_microseconds = saved_microseconds;
    finding.estimated_savings_bytes = saved_bytes;
    finding.evidence = {
        {"first_dtype", first_node->dtype_string},
        {"first_node", first_node->label},
        {"second_dtype", second_node->dtype_string},
        {"second_node", second_node->label},
    };
    findings.push_back(std::move(finding));
  }
}

} // namespace

void evaluate_overlapping_slice_hoist_rule(const PlanAdvisorContext& advisor_context,
                                           std::vector<AdvisorFinding>& findings) {
  evaluate_overlapping_slice_groups(advisor_context, findings);
  evaluate_redundant_cast_chains(advisor_context, findings);
}

} // namespace mlx_perf
