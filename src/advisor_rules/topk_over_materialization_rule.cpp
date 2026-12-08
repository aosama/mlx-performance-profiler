#include "advisor_rules/topk_over_materialization_rule.h"

#include "text_format.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace mlx_perf {
namespace {

constexpr double MAX_KEPT_RATIO_FOR_TOPK_ALERT = 0.15;
constexpr double MIN_AGGREGATED_COMPUTE_MICROSECONDS = 250.0;
constexpr double MIN_GPU_TIME_SHARE = 0.02;

struct TopkSliceMatch {
  int partitioned_axis = -1;
  int full_width = 0;
  int kept_width = 0;
  std::int64_t row_count = 1;
};

struct TopkGroupKey {
  std::string op_name;
  std::vector<int> producer_shape;
  std::vector<int> slice_shape;
  std::string dtype_string;

  auto operator<=>(const TopkGroupKey&) const = default;
};

struct TopkGroupAccumulator {
  TopkSliceMatch slice_match;
  std::vector<int> node_positions;
  int instance_count = 0;
  double total_cost_microseconds = 0.0;
  std::uint64_t total_wasted_index_bytes = 0;
};

// Matches a Slice narrowing exactly one axis from full_width (N) to kept_width (K)
// where K / N <= 0.15 and all other dimensions are unchanged.
bool detect_narrow_partition_slice(const std::vector<int>& producer_shape,
                                   const std::vector<int>& slice_shape,
                                   TopkSliceMatch& slice_match) {
  if (producer_shape.empty() || producer_shape.size() != slice_shape.size()) {
    return false;
  }
  int narrowed_axis = -1;
  for (std::size_t axis_index = 0; axis_index < producer_shape.size(); ++axis_index) {
    if (producer_shape[axis_index] == slice_shape[axis_index]) {
      continue;
    }
    if (narrowed_axis != -1 || producer_shape[axis_index] <= 1 || slice_shape[axis_index] <= 0 ||
        slice_shape[axis_index] >= producer_shape[axis_index]) {
      return false;
    }
    narrowed_axis = static_cast<int>(axis_index);
  }
  if (narrowed_axis == -1) {
    return false;
  }
  const double kept_ratio = static_cast<double>(slice_shape[narrowed_axis]) /
                            static_cast<double>(producer_shape[narrowed_axis]);
  if (kept_ratio > MAX_KEPT_RATIO_FOR_TOPK_ALERT) {
    return false;
  }
  std::int64_t rows = 1;
  for (std::size_t axis_index = 0; axis_index < producer_shape.size(); ++axis_index) {
    if (static_cast<int>(axis_index) != narrowed_axis && producer_shape[axis_index] > 0) {
      rows *= static_cast<std::int64_t>(producer_shape[axis_index]);
    }
  }
  slice_match = {narrowed_axis, producer_shape[narrowed_axis], slice_shape[narrowed_axis], rows};
  return true;
}

std::string format_percent_value(double fraction) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", fraction * 100.0);
  return formatted_percent;
}

AdvisorFinding build_topk_finding(const PlanAdvisorContext& advisor_context,
                                  const TopkGroupKey& group_key,
                                  const TopkGroupAccumulator& accumulator) {
  const double discard_ratio =
      1.0 - static_cast<double>(accumulator.slice_match.kept_width) /
                static_cast<double>(accumulator.slice_match.full_width);
  const double estimated_savings_us = accumulator.total_cost_microseconds * discard_ratio * 0.75;
  const std::string discard_percent = format_percent_value(discard_ratio);
  const bool is_single_row = accumulator.slice_match.row_count == 1;

  AdvisorFinding finding;
  finding.rule_id = "topk_over_materialization";
  finding.category = "memory_traffic";
  finding.severity = classify_savings_severity(
      estimated_savings_us, advisor_context.total_reference_microseconds,
      accumulator.total_wasted_index_bytes);
  finding.title = group_key.op_name + " -> Slice discards " + discard_percent +
                  " of written indices (" + std::to_string(accumulator.slice_match.kept_width) +
                  " of " + std::to_string(accumulator.slice_match.full_width) +
                  (accumulator.instance_count > 1
                       ? ", " + std::to_string(accumulator.instance_count) + " layers"
                       : "") + ")";
  finding.summary = std::to_string(accumulator.instance_count) + " " + group_key.op_name +
                    " + Slice pair(s) partition " +
                    std::to_string(accumulator.slice_match.row_count) + " row(s) of width " +
                    std::to_string(accumulator.slice_match.full_width) + " and discard " +
                    discard_percent + " (" +
                    format_bytes(static_cast<std::size_t>(accumulator.total_wasted_index_bytes)) +
                    " of wasted index output), spending " +
                    format_microseconds(accumulator.total_cost_microseconds) + ".";
  finding.recommendation = is_single_row
      ? "Single-row workload (rows = 1): keep native " + group_key.op_name +
            " unless a benchmark confirms a custom Top-K kernel beats it at single-row latency; "
            "gate fused radix/heap Top-K for multi-row (rows >= 2) prefill or verify steps."
      : "Replace " + group_key.op_name + " + Slice with a single-launch fused Top-K kernel "
            "(radix-select or threadgroup heap) for multi-row workloads (rows = " +
            std::to_string(accumulator.slice_match.row_count) +
            " >= 2), and keep native " + group_key.op_name + " for single-row (rows = 1) decode.";
  finding.node_positions = accumulator.node_positions;
  finding.estimated_savings_microseconds = estimated_savings_us;
  finding.estimated_savings_bytes = accumulator.total_wasted_index_bytes;
  finding.evidence = {
      {"discard_ratio", discard_percent},
      {"full_width_n", std::to_string(accumulator.slice_match.full_width)},
      {"instance_count", std::to_string(accumulator.instance_count)},
      {"kept_width_k", std::to_string(accumulator.slice_match.kept_width)},
      {"rows", std::to_string(accumulator.slice_match.row_count)},
      {"total_compute_us", format_microseconds(accumulator.total_cost_microseconds)},
      {"wasted_index_bytes", std::to_string(accumulator.total_wasted_index_bytes)},
  };
  return finding;
}

} // namespace

void evaluate_topk_over_materialization_rule(const PlanAdvisorContext& advisor_context,
                                             std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  std::map<TopkGroupKey, TopkGroupAccumulator> group_to_accumulator;

  for (int producer_position = 0; producer_position < static_cast<int>(timeline_nodes.size());
       ++producer_position) {
    const GraphNode* producer_node = timeline_nodes[producer_position].node;
    if (producer_node == nullptr ||
        (producer_node->op_name != "ArgPartition" && producer_node->op_name != "ArgSort")) {
      continue;
    }
    const auto& consumers = advisor_context.node_position_to_consumers[producer_position];
    if (consumers.size() != 1) {
      continue;
    }
    const int slice_position = consumers.front();
    const GraphNode* slice_node = timeline_nodes[slice_position].node;
    TopkSliceMatch slice_match;
    if (slice_node == nullptr || slice_node->op_name != "Slice" ||
        !detect_narrow_partition_slice(producer_node->shape_dimensions,
                                       slice_node->shape_dimensions, slice_match)) {
      continue;
    }
    const TopkGroupKey group_key{producer_node->op_name, producer_node->shape_dimensions,
                                 slice_node->shape_dimensions, producer_node->dtype_string};
    TopkGroupAccumulator& accumulator = group_to_accumulator[group_key];
    accumulator.slice_match = slice_match;
    accumulator.node_positions.push_back(producer_position);
    accumulator.node_positions.push_back(slice_position);
    ++accumulator.instance_count;
    accumulator.total_cost_microseconds +=
        advisor_context.node_position_to_cost_microseconds[producer_position] +
        advisor_context.node_position_to_cost_microseconds[slice_position];
    if (producer_node->output_bytes > slice_node->output_bytes) {
      accumulator.total_wasted_index_bytes +=
          static_cast<std::uint64_t>(producer_node->output_bytes - slice_node->output_bytes);
    }
  }

  for (const auto& [group_key, accumulator] : group_to_accumulator) {
    const double gpu_share = advisor_context.total_reference_microseconds > 0.0
        ? accumulator.total_cost_microseconds / advisor_context.total_reference_microseconds
        : 0.0;
    if (accumulator.total_cost_microseconds >= MIN_AGGREGATED_COMPUTE_MICROSECONDS ||
        gpu_share >= MIN_GPU_TIME_SHARE) {
      findings.push_back(build_topk_finding(advisor_context, group_key, accumulator));
    }
  }
}

} // namespace mlx_perf
