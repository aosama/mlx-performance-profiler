#include "advisor_rules/unrolled_slice_update_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace mlx_perf {
namespace {

constexpr std::size_t MIN_UNROLLED_CHAIN_LENGTH = 4;
constexpr double MAX_SINGLE_DISPATCH_OVERHEAD_US = 5.0;

bool is_slice_update_op(const GraphNode* node) {
  return node != nullptr && node->op_name.rfind("SliceUpdate", 0) == 0;
}

std::uint64_t node_traffic_bytes(const GraphNode& node) {
  const std::uint64_t recorded = node.work.bytes_read + node.work.bytes_written;
  return recorded > 0 ? recorded : 2ULL * static_cast<std::uint64_t>(node.output_bytes);
}

// Finds the unique upstream SliceUpdate feeding `consumer_pos` as its destination,
// or -1 when `consumer_pos` starts a new chain (or has an ambiguous diamond).
int find_previous_slice_update(const PlanAdvisorContext& advisor_context, int consumer_pos) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  const GraphNode* consumer_node = timeline_nodes[consumer_pos].node;
  if (!is_slice_update_op(consumer_node)) {
    return -1;
  }
  int matched_producer = -1;
  for (const int input_pos : timeline_nodes[consumer_pos].input_positions) {
    if (input_pos < 0 || static_cast<std::size_t>(input_pos) >= timeline_nodes.size()) {
      continue;
    }
    const GraphNode* producer_node = timeline_nodes[input_pos].node;
    if (!is_slice_update_op(producer_node) ||
        producer_node->op_name != consumer_node->op_name ||
        producer_node->output_bytes != consumer_node->output_bytes ||
        advisor_context.node_position_to_consumers[input_pos].size() != 1) {
      continue;
    }
    if (consumer_node->primary_input_array_id != 0 && producer_node->array_id != 0 &&
        consumer_node->primary_input_array_id != producer_node->array_id) {
      continue;
    }
    if (matched_producer != -1) {
      return -1;
    }
    matched_producer = input_pos;
  }
  return matched_producer;
}

int find_next_slice_update(const PlanAdvisorContext& advisor_context, int producer_pos) {
  const auto& consumers = advisor_context.node_position_to_consumers[producer_pos];
  if (consumers.size() != 1) {
    return -1;
  }
  const int next_pos = consumers.front();
  return find_previous_slice_update(advisor_context, next_pos) == producer_pos ? next_pos : -1;
}

bool has_unit_strides(const GraphNode& node) {
  return std::all_of(node.slice_strides.begin(), node.slice_strides.end(),
                     [](int stride) { return stride == 1; });
}

struct ContiguousRangeCheck {
  bool has_bounds = false;
  bool is_contiguous = false;
  int varying_axis = -1;
};

// Checks whether `positions` carry static unit-stride slice intervals that
// partition one contiguous `[min_start, max_end)` span along a single axis.
ContiguousRangeCheck check_contiguous_slice_bounds(const GpuTimeline& gpu_timeline,
                                                   const std::vector<int>& positions,
                                                   bool require_in_order) {
  if (positions.size() < 2) {
    return {};
  }
  const GraphNode* first = gpu_timeline.nodes[positions.front()].node;
  if (first == nullptr || first->slice_start_indices.empty() ||
      first->slice_start_indices.size() != first->slice_end_indices.size() ||
      !has_unit_strides(*first)) {
    return {};
  }
  const std::size_t rank = first->slice_start_indices.size();
  for (const int pos : positions) {
    const GraphNode* node = gpu_timeline.nodes[pos].node;
    if (node == nullptr || node->slice_start_indices.size() != rank ||
        node->slice_end_indices.size() != rank || !has_unit_strides(*node)) {
      return {};
    }
  }
  int varying_axis = -1;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const int base_start = first->slice_start_indices[axis];
    const int base_end = first->slice_end_indices[axis];
    const bool axis_varies = std::any_of(positions.begin(), positions.end(), [&](int pos) {
      const GraphNode* node = gpu_timeline.nodes[pos].node;
      return node->slice_start_indices[axis] != base_start ||
             node->slice_end_indices[axis] != base_end;
    });
    if (!axis_varies) {
      continue;
    }
    if (varying_axis != -1) {
      return {true, false, -1};
    }
    varying_axis = static_cast<int>(axis);
  }
  if (varying_axis < 0) {
    return {true, false, -1};
  }
  std::vector<std::pair<int, int>> intervals;
  intervals.reserve(positions.size());
  for (const int pos : positions) {
    const GraphNode* node = gpu_timeline.nodes[pos].node;
    intervals.emplace_back(node->slice_start_indices[varying_axis],
                           node->slice_end_indices[varying_axis]);
  }
  if (!require_in_order) {
    std::sort(intervals.begin(), intervals.end());
  }
  for (std::size_t index = 0; index < intervals.size(); ++index) {
    if (intervals[index].second <= intervals[index].first) {
      return {true, false, varying_axis};
    }
    if (index > 0 && intervals[index - 1].second != intervals[index].first) {
      return {true, false, varying_axis};
    }
  }
  return {true, true, varying_axis};
}

// Identifies the upstream source tensor key for a Slice node (works for both
// primitive producers and evaluated leaf arrays outside GpuTimeline::nodes).
std::uintptr_t resolve_slice_source_key(const GpuTimeline& gpu_timeline, int slice_pos) {
  const NodeTimeline& timeline = gpu_timeline.nodes[slice_pos];
  const GraphNode* slice_node = timeline.node;
  if (slice_node == nullptr) {
    return 0;
  }
  if (slice_node->primary_input_array_id != 0) {
    return slice_node->primary_input_array_id;
  }
  if (!timeline.input_positions.empty()) {
    const int producer_pos = timeline.input_positions.front();
    if (producer_pos >= 0 && static_cast<std::size_t>(producer_pos) < gpu_timeline.nodes.size()) {
      const GraphNode* producer = gpu_timeline.nodes[producer_pos].node;
      if (producer != nullptr && producer->array_id != 0) {
        return producer->array_id;
      }
      // Synthetic graph nodes without array_id: offset by 1 so position 0 is non-zero.
      return static_cast<std::uintptr_t>(producer_pos + 1);
    }
  }
  return 0;
}

struct SerialChainMetrics {
  std::vector<int> update_positions;
  std::vector<int> feeder_slice_positions;
  bool all_feeders_share_source = false;
  std::uint64_t destination_bytes = 0;
  std::uint64_t summed_patch_bytes = 0;
  std::uint64_t actual_traffic_bytes = 0;
  double total_cost_us = 0.0;
  double min_single_update_us = 0.0;
};

SerialChainMetrics collect_chain_metrics(const PlanAdvisorContext& advisor_context,
                                         const std::vector<int>& update_positions) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  SerialChainMetrics metrics;
  metrics.update_positions = update_positions;
  double min_update_cost = std::numeric_limits<double>::infinity();
  std::uintptr_t shared_source_key = 0;
  bool shared_source_valid = true;

  for (std::size_t idx = 0; idx < update_positions.size(); ++idx) {
    const int update_pos = update_positions[idx];
    const int prev_update_pos = idx > 0 ? update_positions[idx - 1] : -1;
    const GraphNode& update_node = *timeline_nodes[update_pos].node;
    metrics.destination_bytes = std::max<std::uint64_t>(
        metrics.destination_bytes,
        update_node.work.slice_update_destination_bytes > 0
            ? update_node.work.slice_update_destination_bytes
            : static_cast<std::uint64_t>(update_node.output_bytes));
    const double update_cost = advisor_context.node_position_to_cost_microseconds[update_pos];
    metrics.total_cost_us += update_cost;
    min_update_cost = std::min(min_update_cost, update_cost);
    metrics.actual_traffic_bytes += node_traffic_bytes(update_node);

    std::uint64_t step_patch_bytes = update_node.work.slice_update_patch_bytes;
    int step_feeder_slice = -1;
    for (const int input_pos : timeline_nodes[update_pos].input_positions) {
      if (input_pos == prev_update_pos || input_pos < 0 ||
          static_cast<std::size_t>(input_pos) >= timeline_nodes.size()) {
        continue;
      }
      const GraphNode* patch_node = timeline_nodes[input_pos].node;
      if (patch_node == nullptr) {
        continue;
      }
      if (step_patch_bytes == 0) {
        step_patch_bytes = static_cast<std::uint64_t>(patch_node->output_bytes);
      }
      if (patch_node->op_name == "Slice" &&
          advisor_context.node_position_to_consumers[input_pos].size() == 1) {
        step_feeder_slice = input_pos;
      }
    }
    metrics.summed_patch_bytes += step_patch_bytes;
    if (step_feeder_slice >= 0) {
      metrics.feeder_slice_positions.push_back(step_feeder_slice);
      metrics.total_cost_us +=
          advisor_context.node_position_to_cost_microseconds[step_feeder_slice];
      metrics.actual_traffic_bytes += node_traffic_bytes(*timeline_nodes[step_feeder_slice].node);
      const std::uintptr_t source_key =
          resolve_slice_source_key(advisor_context.gpu_timeline, step_feeder_slice);
      if (source_key == 0 || (shared_source_key != 0 && source_key != shared_source_key)) {
        shared_source_valid = false;
      } else {
        shared_source_key = source_key;
      }
    } else {
      shared_source_valid = false;
    }
  }
  metrics.min_single_update_us =
      std::isfinite(min_update_cost) ? min_update_cost : 0.0;
  metrics.all_feeders_share_source =
      shared_source_valid &&
      metrics.feeder_slice_positions.size() == metrics.update_positions.size();
  return metrics;
}

AdvisorFinding build_slice_update_chain_finding(const PlanAdvisorContext& advisor_context,
                                                const SerialChainMetrics& metrics) {
  const ContiguousRangeCheck dest_bounds =
      check_contiguous_slice_bounds(advisor_context.gpu_timeline, metrics.update_positions, false);
  const ContiguousRangeCheck feeder_bounds =
      metrics.all_feeders_share_source
          ? check_contiguous_slice_bounds(advisor_context.gpu_timeline,
                                          metrics.feeder_slice_positions, false)
          : ContiguousRangeCheck{};

  std::string pattern_kind = "serial_slot_scatter";
  std::string recommendation;
  if (dest_bounds.is_contiguous && (!feeder_bounds.has_bounds || feeder_bounds.is_contiguous)) {
    pattern_kind = "contiguous_range_copy";
    recommendation =
        "Replace the host loop of single-row/slot SliceUpdate calls with one contiguous range "
        "SliceUpdate (or an axis Concatenate with zero padding when resizing a fresh table) so "
        "O(k) dependent dispatches collapse to O(1).";
  } else if (dest_bounds.has_bounds && !dest_bounds.is_contiguous) {
    pattern_kind = "sparse_slot_scatter";
    recommendation =
        "Batch the scattered slot indices into one indexed gather/scatter (Take + batched "
        "scatter or a single multi-slot copy custom kernel) instead of chaining sequential "
        "per-slot SliceUpdate dispatches.";
  } else if (metrics.all_feeders_share_source) {
    pattern_kind = "shared_source_row_copy";
    recommendation =
        "Coalesce the per-row Slice + SliceUpdate loop over one source tensor into a single "
        "range SliceUpdate / Concatenate when slots are contiguous, or one Take + batched "
        "scatter when slot indices are sparse.";
  } else {
    recommendation =
        "Stack or concatenate the per-slot patches and issue one batched range SliceUpdate or "
        "multi-slot scatter kernel instead of chaining sequential single-slot updates.";
  }

  const std::uint64_t effective_patch_bytes = metrics.summed_patch_bytes > 0
      ? std::min(metrics.summed_patch_bytes,
                 metrics.destination_bytes > 0 ? metrics.destination_bytes
                                               : metrics.summed_patch_bytes)
      : metrics.destination_bytes;
  const std::uint64_t coalesced_traffic_bytes = 2ULL * effective_patch_bytes;
  const std::uint64_t saved_bytes = metrics.actual_traffic_bytes > coalesced_traffic_bytes
      ? metrics.actual_traffic_bytes - coalesced_traffic_bytes
      : 0;
  const double bandwidth_bps = advisor_context.machine_ceilings.memory_read_bytes_per_second;
  const double single_dispatch_us =
      std::min(metrics.min_single_update_us, MAX_SINGLE_DISPATCH_OVERHEAD_US);
  const double coalesced_cost_us = bandwidth_bps > 0.0
      ? (static_cast<double>(coalesced_traffic_bytes) / bandwidth_bps) * 1e6 + single_dispatch_us
      : metrics.total_cost_us / static_cast<double>(metrics.update_positions.size());
  const double saved_us = std::max(0.0, metrics.total_cost_us - coalesced_cost_us);

  const std::size_t update_count = metrics.update_positions.size();
  const std::size_t total_op_count =
      update_count + metrics.feeder_slice_positions.size();
  const GraphNode& head_node =
      *advisor_context.gpu_timeline.nodes[metrics.update_positions.front()].node;
  const GraphNode& tail_node =
      *advisor_context.gpu_timeline.nodes[metrics.update_positions.back()].node;

  AdvisorFinding finding;
  finding.rule_id = "unrolled_slice_update_chain";
  finding.category = "dispatch_overhead";
  finding.kernel_family = "SliceUpdate";
  finding.severity = std::max(
      AdvisorSeverity::warning,
      classify_savings_severity(saved_us, advisor_context.total_reference_microseconds,
                                saved_bytes));
  finding.title = "Unrolled chain of " + std::to_string(update_count) +
                  " sequential SliceUpdate ops (" + head_node.label + " -> ... -> " +
                  tail_node.label + ")";
  finding.summary =
      std::to_string(update_count) + " sequential SliceUpdate primitives" +
      (metrics.feeder_slice_positions.empty()
           ? std::string()
           : " (plus " + std::to_string(metrics.feeder_slice_positions.size()) +
                 " dedicated feeder Slice ops)") +
      " update " + format_bytes(metrics.destination_bytes) + " tensor " + tail_node.shape_string +
      " one slot/row at a time (" + format_bytes(metrics.summed_patch_bytes) +
      " total patch payload across " + std::to_string(total_op_count) +
      " dependent dispatches), costing " + format_microseconds(metrics.total_cost_us) + ".";
  finding.recommendation = recommendation;
  finding.node_positions = metrics.update_positions;
  finding.node_positions.insert(finding.node_positions.end(),
                                metrics.feeder_slice_positions.begin(),
                                metrics.feeder_slice_positions.end());
  finding.estimated_savings_microseconds = saved_us;
  finding.estimated_savings_bytes = saved_bytes;
  finding.evidence = {
      {"chain_length", std::to_string(update_count)},
      {"destination_bytes", std::to_string(metrics.destination_bytes)},
      {"feeder_slice_count", std::to_string(metrics.feeder_slice_positions.size())},
      {"pattern_kind", pattern_kind},
      {"summed_patch_bytes", std::to_string(metrics.summed_patch_bytes)},
  };
  return finding;
}

void evaluate_serial_slice_update_chains(const PlanAdvisorContext& advisor_context,
                                         std::vector<AdvisorFinding>& findings) {
  const int node_count = static_cast<int>(advisor_context.gpu_timeline.nodes.size());
  for (int pos = 0; pos < node_count; ++pos) {
    if (!is_slice_update_op(advisor_context.gpu_timeline.nodes[pos].node) ||
        find_previous_slice_update(advisor_context, pos) != -1) {
      continue;
    }
    std::vector<int> chain_positions{pos};
    for (int next_pos = find_next_slice_update(advisor_context, pos); next_pos != -1;
         next_pos = find_next_slice_update(advisor_context, next_pos)) {
      chain_positions.push_back(next_pos);
    }
    if (chain_positions.size() < MIN_UNROLLED_CHAIN_LENGTH) {
      continue;
    }
    const SerialChainMetrics metrics = collect_chain_metrics(advisor_context, chain_positions);
    findings.push_back(build_slice_update_chain_finding(advisor_context, metrics));
  }
}

void evaluate_per_row_slice_concat_fans(const PlanAdvisorContext& advisor_context,
                                        std::vector<AdvisorFinding>& findings) {
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int concat_pos = 0; concat_pos < static_cast<int>(timeline_nodes.size()); ++concat_pos) {
    const GraphNode* concat_node = timeline_nodes[concat_pos].node;
    if (concat_node == nullptr || concat_node->op_name != "Concatenate" ||
        timeline_nodes[concat_pos].input_positions.size() < MIN_UNROLLED_CHAIN_LENGTH) {
      continue;
    }
    std::vector<int> slice_inputs;
    std::uintptr_t shared_source_key = 0;
    bool all_same_source_slices = true;
    for (const int input_pos : timeline_nodes[concat_pos].input_positions) {
      if (input_pos < 0 || static_cast<std::size_t>(input_pos) >= timeline_nodes.size()) {
        all_same_source_slices = false;
        break;
      }
      const GraphNode* input_node = timeline_nodes[input_pos].node;
      if (input_node == nullptr || input_node->op_name != "Slice" ||
          advisor_context.node_position_to_consumers[input_pos].size() != 1) {
        all_same_source_slices = false;
        break;
      }
      const std::uintptr_t source_key =
          resolve_slice_source_key(advisor_context.gpu_timeline, input_pos);
      if (source_key == 0 || (shared_source_key != 0 && source_key != shared_source_key)) {
        all_same_source_slices = false;
        break;
      }
      shared_source_key = source_key;
      slice_inputs.push_back(input_pos);
    }
    if (!all_same_source_slices || slice_inputs.size() < MIN_UNROLLED_CHAIN_LENGTH) {
      continue;
    }
    const ContiguousRangeCheck slice_bounds =
        check_contiguous_slice_bounds(advisor_context.gpu_timeline, slice_inputs, true);
    const bool is_contiguous_reassembly = slice_bounds.is_contiguous;

    double total_cost_us = advisor_context.node_position_to_cost_microseconds[concat_pos];
    std::uint64_t actual_traffic_bytes = node_traffic_bytes(*concat_node);
    for (const int slice_pos : slice_inputs) {
      total_cost_us += advisor_context.node_position_to_cost_microseconds[slice_pos];
      actual_traffic_bytes += node_traffic_bytes(*timeline_nodes[slice_pos].node);
    }
    const std::uint64_t coalesced_traffic_bytes =
        2ULL * static_cast<std::uint64_t>(concat_node->output_bytes);
    const std::uint64_t saved_bytes = actual_traffic_bytes > coalesced_traffic_bytes
        ? actual_traffic_bytes - coalesced_traffic_bytes
        : 0;
    const double bandwidth_bps = advisor_context.machine_ceilings.memory_read_bytes_per_second;
    const double coalesced_cost_us = bandwidth_bps > 0.0
        ? (static_cast<double>(coalesced_traffic_bytes) / bandwidth_bps) * 1e6 + 2.0
        : total_cost_us / static_cast<double>(slice_inputs.size() + 1);
    const double saved_us = std::max(0.0, total_cost_us - coalesced_cost_us);

    AdvisorFinding finding;
    finding.rule_id = "unrolled_per_row_slice_concat";
    finding.category = "dispatch_overhead";
    finding.kernel_family = "Slice";
    finding.severity = std::max(
        AdvisorSeverity::warning,
        classify_savings_severity(saved_us, advisor_context.total_reference_microseconds,
                                  saved_bytes));
    finding.title = "Concatenate " + concat_node->label + " fans in " +
                    std::to_string(slice_inputs.size()) +
                    " single-row Slice ops from one source tensor";
    finding.summary =
        "Concatenate " + concat_node->label + " " + concat_node->shape_string + " gathers " +
        std::to_string(slice_inputs.size()) +
        " separate Slice primitives reading from the same source tensor, dispatching " +
        std::to_string(slice_inputs.size() + 1) + " primitives (" +
        format_microseconds(total_cost_us) + ") for " + format_bytes(concat_node->output_bytes) +
        " of output.";
    finding.recommendation = is_contiguous_reassembly
        ? "Replace the " + std::to_string(slice_inputs.size()) +
              " adjacent Slice ops plus Concatenate with a single contiguous range Slice on the "
              "source tensor."
        : "Collect the target row/slot indices into one integer index array and issue a single "
          "Take (take_axis) gather instead of slicing each row separately and concatenating.";
    finding.node_positions = slice_inputs;
    finding.node_positions.push_back(concat_pos);
    finding.estimated_savings_microseconds = saved_us;
    finding.estimated_savings_bytes = saved_bytes;
    finding.evidence = {
        {"concat_node", concat_node->label},
        {"pattern_kind",
         is_contiguous_reassembly ? "contiguous_range_reassembly" : "indexed_row_gather"},
        {"slice_count", std::to_string(slice_inputs.size())},
    };
    findings.push_back(std::move(finding));
  }
}

} // namespace

void evaluate_unrolled_slice_update_rule(const PlanAdvisorContext& advisor_context,
                                         std::vector<AdvisorFinding>& findings) {
  evaluate_serial_slice_update_chains(advisor_context, findings);
  evaluate_per_row_slice_concat_fans(advisor_context, findings);
}

} // namespace mlx_perf
