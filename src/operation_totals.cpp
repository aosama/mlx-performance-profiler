#include "operation_totals.h"

#include "timed_unit_work.h"

#include <algorithm>
#include <map>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue number_or_null(bool is_known, double number_value) {
  return is_known ? json_number(number_value) : JsonValue();
}

JsonValue int_array(const std::vector<int>& dimensions) {
  Array json_dimensions;
  for (const int dimension : dimensions) {
    json_dimensions.push_back(json_number(static_cast<double>(dimension)));
  }
  return JsonValue(std::move(json_dimensions));
}

OperationGroupKey key_for_node(const GraphNode& graph_node) {
  return {graph_node.op_name, graph_node.kernel_name,
          graph_node.shape_dimensions, graph_node.dtype_string};
}

double ranking_cost_microseconds(const OperationTotal& operation_total) {
  if (operation_total.is_per_node_timed) {
    return operation_total.total_compute_microseconds;
  }
  return operation_total.has_serial_duration ? operation_total.total_serial_duration_microseconds : 0.0;
}

void accumulate_node_into_group(const GpuTimeline& gpu_timeline,
                                const RunTelemetry& serial_telemetry,
                                std::size_t position,
                                bool is_per_node_timed,
                                OperationTotal& group_total) {
  const NodeTimeline& node_timeline = gpu_timeline.nodes[position];
  const GraphNode& graph_node = *node_timeline.node;
  ++group_total.node_count;
  if (is_per_node_timed && node_timeline.breakdown.is_compute_measured) {
    ++group_total.gpu_measured_node_count;
    group_total.total_compute_microseconds += node_timeline.breakdown.compute_microseconds;
  }
  if (const NodeTelemetry* serial_node =
          find_attributed_node(serial_telemetry, position, graph_node.op_name)) {
    group_total.has_serial_duration = true;
    group_total.total_serial_duration_microseconds += serial_node->duration_microseconds;
  }
  add_node_work(group_total.total_work, work_of_node(gpu_timeline, position, serial_telemetry));
}

void finalize_group(OperationTotal& group_total,
                    double total_gpu_execution_microseconds,
                    const MachineCeilings& machine_ceilings) {
  if (group_total.is_per_node_timed && total_gpu_execution_microseconds > 0.0) {
    group_total.has_share_of_gpu_execution = true;
    group_total.share_of_gpu_execution =
        group_total.total_compute_microseconds / total_gpu_execution_microseconds;
  }
  const bool has_gpu_window =
      group_total.is_per_node_timed && group_total.gpu_measured_node_count > 0;
  group_total.work_judgement = judge_work(
      group_total.total_work, machine_ceilings,
      group_total.total_compute_microseconds, has_gpu_window);
}

bool is_higher_cost_group(const OperationTotal& left, const OperationTotal& right) {
  const double left_cost = ranking_cost_microseconds(left);
  const double right_cost = ranking_cost_microseconds(right);
  if (left_cost != right_cost) {
    return left_cost > right_cost;
  }
  if (left.total_serial_duration_microseconds != right.total_serial_duration_microseconds) {
    return left.total_serial_duration_microseconds > right.total_serial_duration_microseconds;
  }
  return left.key < right.key;
}

double pair_ranking_cost(const PairedOperationTotal& paired_total) {
  const double baseline_cost = paired_total.has_baseline
      ? ranking_cost_microseconds(paired_total.baseline) : 0.0;
  const double candidate_cost = paired_total.has_candidate
      ? ranking_cost_microseconds(paired_total.candidate) : 0.0;
  return std::max(baseline_cost, candidate_cost);
}

bool is_higher_cost_pair(const PairedOperationTotal& left, const PairedOperationTotal& right) {
  const double left_cost = pair_ranking_cost(left);
  const double right_cost = pair_ranking_cost(right);
  if (left_cost != right_cost) {
    return left_cost > right_cost;
  }
  return left.key < right.key;
}

} // namespace

std::vector<OperationTotal> compute_operation_totals(
    const GpuTimeline& gpu_timeline,
    const RunTelemetry& serial_telemetry,
    const MachineCeilings& machine_ceilings) {
  const bool is_per_node_timed = gpu_timeline.granularity == TimelineGranularity::per_node;
  std::map<OperationGroupKey, OperationTotal> key_to_total;
  for (std::size_t position = 0; position < gpu_timeline.nodes.size(); ++position) {
    if (gpu_timeline.nodes[position].node == nullptr) {
      continue;
    }
    const GraphNode& graph_node = *gpu_timeline.nodes[position].node;
    const OperationGroupKey group_key = key_for_node(graph_node);
    auto [entry, was_inserted] = key_to_total.try_emplace(group_key);
    if (was_inserted) {
      entry->second.key = group_key;
      entry->second.shape_string = graph_node.shape_string;
      entry->second.is_per_node_timed = is_per_node_timed;
    }
    accumulate_node_into_group(gpu_timeline, serial_telemetry, position,
                               is_per_node_timed, entry->second);
  }
  std::vector<OperationTotal> totals;
  totals.reserve(key_to_total.size());
  for (auto& [group_key, group_total] : key_to_total) {
    finalize_group(group_total, gpu_timeline.measured_gpu_compute_microseconds, machine_ceilings);
    totals.push_back(std::move(group_total));
  }
  std::sort(totals.begin(), totals.end(), is_higher_cost_group);
  return totals;
}

std::vector<PairedOperationTotal> pair_operation_totals(
    const std::vector<OperationTotal>& baseline_totals,
    const std::vector<OperationTotal>& candidate_totals) {
  std::map<OperationGroupKey, PairedOperationTotal> key_to_pair;
  for (const OperationTotal& baseline_group : baseline_totals) {
    PairedOperationTotal& paired = key_to_pair[baseline_group.key];
    paired.key = baseline_group.key;
    paired.shape_string = baseline_group.shape_string;
    paired.has_baseline = true;
    paired.baseline = baseline_group;
  }
  for (const OperationTotal& candidate_group : candidate_totals) {
    PairedOperationTotal& paired = key_to_pair[candidate_group.key];
    paired.key = candidate_group.key;
    if (paired.shape_string.empty()) {
      paired.shape_string = candidate_group.shape_string;
    }
    paired.has_candidate = true;
    paired.candidate = candidate_group;
  }
  std::vector<PairedOperationTotal> paired_totals;
  paired_totals.reserve(key_to_pair.size());
  for (auto& [group_key, paired_group] : key_to_pair) {
    paired_totals.push_back(std::move(paired_group));
  }
  std::sort(paired_totals.begin(), paired_totals.end(), is_higher_cost_pair);
  return paired_totals;
}

JsonValue build_operation_totals_record(
    const std::vector<OperationTotal>& operation_totals) {
  Array total_records;
  for (const OperationTotal& group_total : operation_totals) {
    const WorkJudgement& judgement = group_total.work_judgement;
    const std::string limit_name(work_limit_name(judgement.limited_by));
    total_records.push_back(JsonValue(Object{
        {"op_name", json_text(group_total.key.op_name)},
        {"kernel_name", group_total.key.kernel_name.empty()
                            ? JsonValue()
                            : json_text(group_total.key.kernel_name)},
        {"output_shape", int_array(group_total.key.output_shape)},
        {"output_dtype", json_text(group_total.key.output_dtype)},
        {"node_count", json_number(static_cast<double>(group_total.node_count))},
        {"total_compute_us",
         number_or_null(group_total.is_per_node_timed, group_total.total_compute_microseconds)},
        {"share_of_gpu_execution",
         number_or_null(group_total.has_share_of_gpu_execution,
                        group_total.share_of_gpu_execution)},
        {"total_serial_duration_us",
         number_or_null(group_total.has_serial_duration,
                        group_total.total_serial_duration_microseconds)},
        {"total_bytes_read", json_number(static_cast<double>(group_total.total_work.bytes_read))},
        {"total_bytes_written",
         json_number(static_cast<double>(group_total.total_work.bytes_written))},
        {"total_arithmetic_ops",
         number_or_null(group_total.total_work.is_arithmetic_counted,
                        group_total.total_work.arithmetic_operations)},
        {"data_movement_share",
         number_or_null(judgement.has_shares, judgement.data_movement_share)},
        {"arithmetic_share",
         number_or_null(judgement.has_shares && judgement.has_arithmetic_time,
                        judgement.arithmetic_share)},
        {"limited_by", limit_name.empty() ? JsonValue() : json_text(limit_name)}}));
  }
  return JsonValue(std::move(total_records));
}

} // namespace mlx_perf
