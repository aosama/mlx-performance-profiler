#include "advisor_rules/occupancy_cliff_rule.h"

#include "dispatch_occupancy.h"
#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <utility>

namespace mlx_perf {
namespace {

constexpr double OCCUPANCY_CLIFF_MIN_COMPUTE_MICROSECONDS = 150.0;
constexpr double REGISTER_CLIFF_MAX_DATA_SHARE = 0.50;

struct OccupancyCliffAccumulator {
  std::vector<int> node_positions;
  double total_cost_microseconds = 0.0;
  std::uint64_t peak_threadgroup_memory_bytes = 0;
  std::uint64_t lowest_max_threads = 0;
  int lowest_sram_waves = 0;
  bool has_sram_cliff = false;
  bool has_register_cliff = false;
};

AdvisorFinding build_occupancy_cliff_finding(const PlanAdvisorContext& advisor_context,
                                             const std::string& family_name,
                                             const OccupancyCliffAccumulator& accumulator) {
  const double recoverable_us = accumulator.total_cost_microseconds * 0.35;
  const bool primary_is_sram = accumulator.has_sram_cliff;

  AdvisorFinding finding;
  finding.rule_id = primary_is_sram ? "sram_occupancy_cliff" : "register_pressure_occupancy_cliff";
  finding.category = "gpu_occupancy";
  finding.severity = classify_savings_severity(
      recoverable_us, advisor_context.total_reference_microseconds, 0);
  finding.title = primary_is_sram
      ? "Threadgroup memory occupancy cliff in " + family_name + " (" +
            format_bytes(static_cast<std::size_t>(accumulator.peak_threadgroup_memory_bytes)) +
            "/TG)"
      : "Register-pressure occupancy cliff in " + family_name + " (max " +
            std::to_string(accumulator.lowest_max_threads) + " threads/TG)";
  finding.summary = primary_is_sram
      ? std::to_string(accumulator.node_positions.size()) + " launch(es) of " + family_name +
            " (" + format_microseconds(accumulator.total_cost_microseconds) + ") allocate " +
            format_bytes(static_cast<std::size_t>(accumulator.peak_threadgroup_memory_bytes)) +
            " of threadgroup memory (limiting resident threadgroups/core to <= " +
            std::to_string(std::max(1, accumulator.lowest_sram_waves)) + ")."
      : std::to_string(accumulator.node_positions.size()) + " launch(es) of " + family_name +
            " (" + format_microseconds(accumulator.total_cost_microseconds) +
            ") compile with max_threads_per_threadgroup = " +
            std::to_string(accumulator.lowest_max_threads) +
            ", indicating high register pressure limiting memory latency hiding.";
  finding.recommendation = primary_is_sram
      ? "Reduce threadgroup SRAM per tile (e.g. unpack weights into O(1) registers or use smaller "
        "staging tiles) to raise resident threadgroups per core above 2."
      : "Reduce per-thread live register arrays (scope pre-matmul temporaries or loop over rows "
        "from threadgroup SRAM) so the compiler raises max_threads_per_threadgroup.";
  finding.node_positions = accumulator.node_positions;
  finding.estimated_savings_microseconds = recoverable_us;
  finding.evidence = {
      {"kernel_family", family_name},
      {"node_count", std::to_string(accumulator.node_positions.size())},
      {"peak_threadgroup_memory_bytes", std::to_string(accumulator.peak_threadgroup_memory_bytes)},
      {"total_compute_us", format_microseconds(accumulator.total_cost_microseconds)},
  };
  if (accumulator.lowest_max_threads > 0) {
    finding.evidence["lowest_max_threads_per_threadgroup"] =
        std::to_string(accumulator.lowest_max_threads);
  }
  if (accumulator.lowest_sram_waves > 0) {
    finding.evidence["max_threadgroups_per_core_by_sram"] =
        std::to_string(accumulator.lowest_sram_waves);
  }
  return finding;
}

void inspect_node_occupancy_cliffs(
    const PlanAdvisorContext& advisor_context,
    int node_position,
    std::map<std::pair<std::string, std::string>, OccupancyCliffAccumulator>& family_to_cliff) {
  const GraphNode* graph_node = advisor_context.gpu_timeline.nodes[node_position].node;
  const WorkJudgement& judgement = advisor_context.node_position_to_work_judgement[node_position];
  if (graph_node == nullptr || judgement.limited_by == WorkLimit::arithmetic) {
    return;
  }
  const NodeTelemetry* serial_node = find_attributed_node(
      advisor_context.serial_telemetry, static_cast<std::size_t>(node_position),
      graph_node->op_name);
  if (serial_node == nullptr || serial_node->kernel_dispatches.empty()) {
    return;
  }
  const GpuDeviceFacts& device_facts = advisor_context.serial_telemetry.gpu_device_facts;
  const bool is_under_saturated = !judgement.has_shares ||
                                  judgement.data_movement_share < REGISTER_CLIFF_MAX_DATA_SHARE;
  bool node_has_sram_cliff = false;
  bool node_has_register_cliff = false;
  std::uint64_t peak_sram = 0;
  std::uint64_t lowest_max_threads = 0;
  int lowest_waves = 0;
  for (const KernelDispatch& dispatch : serial_node->kernel_dispatches) {
    const OccupancyBounds bounds = estimate_occupancy_bounds(dispatch, device_facts);
    if (bounds.is_sram_occupancy_limited) {
      node_has_sram_cliff = true;
      peak_sram = std::max(peak_sram, dispatch.threadgroup_memory_bytes);
      if (bounds.max_threadgroups_per_core_by_sram > 0 &&
          (lowest_waves == 0 || bounds.max_threadgroups_per_core_by_sram < lowest_waves)) {
        lowest_waves = bounds.max_threadgroups_per_core_by_sram;
      }
    }
    if (bounds.is_register_pressure_suspected && is_under_saturated) {
      node_has_register_cliff = true;
      if (lowest_max_threads == 0 || dispatch.max_threads_per_threadgroup < lowest_max_threads) {
        lowest_max_threads = dispatch.max_threads_per_threadgroup;
      }
    }
  }
  if (!node_has_sram_cliff && !node_has_register_cliff) {
    return;
  }
  OccupancyCliffAccumulator& accumulator =
      family_to_cliff[{graph_node->op_name, graph_node->kernel_name}];
  accumulator.node_positions.push_back(node_position);
  accumulator.total_cost_microseconds +=
      advisor_context.node_position_to_cost_microseconds[node_position];
  accumulator.has_sram_cliff |= node_has_sram_cliff;
  accumulator.has_register_cliff |= node_has_register_cliff;
  accumulator.peak_threadgroup_memory_bytes =
      std::max(accumulator.peak_threadgroup_memory_bytes, peak_sram);
  if (lowest_max_threads > 0 &&
      (accumulator.lowest_max_threads == 0 || lowest_max_threads < accumulator.lowest_max_threads)) {
    accumulator.lowest_max_threads = lowest_max_threads;
  }
  if (lowest_waves > 0 &&
      (accumulator.lowest_sram_waves == 0 || lowest_waves < accumulator.lowest_sram_waves)) {
    accumulator.lowest_sram_waves = lowest_waves;
  }
}

} // namespace

void evaluate_occupancy_cliff_rule(const PlanAdvisorContext& advisor_context,
                                   std::vector<AdvisorFinding>& findings) {
  std::map<std::pair<std::string, std::string>, OccupancyCliffAccumulator> family_to_cliff;
  const int node_count = static_cast<int>(advisor_context.gpu_timeline.nodes.size());
  for (int node_position = 0; node_position < node_count; ++node_position) {
    inspect_node_occupancy_cliffs(advisor_context, node_position, family_to_cliff);
  }
  for (const auto& [family_key, accumulator] : family_to_cliff) {
    if (accumulator.total_cost_microseconds >= OCCUPANCY_CLIFF_MIN_COMPUTE_MICROSECONDS) {
      const std::string family_name =
          family_key.second.empty() ? family_key.first : family_key.second;
      findings.push_back(build_occupancy_cliff_finding(advisor_context, family_name, accumulator));
    }
  }
}

} // namespace mlx_perf
