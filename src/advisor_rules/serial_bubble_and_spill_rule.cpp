#include "advisor_rules/serial_bubble_and_spill_rule.h"

#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <utility>

namespace mlx_perf {
namespace {

constexpr double LOW_CORE_COVERAGE_THRESHOLD = 0.25;
constexpr double SERIAL_BUBBLE_MIN_COMPUTE_MICROSECONDS = 300.0;
constexpr double SERIAL_BUBBLE_MIN_GPU_SHARE = 0.02;

constexpr double SPILL_MIN_CORE_COVERAGE = 0.75;
constexpr double SPILL_MIN_COMPUTE_MICROSECONDS = 200.0;
constexpr double SPILL_MAX_ROOFLINE_SHARE = 0.30;

struct BubbleGroupAccumulator {
  std::vector<int> node_positions;
  double total_cost_microseconds = 0.0;
  double lowest_coverage = 1.0;
  double highest_coverage = 0.0;
};

struct SpillGroupAccumulator {
  std::vector<int> node_positions;
  double total_cost_microseconds = 0.0;
  double worst_data_share = 1.0;
  std::uint64_t lowest_max_threads_per_threadgroup = 0;
};

std::string format_percent_text(double fraction) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", fraction * 100.0);
  return formatted_percent;
}

std::string display_family_name(const std::pair<std::string, std::string>& family_key) {
  return family_key.second.empty() ? family_key.first : family_key.second;
}

AdvisorFinding build_serial_bubble_finding(const PlanAdvisorContext& advisor_context,
                                           const std::string& family_name,
                                           int gpu_core_count,
                                           const BubbleGroupAccumulator& accumulator) {
  const double recoverable_us =
      std::min(accumulator.total_cost_microseconds * (1.0 - accumulator.highest_coverage),
               accumulator.total_cost_microseconds * 0.75);
  AdvisorFinding finding;
  finding.rule_id = "serial_gpu_bubble";
  finding.category = "gpu_occupancy";
  finding.severity = classify_savings_severity(
      recoverable_us, advisor_context.total_reference_microseconds, 0);
  finding.title = "Low-core-coverage serial GPU bubble in " + family_name + " (" +
                  format_percent_text(accumulator.lowest_coverage) + " of " +
                  std::to_string(gpu_core_count) + " cores)";
  finding.summary = std::to_string(accumulator.node_positions.size()) + " launch(es) of " +
                    family_name + " occupy at most " +
                    format_percent_text(accumulator.highest_coverage) + " of the GPU's " +
                    std::to_string(gpu_core_count) + " cores while accumulating " +
                    format_microseconds(accumulator.total_cost_microseconds) + ".";
  finding.recommendation = "Parallelize " + family_name +
                           " across more threadgroups/SIMD groups, fuse it into an adjacent "
                           "kernel, or replace serial helper loops with a vectorized pass.";
  finding.node_positions = accumulator.node_positions;
  finding.estimated_savings_microseconds = recoverable_us;
  finding.evidence = {
      {"gpu_core_count", std::to_string(gpu_core_count)},
      {"kernel_family", family_name},
      {"lowest_core_coverage", format_percent_text(accumulator.lowest_coverage)},
      {"node_count", std::to_string(accumulator.node_positions.size())},
      {"total_compute_us", format_microseconds(accumulator.total_cost_microseconds)},
  };
  return finding;
}

void evaluate_serial_bubbles(const PlanAdvisorContext& advisor_context,
                             std::vector<AdvisorFinding>& findings) {
  const int gpu_core_count = advisor_context.serial_telemetry.gpu_device_facts.gpu_core_count;
  if (gpu_core_count <= 0) {
    return;
  }
  std::map<std::pair<std::string, std::string>, BubbleGroupAccumulator> family_to_bubble;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const GraphNode* graph_node = timeline_nodes[node_position].node;
    const double coverage = advisor_context.node_position_to_lowest_core_coverage[node_position];
    if (graph_node == nullptr || coverage < 0.0 || coverage >= LOW_CORE_COVERAGE_THRESHOLD) {
      continue;
    }
    BubbleGroupAccumulator& accumulator =
        family_to_bubble[{graph_node->op_name, graph_node->kernel_name}];
    accumulator.node_positions.push_back(node_position);
    accumulator.total_cost_microseconds +=
        advisor_context.node_position_to_cost_microseconds[node_position];
    accumulator.lowest_coverage = std::min(accumulator.lowest_coverage, coverage);
    accumulator.highest_coverage = std::max(accumulator.highest_coverage, coverage);
  }

  for (const auto& [family_key, accumulator] : family_to_bubble) {
    const double gpu_share = advisor_context.total_reference_microseconds > 0.0
        ? accumulator.total_cost_microseconds / advisor_context.total_reference_microseconds
        : 0.0;
    if (accumulator.total_cost_microseconds >= SERIAL_BUBBLE_MIN_COMPUTE_MICROSECONDS ||
        gpu_share >= SERIAL_BUBBLE_MIN_GPU_SHARE) {
      findings.push_back(build_serial_bubble_finding(
          advisor_context, display_family_name(family_key), gpu_core_count, accumulator));
    }
  }
}

std::uint64_t find_lowest_max_threads(const RunTelemetry& serial_telemetry,
                                      std::size_t node_position,
                                      const std::string& op_name) {
  const NodeTelemetry* serial_node = find_attributed_node(serial_telemetry, node_position, op_name);
  if (serial_node == nullptr) {
    return 0;
  }
  std::uint64_t lowest_limit = 0;
  for (const KernelDispatch& dispatch : serial_node->kernel_dispatches) {
    if (dispatch.max_threads_per_threadgroup > 0 &&
        (lowest_limit == 0 || dispatch.max_threads_per_threadgroup < lowest_limit)) {
      lowest_limit = dispatch.max_threads_per_threadgroup;
    }
  }
  return lowest_limit;
}

AdvisorFinding build_register_spill_finding(const PlanAdvisorContext& advisor_context,
                                            const std::string& kernel_name,
                                            const SpillGroupAccumulator& accumulator) {
  const double recoverable_us = accumulator.total_cost_microseconds * 0.5;
  AdvisorFinding finding;
  finding.rule_id = "suspected_register_spill";
  finding.category = "kernel_efficiency";
  finding.severity = classify_savings_severity(
      recoverable_us, advisor_context.total_reference_microseconds, 0);
  finding.title = "Suspected register spill or low shader efficiency in " + kernel_name;
  finding.summary = kernel_name + " fills >= 75% of GPU cores across " +
                    std::to_string(accumulator.node_positions.size()) + " launch(es) (" +
                    format_microseconds(accumulator.total_cost_microseconds) +
                    ") yet reaches only " + format_percent_text(accumulator.worst_data_share) +
                    " of the memory reading ceiling and < 30% of arithmetic capacity.";
  finding.recommendation = "Inspect thread-local arrays with runtime-indexed loops in " +
                           kernel_name +
                           "; unroll small constant bounds or reduce per-thread live state to "
                           "avoid spilling registers to thread-local memory.";
  finding.node_positions = accumulator.node_positions;
  finding.estimated_savings_microseconds = recoverable_us;
  finding.evidence = {
      {"data_movement_share", format_percent_text(accumulator.worst_data_share)},
      {"kernel_name", kernel_name},
      {"node_count", std::to_string(accumulator.node_positions.size())},
      {"total_compute_us", format_microseconds(accumulator.total_cost_microseconds)},
  };
  if (accumulator.lowest_max_threads_per_threadgroup > 0) {
    finding.evidence["max_threads_per_threadgroup"] =
        std::to_string(accumulator.lowest_max_threads_per_threadgroup);
  }
  return finding;
}

void evaluate_suspected_register_spills(const PlanAdvisorContext& advisor_context,
                                        std::vector<AdvisorFinding>& findings) {
  std::map<std::string, SpillGroupAccumulator> kernel_to_spill;
  const auto& timeline_nodes = advisor_context.gpu_timeline.nodes;
  for (int node_position = 0; node_position < static_cast<int>(timeline_nodes.size());
       ++node_position) {
    const GraphNode* graph_node = timeline_nodes[node_position].node;
    if (graph_node == nullptr || graph_node->op_name != "CustomKernel") {
      continue;
    }
    const double coverage = advisor_context.node_position_to_lowest_core_coverage[node_position];
    const WorkJudgement& judgement = advisor_context.node_position_to_work_judgement[node_position];
    if (coverage < SPILL_MIN_CORE_COVERAGE || judgement.limited_by != WorkLimit::neither ||
        !judgement.has_shares || judgement.data_movement_share >= SPILL_MAX_ROOFLINE_SHARE ||
        (judgement.has_arithmetic_time && judgement.arithmetic_share >= SPILL_MAX_ROOFLINE_SHARE)) {
      continue;
    }
    const std::string kernel_label =
        graph_node->kernel_name.empty() ? graph_node->label : graph_node->kernel_name;
    SpillGroupAccumulator& accumulator = kernel_to_spill[kernel_label];
    accumulator.node_positions.push_back(node_position);
    accumulator.total_cost_microseconds +=
        advisor_context.node_position_to_cost_microseconds[node_position];
    accumulator.worst_data_share =
        std::min(accumulator.worst_data_share, judgement.data_movement_share);
    const std::uint64_t thread_limit = find_lowest_max_threads(
        advisor_context.serial_telemetry, static_cast<std::size_t>(node_position),
        graph_node->op_name);
    if (thread_limit > 0 && (accumulator.lowest_max_threads_per_threadgroup == 0 ||
                             thread_limit < accumulator.lowest_max_threads_per_threadgroup)) {
      accumulator.lowest_max_threads_per_threadgroup = thread_limit;
    }
  }

  for (const auto& [kernel_name, accumulator] : kernel_to_spill) {
    if (accumulator.total_cost_microseconds >= SPILL_MIN_COMPUTE_MICROSECONDS) {
      findings.push_back(build_register_spill_finding(advisor_context, kernel_name, accumulator));
    }
  }
}

} // namespace

void evaluate_serial_bubble_and_spill_rule(const PlanAdvisorContext& advisor_context,
                                           std::vector<AdvisorFinding>& findings) {
  evaluate_serial_bubbles(advisor_context, findings);
  evaluate_suspected_register_spills(advisor_context, findings);
}

} // namespace mlx_perf
