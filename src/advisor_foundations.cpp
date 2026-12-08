#include "advisor_foundations.h"

#include <algorithm>
#include <set>
#include <string_view>

namespace mlx_perf {
namespace {

// Built-in operations whose output at sequence row r depends strictly on input
// row r along the penultimate axis. Opaque CustomKernel is excluded because
// arbitrary shaders (e.g. FlashAttention, recurrent linear attention, Conv1d,
// MoE tile builders) can mix across rows.
const std::set<std::string_view> KNOWN_STATELESS_ROW_WISE_OPS = {
    "Matmul", "MatMul", "AddMM", "QuantizedMatmul", "GatherMM", "GatherQMM",
    "RMSNorm", "LayerNorm", "Add", "Subtract", "Multiply", "Divide",
    "Sigmoid", "SiLU", "GELU", "Exp", "Sqrt", "Rsqrt", "Square",
    "Softmax", "AsType"};

const std::set<std::string_view> NATIVE_GEMM_OPS = {
    "Matmul", "MatMul", "AddMM", "QuantizedMatmul", "GatherMM", "GatherQMM"};

void summarize_dispatch_coverage(const NodeTelemetry* serial_node,
                                 int gpu_core_count,
                                 NodeExecutionProfile& profile) {
  if (serial_node == nullptr) {
    return;
  }
  profile.launch_count = static_cast<int>(serial_node->kernel_dispatches.size());
  if (serial_node->kernel_dispatches.empty()) {
    return;
  }
  double lowest_coverage = 1.0;
  double highest_coverage = 0.0;
  bool has_coverage = false;
  for (const KernelDispatch& kernel_dispatch : serial_node->kernel_dispatches) {
    const std::uint64_t threadgroups = count_threadgroups(kernel_dispatch);
    profile.max_threadgroup_count = std::max(profile.max_threadgroup_count, threadgroups);
    if (gpu_core_count > 0) {
      const double dispatch_coverage = gpu_core_coverage(threadgroups, gpu_core_count);
      if (dispatch_coverage >= 0.0) {
        lowest_coverage = std::min(lowest_coverage, dispatch_coverage);
        highest_coverage = std::max(highest_coverage, dispatch_coverage);
        has_coverage = true;
      }
    }
  }
  if (has_coverage) {
    profile.lowest_core_coverage = lowest_coverage;
    profile.highest_core_coverage = highest_coverage;
  }
}

} // namespace

bool is_gpu_stream(const GpuTimeline& gpu_timeline, int stream_index) {
  for (const StreamTimeline& stream : gpu_timeline.streams) {
    if (stream.stream_index == stream_index) {
      return stream.is_gpu;
    }
  }
  return true;
}

OperatorSemantics classify_operator_semantics(const std::string& op_name) {
  OperatorSemantics semantics;
  semantics.is_opaque_custom_kernel = (op_name == "CustomKernel");
  semantics.is_stateless_row_wise =
      KNOWN_STATELESS_ROW_WISE_OPS.contains(op_name) || op_name.rfind("Compiled", 0) == 0;
  semantics.is_native_gemm = NATIVE_GEMM_OPS.contains(op_name);
  return semantics;
}

WorkStatisticsStatus classify_work_statistics_status(const GraphNode* graph_node,
                                                     const WorkJudgement& work_judgement) {
  if (graph_node == nullptr || !work_judgement.has_shares) {
    return WorkStatisticsStatus::unmeasured;
  }
  if (graph_node->op_name == "CustomKernel" && !work_judgement.has_arithmetic_time) {
    return WorkStatisticsStatus::arithmetic_unknown;
  }
  return WorkStatisticsStatus::complete;
}

double resolve_authoritative_node_cost(const GpuTimeline& gpu_timeline,
                                       std::size_t node_position,
                                       const NodeTelemetry* serial_node,
                                       NodeCostSource& cost_source) {
  const NodeTimeline& node_timeline = gpu_timeline.nodes[node_position];
  const GraphNode* graph_node = node_timeline.node;
  if (gpu_timeline.granularity == TimelineGranularity::per_node) {
    // When Metal/CUPTI measured this node's GPU window, 0.0 µs means a
    // sub-microsecond kernel — never fall back to isolated serial eval wall
    // time, which is dominated by 150-700 µs of command-buffer sync latency.
    if (node_timeline.breakdown.is_compute_measured) {
      cost_source = NodeCostSource::measured_gpu_timeline;
      return node_timeline.breakdown.compute_microseconds;
    }
    if (graph_node != nullptr && !is_gpu_stream(gpu_timeline, graph_node->stream_index)) {
      cost_source = NodeCostSource::measured_cpu_timeline;
      return node_timeline.breakdown.compute_microseconds;
    }
  }
  if (serial_node != nullptr && serial_node->kernel_dispatches.empty() &&
      node_timeline.breakdown.compute_microseconds == 0.0) {
    cost_source = NodeCostSource::zero_launch_view;
    return 0.0;
  }
  if (serial_node != nullptr && serial_node->duration_microseconds > 0.0) {
    cost_source = NodeCostSource::serial_fallback;
    return serial_node->duration_microseconds;
  }
  cost_source = NodeCostSource::unmeasured;
  return node_timeline.breakdown.compute_microseconds;
}

NodeExecutionProfile build_node_execution_profile(const GpuTimeline& gpu_timeline,
                                                  std::size_t node_position,
                                                  const NodeTelemetry* serial_node,
                                                  const WorkJudgement& work_judgement,
                                                  int gpu_core_count) {
  NodeExecutionProfile profile;
  const GraphNode* graph_node = gpu_timeline.nodes[node_position].node;
  if (graph_node != nullptr) {
    profile.semantics = classify_operator_semantics(graph_node->op_name);
  }
  profile.cost_microseconds = resolve_authoritative_node_cost(
      gpu_timeline, node_position, serial_node, profile.cost_source);
  profile.work_stats_status = classify_work_statistics_status(graph_node, work_judgement);
  summarize_dispatch_coverage(serial_node, gpu_core_count, profile);
  return profile;
}

bool can_dispatch_benefit_from_higher_sram_residency(const KernelDispatch& kernel_dispatch,
                                                     const OccupancyBounds& occupancy_bounds,
                                                     int gpu_core_count) {
  if (!occupancy_bounds.is_sram_occupancy_limited ||
      occupancy_bounds.max_threadgroups_per_core_by_sram > 1) {
    return false;
  }
  const std::uint64_t launched_threadgroups = count_threadgroups(kernel_dispatch);
  if (launched_threadgroups == 0) {
    return false;
  }
  // If core count is known, SRAM residency can only throttle execution when the
  // dispatch launches more threadgroups than currently fit across all cores.
  if (gpu_core_count > 0) {
    const std::uint64_t resident_capacity =
        static_cast<std::uint64_t>(gpu_core_count) *
        static_cast<std::uint64_t>(std::max(1, occupancy_bounds.max_threadgroups_per_core_by_sram));
    return launched_threadgroups > resident_capacity;
  }
  return true;
}

} // namespace mlx_perf
