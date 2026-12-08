#pragma once

// Plan Advisor first-principles foundations: one concern only — establish
// explicit operator semantics, statistics completeness, authoritative per-node
// execution cost grounding, and physical hardware residency constraints so
// downstream advisor rules never speculate over missing stats or isolated
// serial-eval sync overhead. Pure: no GPU, no files.

#include "dispatch_occupancy.h"
#include "gpu_timeline.h"
#include "graph_model.h"
#include "telemetry.h"
#include "work_limits.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace mlx_perf {

enum class NodeCostSource {
  measured_gpu_timeline,
  measured_cpu_timeline,
  serial_fallback,
  zero_launch_view,
  unmeasured,
};

enum class WorkStatisticsStatus {
  // Both data movement and arithmetic are modeled (or the op is a known
  // non-matrix-unit built-in primitive whose arithmetic is O(1)/element).
  complete,
  // Opaque CustomKernel without a declared arithmetic work model
  // (mlx_perf_kernel_work_declaration): arithmetic share is unknown, NOT 0%.
  arithmetic_unknown,
  // Node has no measured roofline shares (e.g. zero GPU compute or unmeasured).
  unmeasured,
};

struct OperatorSemantics {
  bool is_opaque_custom_kernel = false;
  // Known row-independent primitives across which a trailing sequence-axis
  // Slice preserves mathematical equivalence. Never true for opaque CustomKernel.
  bool is_stateless_row_wise = false;
  bool is_native_gemm = false;
};

struct NodeExecutionProfile {
  OperatorSemantics semantics;
  NodeCostSource cost_source = NodeCostSource::unmeasured;
  double cost_microseconds = 0.0;
  WorkStatisticsStatus work_stats_status = WorkStatisticsStatus::unmeasured;
  // Negative when dispatch grid or GPU core count is unknown.
  double lowest_core_coverage = -1.0;
  double highest_core_coverage = -1.0;
  std::uint64_t max_threadgroup_count = 0;
  // Serial launch count; -1 when serial pass did not match this node.
  int launch_count = -1;
};

// True when `stream_index` is a GPU stream in `gpu_timeline` (defaults true when unknown).
bool is_gpu_stream(const GpuTimeline& gpu_timeline, int stream_index);

// Classifies an MLX operator's semantic traits from its primitive name.
OperatorSemantics classify_operator_semantics(const std::string& op_name);

// Distinguishes complete roofline statistics from opaque custom kernels whose
// arithmetic work was never declared.
WorkStatisticsStatus classify_work_statistics_status(const GraphNode* graph_node,
                                                     const WorkJudgement& work_judgement);

// Resolves a node's authoritative execution cost in microseconds without
// substituting isolated single-node serial sync overhead for measured 0 µs GPU
// kernels or zero-launch views.
double resolve_authoritative_node_cost(const GpuTimeline& gpu_timeline,
                                       std::size_t node_position,
                                       const NodeTelemetry* serial_node,
                                       NodeCostSource& cost_source);

// Summarizes operator semantics, cost grounding, roofline completeness, and
// dispatch coverage bounds for one timeline node.
NodeExecutionProfile build_node_execution_profile(const GpuTimeline& gpu_timeline,
                                                  std::size_t node_position,
                                                  const NodeTelemetry* serial_node,
                                                  const WorkJudgement& work_judgement,
                                                  int gpu_core_count);

// True only when threadgroup SRAM physically caps resident threadgroups/core
// below what the dispatch grid actually demands across all GPU cores.
bool can_dispatch_benefit_from_higher_sram_residency(const KernelDispatch& kernel_dispatch,
                                                     const OccupancyBounds& occupancy_bounds,
                                                     int gpu_core_count);

} // namespace mlx_perf
