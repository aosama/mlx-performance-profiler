#pragma once

// Operation totals: one concern only — aggregate a measurement's nodes by
// (op_name, kernel_name, output_shape, output_dtype) so multi-layer models
// immediately show which kernel families and shapes dominate GPU time and
// what aggregate roofline utilization they reach (#69). Pure: no GPU, no files.

#include "gpu_timeline.h"
#include "json_value.h"
#include "machine_ceilings.h"
#include "node_work.h"
#include "telemetry.h"
#include "work_limits.h"

#include <string>
#include <tuple>
#include <vector>

namespace mlx_perf {

struct OperationGroupKey {
  std::string op_name;
  std::string kernel_name;
  std::vector<int> output_shape;
  std::string output_dtype;

  auto operator<=>(const OperationGroupKey&) const = default;
};

struct OperationTotal {
  OperationGroupKey key;
  std::string shape_string;
  int node_count = 0;
  // True in per-node runs (where per-node GPU compute is measured). In
  // per-stage runs, nodes have no individual GPU window, so total_compute_us
  // and share_of_gpu_execution are null in JSON.
  bool is_per_node_timed = false;
  int gpu_measured_node_count = 0;
  double total_compute_microseconds = 0.0;
  bool has_share_of_gpu_execution = false;
  double share_of_gpu_execution = 0.0;
  bool has_serial_duration = false;
  double total_serial_duration_microseconds = 0.0;
  NodeWork total_work;
  WorkJudgement work_judgement;
};

struct PairedOperationTotal {
  OperationGroupKey key;
  std::string shape_string;
  bool has_baseline = false;
  OperationTotal baseline;
  bool has_candidate = false;
  OperationTotal candidate;
};

// Groups every node in `gpu_timeline` by (op_name, kernel_name, output_shape,
// output_dtype), sums GPU compute (matching job.measured_gpu_execution_us),
// serial time and work, judges aggregate work against `machine_ceilings`, and
// sorts descending by cost.
std::vector<OperationTotal> compute_operation_totals(
    const GpuTimeline& gpu_timeline,
    const RunTelemetry& serial_telemetry,
    const MachineCeilings& machine_ceilings);

// Pairs two variants' rollups by key, sorted descending by the larger side's
// time, for side-by-side comparison tables.
std::vector<PairedOperationTotal> pair_operation_totals(
    const std::vector<OperationTotal>& baseline_totals,
    const std::vector<OperationTotal>& candidate_totals);

// Serializes `operation_totals` as the JSON array for the measurement file.
JsonValue build_operation_totals_record(
    const std::vector<OperationTotal>& operation_totals);

} // namespace mlx_perf
