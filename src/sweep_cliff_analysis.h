#pragma once

// Sweep fallback-cliff detector & empirical scaling classifier (#84):
// analyzes adjacent points in a parameter sweep for vanished CustomKernels,
// composed-op fallback explosions, super-linear time-per-unit jumps, and
// log-log empirical complexity slopes (O(1), O(N), O(N log N), O(N^2)).
// Pure: no GPU.

#include "json_value.h"
#include "operation_totals.h"
#include "sweep_measurement.h"

#include <string>
#include <vector>

namespace mlx_perf {

struct SweepCliffPoint {
  std::string point_name;
  bool has_parameter_value = false;
  double parameter_value = 0.0;
  double gpu_span_microseconds = 0.0;
  int executed_node_count = 0;
  std::vector<OperationTotal> operation_totals;
};

struct SweepCliff {
  std::string from_point;
  std::string to_point;
  double from_parameter_value = 0.0;
  double to_parameter_value = 0.0;
  bool has_parameter_values = false;
  std::vector<std::string> vanished_kernels;
  std::vector<std::string> added_ops;
  int node_count_delta = 0;
  double gpu_span_delta_microseconds = 0.0;
  double time_per_unit_jump_ratio = 0.0;
  bool has_time_per_unit_jump = false;
};

struct EmpiricalScalingFit {
  std::string op_family;
  double log_log_slope = 0.0;
  std::string complexity_class;  // "O(1)", "O(N)", "O(N log N)", "O(N^2)"
  double first_compute_microseconds = 0.0;
  double last_compute_microseconds = 0.0;
};

struct SweepCliffAnalysisResult {
  std::vector<SweepCliff> cliffs;
  std::vector<EmpiricalScalingFit> scaling_fits;
};

// Pure analyzer over normalized sweep points (used by unit tests & live sweeps).
SweepCliffAnalysisResult analyze_sweep_cliffs_and_scaling(
    const std::vector<SweepCliffPoint>& points);

// Convenience adapter from a live SweepMeasurement + optional numeric parameter values.
SweepCliffAnalysisResult analyze_sweep_measurement_cliffs(
    const SweepMeasurement& sweep_measurement,
    const std::vector<double>& point_parameter_values = {});

JsonValue build_sweep_cliff_analysis_record(const SweepCliffAnalysisResult& analysis);

} // namespace mlx_perf
