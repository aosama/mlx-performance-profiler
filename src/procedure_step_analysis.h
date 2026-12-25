#pragma once

// Procedure step time-series analysis (#129): one concern only — separate
// Step-0 warmup/handoff transients from steady-state step distributions and
// detect sawtooth hysteresis oscillations or permanent step-function cliffs.
// Pure: no GPU, no files.

#include <cstdint>
#include <string>
#include <vector>

namespace mlx_perf {

struct ProcedureStepSample {
  int step_index = 0;
  std::string step_label;
  double duration_microseconds = 0.0;
  int command_buffer_count = 0;
  int kernel_launch_count = 0;
  int blocking_wait_count = 0;
  double blocking_wait_microseconds = 0.0;
  std::uint64_t mlx_active_bytes = 0;
  std::uint64_t mlx_cache_bytes = 0;
};

struct ProcedureStepAnalysis {
  int step_count = 0;
  // Populated when step_count >= 4 so steady-state [1..S-1] has >= 3 samples.
  bool has_steady_state_split = false;
  bool has_step_zero_spike = false;
  double step_zero_duration_microseconds = 0.0;
  int step_zero_kernel_launch_count = 0;
  int step_zero_blocking_wait_count = 0;
  std::uint64_t step_zero_mlx_active_bytes = 0;
  double steady_state_median_duration_microseconds = 0.0;
  double steady_state_iqr_duration_microseconds = 0.0;
  double step_zero_to_steady_duration_ratio = 0.0;
  double steady_state_median_kernel_launch_count = 0.0;
  double steady_state_median_blocking_wait_count = 0.0;
  std::uint64_t steady_state_median_mlx_active_bytes = 0;

  // Alternating or periodic trim/grow oscillation across steady-state steps.
  bool has_sawtooth_oscillation = false;
  std::string oscillating_metric;
  bool has_lag1_autocorrelation = false;
  double lag1_autocorrelation = 0.0;

  // Permanent mid-run regime shift at step index k >= 2 (-1 when none).
  int regime_cliff_step_index = -1;
  double regime_cliff_ratio = 0.0;

  std::string summary;
  std::string recommendation;
};

ProcedureStepAnalysis analyze_procedure_steps(const std::vector<ProcedureStepSample>& steps);

} // namespace mlx_perf
