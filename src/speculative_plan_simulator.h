#pragma once

// Cost-based speculative decoding plan simulator (#77): pure analytical model
// that evaluates candidate draft depths d = 0..D_max, finds optimal depth d*,
// solves exact auto-parking break-even acceptance probability p_break_even,
// recommends verification-width cap, and ranks component what-if sensitivity.
// 100% pure C++ — zero GPU dependency.

#include <string>
#include <vector>

namespace mlx_perf {

struct SpeculativeCostModelInput {
  double plain_decode_1_microseconds = 0.0;
  // Indexed by verify width M = 1..D_max + 1 (verify_latency_by_rows_us[0] is M=1,
  // verify_latency_by_rows_us[d] is M = d + 1).
  std::vector<double> verify_latency_by_rows_microseconds;
  double draft_step_microseconds = 0.0;
  double kept_row_sync_microseconds = 0.0;
  // Conditional acceptance probabilities p[0..D_max-1] in [0, 1].
  // If empty, `uniform_acceptance_probability` is broadcast across 0..D_max-1.
  std::vector<double> conditional_acceptance_probs;
  double uniform_acceptance_probability = 0.7;
};

struct SpeculativeDepthEvaluation {
  int draft_depth = 0;
  int verify_width = 1;
  double expected_accepted_tokens = 1.0;
  double round_latency_microseconds = 0.0;
  double tokens_per_second = 0.0;
  double speedup_vs_plain_decode = 1.0;
};

struct SpeculativeSensitivityEntry {
  std::string component_name;  // "draft_step", "verify_latency", "kept_row_sync"
  double reduction_fraction = 0.0;  // 0.10, 0.25, 0.50
  int optimal_depth = 0;
  double optimal_tokens_per_second = 0.0;
  double throughput_gain_tokens_per_second = 0.0;
  double throughput_gain_per_ms_saved = 0.0;
};

struct SpeculativePlanResult {
  double plain_decode_tokens_per_second = 0.0;
  int optimal_depth = 0;
  int recommended_verify_width_cap = 1;
  double optimal_tokens_per_second = 0.0;
  double speedup_vs_plain_decode = 1.0;
  bool should_auto_park = false;
  // Exact uniform acceptance probability below which speculative decoding loses to plain decode.
  double break_even_acceptance_probability = 1.0;
  std::vector<SpeculativeDepthEvaluation> depth_curve;
  std::vector<SpeculativeSensitivityEntry> sensitivity_table;
};

// Evaluates the speculative decoding plan.
// Throws std::invalid_argument on non-positive timings, empty verify curve, or
// probabilities outside [0.0, 1.0].
SpeculativePlanResult simulate_speculative_plan(const SpeculativeCostModelInput& input);

} // namespace mlx_perf
