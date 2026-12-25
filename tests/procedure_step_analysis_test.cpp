// Unit tests for procedure_step_analysis (#129): Step-0 vs steady-state
// separation, alternating & periodic sawtooth oscillation detection, and
// permanent mid-run regime-cliff detection. Pure: no GPU, no files.

#include "procedure_step_analysis.h"
#include "test_harness.h"

#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

ProcedureStepSample make_step(int step_index,
                              double duration_us,
                              int launches = 10,
                              int waits = 1,
                              std::uint64_t active_bytes = 64ULL << 20) {
  return ProcedureStepSample{
      step_index, "step_" + std::to_string(step_index), duration_us,
      1,          launches,                             waits,
      10.0,       active_bytes,                         16ULL << 20};
}

// --- positive ---

void should_separate_step_zero_handoff_spike_from_steady_state_median_and_iqr() {
  const std::vector<ProcedureStepSample> steps = {
      make_step(0, 950.0, 42, 3, 128ULL << 20),
      make_step(1, 118.0, 10, 1, 64ULL << 20),
      make_step(2, 120.0, 10, 1, 64ULL << 20),
      make_step(3, 122.0, 10, 1, 64ULL << 20),
      make_step(4, 120.0, 10, 1, 64ULL << 20),
      make_step(5, 119.0, 10, 1, 64ULL << 20),
  };
  const ProcedureStepAnalysis analysis = analyze_procedure_steps(steps);
  EXPECT_TRUE(analysis.step_count == 6);
  EXPECT_TRUE(analysis.has_steady_state_split);
  EXPECT_TRUE(analysis.has_step_zero_spike);
  EXPECT_TRUE(analysis.step_zero_duration_microseconds == 950.0);
  EXPECT_TRUE(analysis.steady_state_median_duration_microseconds == 120.0);
  EXPECT_TRUE(analysis.steady_state_iqr_duration_microseconds <= 4.0);
  EXPECT_TRUE(analysis.step_zero_to_steady_duration_ratio > 7.5);
  EXPECT_TRUE(!analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(analysis.regime_cliff_step_index == -1);
}

void should_detect_alternating_sawtooth_ping_pong_oscillation() {
  // Simulates cache trim/grow ping-pong lacking a hysteresis band: alternating
  // fast/slow durations and low/high kernel launches on consecutive steps.
  std::vector<ProcedureStepSample> steps{make_step(0, 300.0, 20)};
  for (int idx = 1; idx <= 8; ++idx) {
    const bool is_trim_grow_step = (idx % 2) == 1;
    steps.push_back(make_step(idx, is_trim_grow_step ? 260.0 : 120.0,
                              is_trim_grow_step ? 28 : 10));
  }
  const ProcedureStepAnalysis analysis = analyze_procedure_steps(steps);
  EXPECT_TRUE(analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(analysis.oscillating_metric == "duration_us");
  EXPECT_TRUE(analysis.lag1_autocorrelation <= -0.7);
  EXPECT_TRUE(analysis.recommendation.find("hysteresis") != std::string::npos);
}

void should_detect_periodic_multi_step_sawtooth_launch_and_memory_spikes() {
  // Duration stays smooth, while active memory / launch count spikes every 3rd
  // step and drops back (periodic resize/eviction thrashing).
  std::vector<ProcedureStepSample> steps{make_step(0, 120.0, 10, 1, 64ULL << 20)};
  const int periodic_launches[9] = {10, 10, 24, 10, 10, 24, 10, 10, 24};
  for (int idx = 0; idx < 9; ++idx) {
    steps.push_back(make_step(idx + 1, 120.0, periodic_launches[idx], 1, 64ULL << 20));
  }
  const ProcedureStepAnalysis analysis = analyze_procedure_steps(steps);
  EXPECT_TRUE(analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(analysis.oscillating_metric == "kernel_launch_count");
}

void should_detect_permanent_mid_run_regime_cliff_step_index() {
  // Crossing a context capacity threshold at step 5 permanently doubles step latency.
  std::vector<ProcedureStepSample> steps{
      make_step(0, 400.0),
      make_step(1, 100.0),
      make_step(2, 102.0),
      make_step(3, 99.0),
      make_step(4, 101.0),
      make_step(5, 235.0),
      make_step(6, 240.0),
      make_step(7, 238.0),
      make_step(8, 242.0),
  };
  const ProcedureStepAnalysis analysis = analyze_procedure_steps(steps);
  EXPECT_TRUE(!analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(analysis.regime_cliff_step_index == 5);
  EXPECT_TRUE(analysis.regime_cliff_ratio > 2.3);
}

// --- edge / boundary ---

void should_enforce_four_step_boundary_for_steady_state_split_and_empty_series() {
  const ProcedureStepAnalysis empty_analysis = analyze_procedure_steps({});
  EXPECT_TRUE(empty_analysis.step_count == 0);
  EXPECT_TRUE(!empty_analysis.has_steady_state_split);
  EXPECT_TRUE(!empty_analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(empty_analysis.regime_cliff_step_index == -1);

  const ProcedureStepAnalysis three_steps = analyze_procedure_steps(
      {make_step(0, 300.0), make_step(1, 100.0), make_step(2, 102.0)});
  EXPECT_TRUE(three_steps.step_count == 3);
  EXPECT_TRUE(!three_steps.has_steady_state_split);

  const ProcedureStepAnalysis four_steps = analyze_procedure_steps(
      {make_step(0, 300.0), make_step(1, 100.0), make_step(2, 102.0), make_step(3, 101.0)});
  EXPECT_TRUE(four_steps.step_count == 4);
  EXPECT_TRUE(four_steps.has_steady_state_split);
  EXPECT_TRUE(four_steps.has_step_zero_spike);
}

// --- negative ---

void should_not_flag_monotonic_kv_growth_as_sawtooth_or_single_outlier_as_cliff() {
  // 1. Steady per-step monotonic active-memory growth (+4 MiB/step) has zero
  // negative drops and must NOT be called sawtooth oscillation.
  std::vector<ProcedureStepSample> monotonic_kv_steps;
  for (int idx = 0; idx < 10; ++idx) {
    monotonic_kv_steps.push_back(
        make_step(idx, 110.0, 12, 1, (64ULL + static_cast<std::uint64_t>(idx) * 4ULL) << 20));
  }
  const ProcedureStepAnalysis kv_analysis = analyze_procedure_steps(monotonic_kv_steps);
  EXPECT_TRUE(!kv_analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(kv_analysis.regime_cliff_step_index == -1);

  // 2. A single 1-step OS scheduling hiccup at step 5 returning to 100 µs on
  // steps 6..8 is NOT a permanent regime shift.
  const std::vector<ProcedureStepSample> hiccup_steps = {
      make_step(0, 100.0), make_step(1, 100.0), make_step(2, 101.0),
      make_step(3, 99.0),  make_step(4, 100.0), make_step(5, 320.0),
      make_step(6, 100.0), make_step(7, 101.0), make_step(8, 99.0),
  };
  const ProcedureStepAnalysis hiccup_analysis = analyze_procedure_steps(hiccup_steps);
  EXPECT_TRUE(!hiccup_analysis.has_sawtooth_oscillation);
  EXPECT_TRUE(hiccup_analysis.regime_cliff_step_index == -1);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_separate_step_zero_handoff_spike_from_steady_state_median_and_iqr),
      TEST_CASE(should_detect_alternating_sawtooth_ping_pong_oscillation),
      TEST_CASE(should_detect_periodic_multi_step_sawtooth_launch_and_memory_spikes),
      TEST_CASE(should_detect_permanent_mid_run_regime_cliff_step_index),
      TEST_CASE(should_enforce_four_step_boundary_for_steady_state_split_and_empty_series),
      TEST_CASE(should_not_flag_monotonic_kv_growth_as_sawtooth_or_single_outlier_as_cliff),
  });
}
