// Unit and Metal GPU integration tests for Qwen3.5 whole-generation profiling
// through the procedure comparison (#95), on the tiny synthetic model.

#include "procedure_measurement.h"
#include "procedure_report_files.h"
#include "qwen35/qwen35_generation_job.h"
#include "test_harness.h"
#include "tiny_qwen35_model.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

using namespace mlx_perf::qwen35;
using namespace tiny_qwen35_model;

// --- positive ---

void should_compute_tokens_per_second_and_prefill_decode_split() {
  // 4 prompt tokens, 8 decode steps: 20 ms total median, 4 ms prefill, 8 × 2 ms = 16 ms decode.
  const std::vector<double> per_step_us = {1800.0, 2000.0, 2100.0, 1900.0,
                                           2000.0, 2200.0, 2000.0, 2000.0};
  const GenerationLoopSummary summary =
      compute_generation_summary(4, 8, 20'000.0, 4'000.0, per_step_us);
  EXPECT_TRUE(summary.prompt_token_count == 4);
  EXPECT_TRUE(summary.decode_step_count == 8);
  EXPECT_NEAR(summary.end_to_end_tokens_per_second, 400.0, 1e-6);
  EXPECT_NEAR(summary.decode_tokens_per_second, 500.0, 1e-6);
  EXPECT_NEAR(summary.prefill_share, 0.2, 1e-6);
  EXPECT_NEAR(summary.decode_share, 0.8, 1e-6);
  EXPECT_NEAR(summary.per_step_duration_summary.minimum, 1800.0, 1e-6);
  EXPECT_NEAR(summary.per_step_duration_summary.maximum, 2200.0, 1e-6);
}

void should_measure_whole_generation_through_procedure_comparison_on_tiny_model() {
  const Qwen35TextConfig config = make_tiny_config();
  const Qwen35Weights weights = make_tiny_weights(config);
  const GenerationLoopConfig loop_config{{1, 2, 3}, 4};

  Qwen35GenerationProcedure readback_job(weights, config, loop_config,
                                         DecodeReadbackMode::readback_every_step);
  Qwen35GenerationProcedure async_job(weights, config, loop_config,
                                      DecodeReadbackMode::async_no_readback);
  const auto paired_measurement = mlx_perf::measure_procedure_pair(
      {"readback_every_step", readback_job}, {"async_no_readback", async_job});
  const auto comparisons = mlx_perf::compare_procedure_pair(paired_measurement);

  EXPECT_TRUE(paired_measurement.baseline.rounds.size() ==
              static_cast<std::size_t>(mlx_perf::PROCEDURE_ROUND_COUNT));
  EXPECT_TRUE(paired_measurement.candidate.rounds.size() ==
              static_cast<std::size_t>(mlx_perf::PROCEDURE_ROUND_COUNT));
  for (const mlx_perf::ProcedureRun& round_run : paired_measurement.baseline.rounds) {
    EXPECT_TRUE(round_run.blocking_wait_count >= loop_config.decode_step_count);
    EXPECT_TRUE(round_run.duration_microseconds > 0.0);
  }
  const double baseline_median_waits = mlx_perf::summarize_samples(
      mlx_perf::collect_round_counts(paired_measurement.baseline,
                                     &mlx_perf::ProcedureRun::blocking_wait_count)).median;
  const double candidate_median_waits = mlx_perf::summarize_samples(
      mlx_perf::collect_round_counts(paired_measurement.candidate,
                                     &mlx_perf::ProcedureRun::blocking_wait_count)).median;
  EXPECT_TRUE(candidate_median_waits < baseline_median_waits);

  const GenerationPhaseSplit phase_split =
      measure_generation_phase_split(weights, config, loop_config);
  EXPECT_TRUE(phase_split.prefill_microseconds > 0.0);
  EXPECT_TRUE(phase_split.decode_total_microseconds > 0.0);
  EXPECT_TRUE(phase_split.per_step_decode_microseconds.size() ==
              static_cast<std::size_t>(loop_config.decode_step_count));

  EXPECT_TRUE(mlx_perf::write_procedure_report_files(
      {"Tiny Qwen3.5 generation loop", ".", "tiny_qwen35_generation_test"},
      paired_measurement, comparisons));
}

// --- edge / boundary ---

void should_handle_single_token_prompt_and_single_decode_step() {
  const Qwen35TextConfig config = make_tiny_config();
  const Qwen35Weights weights = make_tiny_weights(config);
  const GenerationPhaseSplit phase_split =
      measure_generation_phase_split(weights, config, {{7}, 1});
  EXPECT_TRUE(phase_split.prefill_microseconds > 0.0);
  EXPECT_TRUE(phase_split.per_step_decode_microseconds.size() == 1);
}

void should_return_zero_rates_without_nan_for_zero_durations() {
  const GenerationLoopSummary summary = compute_generation_summary(0, 0, 0.0, 0.0, {});
  EXPECT_TRUE(std::isfinite(summary.end_to_end_tokens_per_second));
  EXPECT_TRUE(std::isfinite(summary.decode_tokens_per_second));
  EXPECT_NEAR(summary.end_to_end_tokens_per_second, 0.0, 1e-9);
  EXPECT_NEAR(summary.prefill_share, 0.0, 1e-9);
  EXPECT_NEAR(summary.decode_share, 0.0, 1e-9);
}

// --- negative ---

void should_reject_empty_prompt_or_non_positive_decode_steps() {
  const Qwen35TextConfig config = make_tiny_config();
  const Qwen35Weights weights = make_tiny_weights(config);
  int rejected_count = 0;
  try {
    Qwen35GenerationProcedure empty_prompt(weights, config, {{}, 4},
                                           DecodeReadbackMode::readback_every_step);
  } catch (const std::invalid_argument&) {
    ++rejected_count;
  }
  try {
    Qwen35GenerationProcedure zero_steps(weights, config, {{1}, 0},
                                         DecodeReadbackMode::async_no_readback);
  } catch (const std::invalid_argument&) {
    ++rejected_count;
  }
  try {
    measure_generation_phase_split(weights, config, {{1}, -2});
  } catch (const std::invalid_argument&) {
    ++rejected_count;
  }
  EXPECT_TRUE(rejected_count == 3);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_compute_tokens_per_second_and_prefill_decode_split),
      TEST_CASE(should_measure_whole_generation_through_procedure_comparison_on_tiny_model),
      TEST_CASE(should_handle_single_token_prompt_and_single_decode_step),
      TEST_CASE(should_return_zero_rates_without_nan_for_zero_durations),
      TEST_CASE(should_reject_empty_prompt_or_non_positive_decode_steps),
  });
}
