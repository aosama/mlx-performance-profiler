// Unit tests for speculative_plan_simulator (#77): analytic verification for
// p=0 (auto-park), p=1 (max depth), interior optimum, break-even monotonicity,
// sensitivity table, JSON/HTML export, and invalid-input rejection. No GPU.

#include "json_writer.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "report_speculative_plan_section.h"
#include "speculative_plan_record.h"
#include "speculative_plan_simulator.h"
#include "test_harness.h"

#include <filesystem>
#include <stdexcept>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_find_interior_optimum_break_even_and_sensitivity_ranking() {
  SpeculativeCostModelInput input;
  input.plain_decode_1_microseconds = 10'000.0;  // 100 tok/s plain
  // Verify stays nearly flat through M=4, then jumps sharply at M=5..6.
  input.verify_latency_by_rows_microseconds = {
      10'000.0, 10'500.0, 11'000.0, 11'800.0, 18'000.0, 26'000.0};
  input.draft_step_microseconds = 1'200.0;
  input.kept_row_sync_microseconds = 400.0;
  input.uniform_acceptance_probability = 0.78;

  const SpeculativePlanResult plan = simulate_speculative_plan(input);
  EXPECT_TRUE(!plan.should_auto_park);
  EXPECT_TRUE(plan.optimal_depth == 3);
  EXPECT_TRUE(plan.recommended_verify_width_cap == 4);
  EXPECT_TRUE(plan.speedup_vs_plain_decode > 1.5);
  EXPECT_TRUE(plan.break_even_acceptance_probability > 0.1 &&
              plan.break_even_acceptance_probability < 0.7);
  EXPECT_TRUE(plan.sensitivity_table.size() == 9);
  EXPECT_TRUE(plan.sensitivity_table.front().throughput_gain_tokens_per_second >=
              plan.sensitivity_table.back().throughput_gain_tokens_per_second);

  const JsonValue record = parse_json(write_json(build_speculative_plan_record(plan)));
  EXPECT_TRUE(record.at("kind").as_string() == "speculative_plan");
  EXPECT_TRUE(record.at("optimal_depth").as_number() == 3);
  EXPECT_TRUE(build_speculative_plan_report_document(plan, "Spec Plan").find("d* = 3") !=
              std::string::npos);
}

void should_verify_analytic_extremes_and_c_api_report() {
  SpeculativeCostModelInput zero_p;
  zero_p.plain_decode_1_microseconds = 10'000.0;
  zero_p.verify_latency_by_rows_microseconds = {10'000.0, 10'500.0, 11'000.0, 11'500.0};
  zero_p.draft_step_microseconds = 1'000.0;
  zero_p.kept_row_sync_microseconds = 200.0;
  zero_p.uniform_acceptance_probability = 0.0;
  const SpeculativePlanResult parked = simulate_speculative_plan(zero_p);
  EXPECT_TRUE(parked.should_auto_park);
  EXPECT_TRUE(parked.optimal_depth == 0);

  SpeculativeCostModelInput perfect_p = zero_p;
  perfect_p.uniform_acceptance_probability = 1.0;
  const SpeculativePlanResult full_depth = simulate_speculative_plan(perfect_p);
  EXPECT_TRUE(full_depth.optimal_depth == 3);
  EXPECT_NEAR(full_depth.depth_curve[3].expected_accepted_tokens, 4.0, 1e-9);

  // Higher draft cost must strictly raise break-even acceptance probability.
  SpeculativeCostModelInput slower_draft = zero_p;
  slower_draft.draft_step_microseconds = 3'500.0;
  const SpeculativePlanResult slower_plan = simulate_speculative_plan(slower_draft);
  EXPECT_TRUE(slower_plan.break_even_acceptance_probability >
              parked.break_even_acceptance_probability);

  const std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "mlx_perf_spec_plan_test";
  std::filesystem::create_directories(temp_dir);
  const double verify_curve[] = {10'000.0, 10'500.0, 11'000.0, 11'500.0};
  mlx_perf_speculative_plan_input c_input{};
  c_input.plain_decode_1_us = 10'000.0;
  c_input.verify_latency_by_rows_us = verify_curve;
  c_input.verify_latency_count = 4;
  c_input.draft_step_us = 1'000.0;
  c_input.kept_row_sync_us = 200.0;
  c_input.uniform_acceptance_probability = 0.85;
  mlx_perf_speculative_plan_summary c_summary{};
  EXPECT_TRUE(mlx_perf_simulate_speculative_plan_to_report(
                  &c_input, "Spec C API", temp_dir.string().c_str(), "spec_out", &c_summary) == 0);
  EXPECT_TRUE(c_summary.optimal_depth == 3);
  EXPECT_TRUE(std::filesystem::exists(temp_dir / "spec_out.json"));
  std::filesystem::remove_all(temp_dir);
}

// --- negative ---

void should_reject_invalid_probabilities_and_timings() {
  SpeculativeCostModelInput bad_prob;
  bad_prob.plain_decode_1_microseconds = 10'000.0;
  bad_prob.verify_latency_by_rows_microseconds = {10'000.0, 11'000.0};
  bad_prob.uniform_acceptance_probability = 1.2;
  bool threw_prob = false;
  try {
    (void)simulate_speculative_plan(bad_prob);
  } catch (const std::invalid_argument&) {
    threw_prob = true;
  }
  EXPECT_TRUE(threw_prob);

  SpeculativeCostModelInput bad_time = bad_prob;
  bad_time.uniform_acceptance_probability = 0.7;
  bad_time.plain_decode_1_microseconds = -5.0;
  bool threw_time = false;
  try {
    (void)simulate_speculative_plan(bad_time);
  } catch (const std::invalid_argument&) {
    threw_time = true;
  }
  EXPECT_TRUE(threw_time);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_find_interior_optimum_break_even_and_sensitivity_ranking),
      TEST_CASE(should_verify_analytic_extremes_and_c_api_report),
      TEST_CASE(should_reject_invalid_probabilities_and_timings),
  });
}
