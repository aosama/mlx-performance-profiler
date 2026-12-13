// Unit tests for progress_reporter's ETA estimate and sub-second progress
// suppression (#99).

#include "captured_console.h"
#include "progress_reporter.h"
#include "test_harness.h"

#include <string>

namespace {

using captured_console::CapturedConsole;
using mlx_perf::DEFAULT_MIN_FINISH_DURATION_SECONDS;
using mlx_perf::DEFAULT_REPORT_INTERVAL_SECONDS;
using mlx_perf::ProgressReporter;
using mlx_perf::estimate_remaining_seconds;
using mlx_perf::should_print_finish_line;

constexpr double EXACT_SECONDS = 1e-9;

// --- positive ---

void should_extrapolate_remaining_time_from_observed_rate() {
  // 10 s for 25 of 100 units → 0.4 s per unit → 75 units left = 30 s.
  EXPECT_NEAR(estimate_remaining_seconds(10.0, 25, 100), 30.0, EXACT_SECONDS);
}

void should_print_finish_line_when_phase_reaches_duration_threshold() {
  EXPECT_TRUE(should_print_finish_line(1.5, false, DEFAULT_MIN_FINISH_DURATION_SECONDS));
}

void should_close_out_with_finish_line_after_periodic_update() {
  EXPECT_TRUE(should_print_finish_line(0.05, true, DEFAULT_MIN_FINISH_DURATION_SECONDS));

  CapturedConsole captured_console("progress_reporter_after_update");
  ProgressReporter progress("long phase", 2, 0.0, DEFAULT_MIN_FINISH_DURATION_SECONDS);
  progress.update(1);
  progress.finish(2);
  const std::string captured_stdout = captured_console.stdout_text();
  EXPECT_TRUE(captured_stdout.find("long phase: 1/2 (50%)") != std::string::npos);
  EXPECT_TRUE(captured_stdout.find("long phase: 2/2 (100%)") != std::string::npos);
}

// --- edge / boundary ---

void should_report_zero_eta_before_any_unit_completes() {
  EXPECT_NEAR(estimate_remaining_seconds(3.0, 0, 100), 0.0, EXACT_SECONDS);
}

void should_report_zero_eta_when_all_units_complete() {
  EXPECT_NEAR(estimate_remaining_seconds(3.0, 100, 100), 0.0, EXACT_SECONDS);
}

void should_report_zero_eta_for_empty_workload() {
  EXPECT_NEAR(estimate_remaining_seconds(0.0, 0, 0), 0.0, EXACT_SECONDS);
}

void should_respect_exact_duration_threshold_boundary() {
  EXPECT_TRUE(!should_print_finish_line(0.999, false, 1.0));
  EXPECT_TRUE(should_print_finish_line(1.0, false, 1.0));
}

void should_print_finish_line_when_suppression_threshold_is_zero() {
  EXPECT_TRUE(should_print_finish_line(0.0, false, 0.0));

  CapturedConsole captured_console("progress_reporter_zero_threshold");
  ProgressReporter progress("forced phase", 1, DEFAULT_REPORT_INTERVAL_SECONDS, 0.0);
  progress.finish(1);
  const std::string captured_stdout = captured_console.stdout_text();
  EXPECT_TRUE(captured_stdout.find("forced phase: 1/1 (100%)") != std::string::npos);
}

void should_not_duplicate_completion_line_already_printed_by_update() {
  CapturedConsole captured_console("progress_reporter_no_duplicate_finish");
  ProgressReporter progress("final unit", 2, 0.0, DEFAULT_MIN_FINISH_DURATION_SECONDS);
  progress.update(2);
  progress.finish(2);
  const std::string captured_stdout = captured_console.stdout_text();
  const std::size_t first_match = captured_stdout.find("final unit: 2/2 (100%)");
  EXPECT_TRUE(first_match != std::string::npos);
  EXPECT_TRUE(captured_stdout.find("final unit: 2/2 (100%)", first_match + 1) == std::string::npos);
}

// --- negative ---

void should_never_report_negative_eta_when_completed_exceeds_total() {
  EXPECT_NEAR(estimate_remaining_seconds(5.0, 120, 100), 0.0, EXACT_SECONDS);
}

void should_never_report_negative_eta_for_negative_completed_count() {
  EXPECT_NEAR(estimate_remaining_seconds(5.0, -3, 100), 0.0, EXACT_SECONDS);
}

void should_suppress_sub_second_finish_line_when_no_update_was_printed() {
  EXPECT_TRUE(!should_print_finish_line(0.0, false, DEFAULT_MIN_FINISH_DURATION_SECONDS));
  EXPECT_TRUE(!should_print_finish_line(-0.5, false, DEFAULT_MIN_FINISH_DURATION_SECONDS));

  CapturedConsole captured_console("progress_reporter_sub_second");
  ProgressReporter progress("trivial stage", 1);
  progress.update(1);
  progress.finish(1);
  EXPECT_TRUE(captured_console.stdout_text().empty());
}

void should_disable_suppression_when_threshold_is_negative() {
  EXPECT_TRUE(should_print_finish_line(0.0, false, -1.0));
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_extrapolate_remaining_time_from_observed_rate),
      TEST_CASE(should_print_finish_line_when_phase_reaches_duration_threshold),
      TEST_CASE(should_close_out_with_finish_line_after_periodic_update),
      TEST_CASE(should_report_zero_eta_before_any_unit_completes),
      TEST_CASE(should_report_zero_eta_when_all_units_complete),
      TEST_CASE(should_report_zero_eta_for_empty_workload),
      TEST_CASE(should_respect_exact_duration_threshold_boundary),
      TEST_CASE(should_print_finish_line_when_suppression_threshold_is_zero),
      TEST_CASE(should_not_duplicate_completion_line_already_printed_by_update),
      TEST_CASE(should_never_report_negative_eta_when_completed_exceeds_total),
      TEST_CASE(should_never_report_negative_eta_for_negative_completed_count),
      TEST_CASE(should_suppress_sub_second_finish_line_when_no_update_was_printed),
      TEST_CASE(should_disable_suppression_when_threshold_is_negative),
  });
}
