// Unit tests for merge_faster_of_two: the pure merge of the two calibrations a
// measurement session brackets its passes with. No GPU.

#include "machine_ceilings.h"
#include "test_harness.h"

#include <limits>

namespace {

using namespace mlx_perf;

// A bracket: both metrics measured, with the faster multiply's dtype.
MachineCeilings measured(double memory_bytes_per_second, double arithmetic_operations_per_second,
                         const char* dtype) {
  MachineCeilings machine_ceilings;
  machine_ceilings.is_measured = true;
  machine_ceilings.memory_read_bytes_per_second = memory_bytes_per_second;
  machine_ceilings.arithmetic_operations_per_second = arithmetic_operations_per_second;
  machine_ceilings.arithmetic_dtype = dtype;
  return machine_ceilings;
}

// A bracket where neither metric measured: the GPU gave no window.
MachineCeilings unmeasured() {
  return MachineCeilings{};
}

// --- positive ---

void should_keep_the_faster_of_each_ceiling_independently() {
  const MachineCeilings merged = merge_faster_of_two(measured(200e9, 20e12, "float16"),
                                                     measured(240e9, 25e12, "bfloat16"));
  EXPECT_TRUE(merged.is_measured);
  EXPECT_TRUE(merged.memory_read_bytes_per_second == 240e9);
  EXPECT_TRUE(merged.arithmetic_operations_per_second == 25e12);
  EXPECT_TRUE(merged.arithmetic_dtype == "bfloat16");
}

void should_record_the_spread_and_not_mark_the_machine_busy_when_close() {
  const MachineCeilings merged = merge_faster_of_two(measured(240e9, 25e12, "bfloat16"),
                                                     measured(241e9, 25.1e12, "bfloat16"));
  EXPECT_TRUE(merged.calibration_spread.is_recorded);
  EXPECT_TRUE(!merged.calibration_spread.was_busy);
  EXPECT_TRUE(merged.calibration_spread.memory_before_bytes_per_second == 240e9);
  EXPECT_TRUE(merged.calibration_spread.memory_after_bytes_per_second == 241e9);
  EXPECT_TRUE(merged.calibration_spread.memory_spread_ratio > 1.0);
  EXPECT_TRUE(merged.calibration_spread.memory_spread_ratio < 1.10);
}

void should_mark_the_machine_busy_when_the_memory_spread_exceeds_the_margin() {
  const MachineCeilings merged = merge_faster_of_two(measured(196e9, 25e12, "bfloat16"),
                                                     measured(242e9, 25e12, "bfloat16"));
  EXPECT_TRUE(merged.calibration_spread.is_recorded);
  EXPECT_TRUE(merged.calibration_spread.was_busy);
  EXPECT_NEAR(merged.calibration_spread.memory_spread_ratio, 242.0 / 196.0, 1e-12);
  EXPECT_NEAR(merged.calibration_spread.arithmetic_spread_ratio, 1.0, 1e-12);
}

void should_mark_the_machine_busy_when_the_arithmetic_spread_exceeds_the_margin() {
  const MachineCeilings merged = merge_faster_of_two(measured(240e9, 20e12, "float16"),
                                                     measured(240e9, 25e12, "bfloat16"));
  EXPECT_TRUE(merged.calibration_spread.is_recorded);
  EXPECT_TRUE(merged.calibration_spread.was_busy);
  EXPECT_NEAR(merged.calibration_spread.arithmetic_spread_ratio, 25.0 / 20.0, 1e-12);
}

void should_pick_the_dtype_of_the_faster_arithmetic() {
  const MachineCeilings merged = merge_faster_of_two(measured(240e9, 25e12, "float16"),
                                                     measured(241e9, 20e12, "bfloat16"));
  EXPECT_TRUE(merged.arithmetic_operations_per_second == 25e12);
  EXPECT_TRUE(merged.arithmetic_dtype == "float16");
}

// --- edge / boundary ---

void should_not_mark_the_machine_busy_at_exactly_the_margin() {
  const MachineCeilings merged = merge_faster_of_two(measured(100e9, 100e12, "float16"),
                                                     measured(110e9, 100e12, "float16"));
  EXPECT_TRUE(merged.calibration_spread.is_recorded);
  EXPECT_TRUE(!merged.calibration_spread.was_busy);
  EXPECT_NEAR(merged.calibration_spread.memory_spread_ratio, 1.10, 1e-12);
}

void should_mark_the_machine_busy_just_over_the_margin() {
  const MachineCeilings merged = merge_faster_of_two(measured(100e9, 100e12, "float16"),
                                                     measured(111e9, 100e12, "float16"));
  EXPECT_TRUE(merged.calibration_spread.was_busy);
}

void should_break_a_tie_to_the_before_bracket() {
  const MachineCeilings merged = merge_faster_of_two(measured(240e9, 25e12, "float16"),
                                                     measured(240e9, 25e12, "bfloat16"));
  EXPECT_TRUE(merged.arithmetic_dtype == "float16");
}

// --- negative ---

void should_fall_back_to_the_measured_bracket_when_before_is_unmeasured() {
  const MachineCeilings merged = merge_faster_of_two(unmeasured(),
                                                     measured(240e9, 25e12, "bfloat16"));
  EXPECT_TRUE(merged.is_measured);
  EXPECT_TRUE(merged.memory_read_bytes_per_second == 240e9);
  EXPECT_TRUE(merged.arithmetic_operations_per_second == 25e12);
  EXPECT_TRUE(merged.arithmetic_dtype == "bfloat16");
  EXPECT_TRUE(!merged.calibration_spread.is_recorded);
}

void should_fall_back_to_the_measured_bracket_when_after_is_unmeasured() {
  const MachineCeilings merged = merge_faster_of_two(measured(240e9, 25e12, "float16"),
                                                     unmeasured());
  EXPECT_TRUE(merged.is_measured);
  EXPECT_TRUE(merged.memory_read_bytes_per_second == 240e9);
  EXPECT_TRUE(merged.arithmetic_operations_per_second == 25e12);
  EXPECT_TRUE(merged.arithmetic_dtype == "float16");
  EXPECT_TRUE(!merged.calibration_spread.is_recorded);
}

void should_combine_partial_brackets_without_recording_spread() {
  MachineCeilings memory_only;
  memory_only.memory_read_bytes_per_second = 240e9;
  MachineCeilings arithmetic_only;
  arithmetic_only.arithmetic_operations_per_second = 25e12;
  arithmetic_only.arithmetic_dtype = "bfloat16";
  const MachineCeilings merged = merge_faster_of_two(memory_only, arithmetic_only);
  EXPECT_TRUE(merged.is_measured);
  EXPECT_TRUE(merged.memory_read_bytes_per_second == 240e9);
  EXPECT_TRUE(merged.arithmetic_operations_per_second == 25e12);
  EXPECT_TRUE(merged.arithmetic_dtype == "bfloat16");
  EXPECT_TRUE(!merged.calibration_spread.is_recorded);
}

void should_reject_non_finite_and_negative_readings_and_not_record_spread() {
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  const double positive_infinity = std::numeric_limits<double>::infinity();
  const MachineCeilings merged_with_nan = merge_faster_of_two(
      measured(quiet_nan, 25e12, "float16"), measured(240e9, 25e12, "bfloat16"));
  EXPECT_TRUE(merged_with_nan.is_measured);
  EXPECT_TRUE(merged_with_nan.memory_read_bytes_per_second == 240e9);
  EXPECT_TRUE(!merged_with_nan.calibration_spread.is_recorded);

  const MachineCeilings merged_both_invalid = merge_faster_of_two(
      measured(-10.0, positive_infinity, "float16"), measured(quiet_nan, 0.0, "bfloat16"));
  EXPECT_TRUE(!merged_both_invalid.is_measured);
  EXPECT_TRUE(merged_both_invalid.memory_read_bytes_per_second == 0.0);
  EXPECT_TRUE(merged_both_invalid.arithmetic_operations_per_second == 0.0);
  EXPECT_TRUE(merged_both_invalid.arithmetic_dtype.empty());
  EXPECT_TRUE(!merged_both_invalid.calibration_spread.is_recorded);
}

void should_be_unmeasured_when_both_brackets_are_unmeasured() {
  const MachineCeilings merged = merge_faster_of_two(unmeasured(), unmeasured());
  EXPECT_TRUE(!merged.is_measured);
  EXPECT_TRUE(!merged.calibration_spread.is_recorded);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_keep_the_faster_of_each_ceiling_independently),
      TEST_CASE(should_record_the_spread_and_not_mark_the_machine_busy_when_close),
      TEST_CASE(should_mark_the_machine_busy_when_the_memory_spread_exceeds_the_margin),
      TEST_CASE(should_mark_the_machine_busy_when_the_arithmetic_spread_exceeds_the_margin),
      TEST_CASE(should_pick_the_dtype_of_the_faster_arithmetic),
      TEST_CASE(should_not_mark_the_machine_busy_at_exactly_the_margin),
      TEST_CASE(should_mark_the_machine_busy_just_over_the_margin),
      TEST_CASE(should_break_a_tie_to_the_before_bracket),
      TEST_CASE(should_fall_back_to_the_measured_bracket_when_before_is_unmeasured),
      TEST_CASE(should_fall_back_to_the_measured_bracket_when_after_is_unmeasured),
      TEST_CASE(should_combine_partial_brackets_without_recording_spread),
      TEST_CASE(should_reject_non_finite_and_negative_readings_and_not_record_spread),
      TEST_CASE(should_be_unmeasured_when_both_brackets_are_unmeasured),
  });
}
