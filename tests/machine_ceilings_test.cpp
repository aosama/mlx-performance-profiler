// Integration tests for machine_ceilings: the reading and arithmetic
// ceilings measured on this machine's GPU with MLX's own kernels.

#include "machine_ceilings.h"
#include "test_harness.h"

#include "mlx/memory.h"

namespace {

using namespace mlx_perf;

// Wide bounds on purpose: they hold from the smallest Apple GPU to a large
// NVIDIA one, and still catch a unit slip (bits for bytes, microseconds for
// seconds), which lands orders of magnitude outside.
constexpr double LOWEST_PLAUSIBLE_READING_BYTES_PER_SECOND = 10e9;
constexpr double HIGHEST_PLAUSIBLE_READING_BYTES_PER_SECOND = 10e12;
constexpr double LOWEST_PLAUSIBLE_OPERATIONS_PER_SECOND = 100e9;
constexpr double HIGHEST_PLAUSIBLE_OPERATIONS_PER_SECOND = 10e15;

// --- positive ---

void should_measure_both_ceilings_on_this_gpu() {
  const MachineCeilings machine_ceilings = measure_machine_ceilings("before passes");
  EXPECT_TRUE(machine_ceilings.is_measured);
  EXPECT_TRUE(machine_ceilings.arithmetic_dtype == "float16" ||
              machine_ceilings.arithmetic_dtype == "bfloat16");
  EXPECT_TRUE(!machine_ceilings.calibration_spread.is_recorded);
}

// --- edge / boundary ---

void should_land_within_physically_plausible_bounds_and_merge_two_brackets() {
  const MachineCeilings before_ceilings = measure_machine_ceilings("before passes");
  const MachineCeilings after_ceilings = measure_machine_ceilings("after passes");
  const MachineCeilings merged_ceilings = merge_faster_of_two(before_ceilings, after_ceilings);
  EXPECT_TRUE(merged_ceilings.is_measured);
  EXPECT_TRUE(merged_ceilings.memory_read_bytes_per_second > LOWEST_PLAUSIBLE_READING_BYTES_PER_SECOND);
  EXPECT_TRUE(merged_ceilings.memory_read_bytes_per_second < HIGHEST_PLAUSIBLE_READING_BYTES_PER_SECOND);
  EXPECT_TRUE(merged_ceilings.arithmetic_operations_per_second > LOWEST_PLAUSIBLE_OPERATIONS_PER_SECOND);
  EXPECT_TRUE(merged_ceilings.arithmetic_operations_per_second < HIGHEST_PLAUSIBLE_OPERATIONS_PER_SECOND);
  EXPECT_TRUE(merged_ceilings.calibration_spread.is_recorded);
  EXPECT_TRUE(merged_ceilings.calibration_spread.memory_spread_ratio >= 1.0);
  EXPECT_TRUE(merged_ceilings.calibration_spread.arithmetic_spread_ratio >= 1.0);
}

// --- negative ---

void should_leave_no_calibration_memory_in_mlx_pool() {
  measure_machine_ceilings("pool check");
  EXPECT_TRUE(mlx::core::get_cache_memory() < 64 * 1024 * 1024);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_measure_both_ceilings_on_this_gpu),
      TEST_CASE(should_land_within_physically_plausible_bounds_and_merge_two_brackets),
      TEST_CASE(should_leave_no_calibration_memory_in_mlx_pool),
  });
}
