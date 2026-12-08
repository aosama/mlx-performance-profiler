// Unit tests for advisor_foundations: operator semantics, unknown-statistics
// discipline, measured 0 µs GPU cost grounding, and physical SRAM residency
// demand. Pure, no GPU.

#include "advisor_fixture.h"
#include "advisor_foundations.h"
#include "plan_advisor.h"
#include "test_harness.h"
#include "timed_unit_work.h"

namespace {

using namespace mlx_perf;

// --- positive ---

void should_keep_measured_zero_gpu_compute_instead_of_serial_sync_overhead() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"AA", "CustomKernel", {1, 256}, "[1, 256]", "uint32",
            1'024, 0, {}, 0.0, 1.0, 715.9, 2'048, 1'024, false, 0.0, 1, true,
            "custom_kernel_tile_list"});
  advisor_fixture::finalize_run(run, 16);

  NodeCostSource cost_source = NodeCostSource::unmeasured;
  const double resolved_us = resolve_authoritative_node_cost(
      run.gpu_timeline, 0, &run.serial_telemetry.attributed_nodes[0], cost_source);
  EXPECT_TRUE(cost_source == NodeCostSource::measured_gpu_timeline);
  EXPECT_NEAR(resolved_us, 0.0, 1e-9);
}

void should_mark_undeclared_custom_kernel_as_arithmetic_unknown() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"T", "CustomKernel", {2048, 512}, "[2048, 512]", "bfloat16",
            2ULL * 2048 * 512, 0, {}, 4000.0, 2.0, 5000.0,
            128ULL * 1024 * 1024, 2ULL * 2048 * 512, false, 0.0, 6144, true,
            "custom_kernel_sorted_expert_gemm"});
  advisor_fixture::finalize_run(run, 16);

  const WorkJudgement judgement =
      judge_node(run.gpu_timeline, 0, run.serial_telemetry, run.machine_ceilings);
  const WorkStatisticsStatus status =
      classify_work_statistics_status(run.gpu_timeline.nodes[0].node, judgement);
  EXPECT_TRUE(status == WorkStatisticsStatus::arithmetic_unknown);
}

void should_allow_sram_cliff_only_when_grid_exceeds_resident_capacity() {
  GpuDeviceFacts device{"Apple GPU", 16, 32768};
  KernelDispatch overloaded_dispatch;
  overloaded_dispatch.grid = {64, 1, 1};
  overloaded_dispatch.threads_per_threadgroup = {128, 1, 1};
  overloaded_dispatch.threadgroup_memory_bytes = 24576;
  const OccupancyBounds overloaded_bounds = estimate_occupancy_bounds(overloaded_dispatch, device);
  EXPECT_TRUE(overloaded_bounds.is_sram_occupancy_limited);
  EXPECT_TRUE(can_dispatch_benefit_from_higher_sram_residency(
      overloaded_dispatch, overloaded_bounds, 16));
}

// --- edge / boundary ---

void should_use_serial_fallback_for_per_stage_runs_only() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16",
            131'072, 0, {}, 0.0, 0.0, 320.0});
  run.gpu_timeline.granularity = TimelineGranularity::per_stage;
  run.gpu_timeline.nodes[0].breakdown.is_compute_measured = false;
  advisor_fixture::finalize_run(run, 16);

  NodeCostSource cost_source = NodeCostSource::unmeasured;
  const double resolved_us = resolve_authoritative_node_cost(
      run.gpu_timeline, 0, &run.serial_telemetry.attributed_nodes[0], cost_source);
  EXPECT_TRUE(cost_source == NodeCostSource::serial_fallback);
  EXPECT_NEAR(resolved_us, 320.0, 1e-9);
}

// --- negative ---

void should_reject_sram_cliff_for_16_kib_or_underfilled_grid() {
  GpuDeviceFacts device{"Apple GPU", 16, 32768};

  // 16 KiB on 32 KiB GPU already fits 2 TGs/core: not a 1-TG/core cliff.
  KernelDispatch two_wave_dispatch;
  two_wave_dispatch.grid = {256, 1, 1};
  two_wave_dispatch.threads_per_threadgroup = {128, 1, 1};
  two_wave_dispatch.threadgroup_memory_bytes = 16384;
  const OccupancyBounds two_wave_bounds = estimate_occupancy_bounds(two_wave_dispatch, device);
  EXPECT_TRUE(!two_wave_bounds.is_sram_occupancy_limited);
  EXPECT_TRUE(!can_dispatch_benefit_from_higher_sram_residency(
      two_wave_dispatch, two_wave_bounds, 16));

  // 24 KiB SRAM but only 8 TGs on 16 cores: raising residency cannot help.
  KernelDispatch underfilled_dispatch;
  underfilled_dispatch.grid = {8, 1, 1};
  underfilled_dispatch.threads_per_threadgroup = {128, 1, 1};
  underfilled_dispatch.threadgroup_memory_bytes = 24576;
  const OccupancyBounds underfilled_bounds =
      estimate_occupancy_bounds(underfilled_dispatch, device);
  EXPECT_TRUE(underfilled_bounds.is_sram_occupancy_limited);
  EXPECT_TRUE(!can_dispatch_benefit_from_higher_sram_residency(
      underfilled_dispatch, underfilled_bounds, 16));
}

void should_never_classify_opaque_custom_kernel_as_stateless_row_wise() {
  const OperatorSemantics custom_semantics = classify_operator_semantics("CustomKernel");
  EXPECT_TRUE(custom_semantics.is_opaque_custom_kernel);
  EXPECT_TRUE(!custom_semantics.is_stateless_row_wise);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_keep_measured_zero_gpu_compute_instead_of_serial_sync_overhead),
      TEST_CASE(should_mark_undeclared_custom_kernel_as_arithmetic_unknown),
      TEST_CASE(should_allow_sram_cliff_only_when_grid_exceeds_resident_capacity),
      TEST_CASE(should_use_serial_fallback_for_per_stage_runs_only),
      TEST_CASE(should_reject_sram_cliff_for_16_kib_or_underfilled_grid),
      TEST_CASE(should_never_classify_opaque_custom_kernel_as_stateless_row_wise),
  });
}
