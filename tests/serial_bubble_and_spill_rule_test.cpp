// Unit tests for serial_bubble_and_spill_rule (#81): low-core-coverage serial
// GPU bubbles and high-coverage custom kernels with suspected register spills.

#include "advisor_fixture.h"
#include "advisor_rules/serial_bubble_and_spill_rule.h"
#include "plan_advisor.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

std::vector<AdvisorFinding> run_rule(const VariantMeasurement& run) {
  const std::vector<OperationTotal> totals = compute_operation_totals(
      run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  std::vector<AdvisorFinding> findings;
  evaluate_serial_bubble_and_spill_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_1_threadgroup_helper_bubble_rolled_up_across_layers() {
  VariantMeasurement run;
  // 10 launches of a 1-TG custom helper on a 32-core GPU (3.1% coverage), 40 µs each = 400 µs.
  for (int layer = 0; layer < 10; ++layer) {
    advisor_fixture::append_node(
        run, {"H" + std::to_string(layer), "CustomKernel", {1, 256}, "[1, 256]", "uint32",
              1'024, 0, {}, 40.0, 2.0, 42.0, 2'048, 1'024, false, 0.0, 1, true,
              "custom_kernel_serial_dedup"});
  }
  advisor_fixture::finalize_run(run, 32);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "serial_gpu_bubble");
  EXPECT_TRUE(findings[0].node_positions.size() == 10);
  EXPECT_TRUE(findings[0].evidence.at("lowest_core_coverage") == "3.1%");
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 250.0);
}

void should_flag_high_coverage_custom_kernel_with_very_low_achieved_roofline() {
  VariantMeasurement run;
  // 64 TGs on 32 cores (100% coverage), 500 µs compute, but only 8 MiB total traffic
  // (at 400 GB/s ceiling, 8 MiB needs only 20 µs -> 4% data_movement_share).
  advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
            4ULL * 1024 * 1024, 0, {}, 500.0, 2.0, 510.0,
            4ULL * 1024 * 1024, 4ULL * 1024 * 1024, false, 0.0, 64, true,
            "custom_kernel_spilling_proj", true, false, 0, 0, 0, 0.0, 384});
  advisor_fixture::finalize_run(run, 32);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "suspected_register_spill");
  EXPECT_TRUE(findings[0].evidence.at("max_threads_per_threadgroup") == "384");
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 200.0);
}

// --- edge / boundary ---

void should_no_op_gracefully_when_gpu_core_count_is_unknown() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"H0", "CustomKernel", {1, 256}, "[1, 256]", "uint32",
            1'024, 0, {}, 500.0, 2.0, 510.0, 2'048, 1'024, false, 0.0, 1, true,
            "custom_kernel_serial_dedup"});
  advisor_fixture::finalize_run(run, 0);

  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_well_saturated_high_coverage_custom_kernel() {
  VariantMeasurement run;
  // 80 MiB read+write in 250 µs at 400 GB/s ceiling -> 80% data_movement_share (well saturated).
  advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 2048, 4096}, "[1, 2048, 4096]", "bfloat16",
            16ULL * 1024 * 1024, 0, {}, 250.0, 2.0, 260.0,
            64ULL * 1024 * 1024, 16ULL * 1024 * 1024, false, 0.0, 64, true,
            "custom_kernel_fast_gemv"});
  advisor_fixture::finalize_run(run, 32);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_1_threadgroup_helper_bubble_rolled_up_across_layers),
      TEST_CASE(should_flag_high_coverage_custom_kernel_with_very_low_achieved_roofline),
      TEST_CASE(should_no_op_gracefully_when_gpu_core_count_is_unknown),
      TEST_CASE(should_not_flag_well_saturated_high_coverage_custom_kernel),
  });
}
