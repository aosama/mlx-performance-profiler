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

void should_flag_high_coverage_custom_kernel_with_declared_low_achieved_roofline() {
  VariantMeasurement run;
  // 64 TGs on 32 cores (100% coverage), 500 µs compute, declared low arithmetic
  // (5% of 20 TFLOP/s = 5e8 ops) and low memory traffic (4% of 400 GB/s).
  advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
            4ULL * 1024 * 1024, 0, {}, 500.0, 2.0, 510.0,
            4ULL * 1024 * 1024, 4ULL * 1024 * 1024, true, 5e8, 64, true,
            "custom_kernel_spilling_proj", true, false, 0, 0, 0, 0.0, 384});
  advisor_fixture::finalize_run(run, 32);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "suspected_register_spill");
  EXPECT_TRUE(findings[0].evidence.at("max_threads_per_threadgroup") == "384");
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 200.0);
}

void should_emit_info_undeclared_work_instead_of_spill_when_flops_are_unknown() {
  VariantMeasurement run;
  // CustomKernel with 4 ms GPU compute and 22% bandwidth share, but NO declared
  // FLOP count: must emit info undeclared_custom_kernel_work, NEVER spill.
  advisor_fixture::append_node(
      run, {"T", "CustomKernel", {2048, 512}, "[2048, 512]", "bfloat16",
            2ULL * 2048 * 512, 0, {}, 4000.0, 2.0, 5000.0,
            128ULL * 1024 * 1024, 2ULL * 2048 * 512, false, 0.0, 6144, true,
            "custom_kernel_sorted_expert_gemm", true, false, 0, 0, 0, 0.0, 1024});
  advisor_fixture::finalize_run(run, 16);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "undeclared_custom_kernel_work");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::info);
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 0.0, 1e-9);
}

void should_not_flag_sub_microsecond_kernel_or_multi_dispatch_gemm_as_serial_bubble() {
  VariantMeasurement run;
  // 0.0 µs measured GPU compute with 715 µs isolated serial sync must NOT fire.
  advisor_fixture::append_node(
      run, {"AA", "CustomKernel", {1, 256}, "[1, 256]", "uint32",
            1'024, 0, {}, 0.0, 1.0, 715.9, 2'048, 1'024, false, 0.0, 1, true,
            "custom_kernel_tile_list"});
  // Multi-dispatch node: main dispatch fills 512 TGs (100% cores), epilogue uses 2 TGs.
  const int splitk = advisor_fixture::append_node(
      run, {"AZ", "QuantizedMatmul", {2048, 256}, "[2048, 256]", "bfloat16",
            1ULL * 1024 * 1024, 0, {}, 500.0, 2.0, 520.0, 80ULL * 1024 * 1024,
            1ULL * 1024 * 1024, true, 1e9, 512, true});
  KernelDispatch epilogue_dispatch;
  epilogue_dispatch.grid = {2, 1, 1};
  epilogue_dispatch.threads_per_threadgroup = {256, 1, 1};
  run.serial_telemetry.attributed_nodes[splitk].kernel_dispatches.push_back(epilogue_dispatch);
  advisor_fixture::finalize_run(run, 16);

  EXPECT_TRUE(run_rule(run).empty());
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
      TEST_CASE(should_flag_high_coverage_custom_kernel_with_declared_low_achieved_roofline),
      TEST_CASE(should_emit_info_undeclared_work_instead_of_spill_when_flops_are_unknown),
      TEST_CASE(should_not_flag_sub_microsecond_kernel_or_multi_dispatch_gemm_as_serial_bubble),
      TEST_CASE(should_no_op_gracefully_when_gpu_core_count_is_unknown),
      TEST_CASE(should_not_flag_well_saturated_high_coverage_custom_kernel),
  });
}
