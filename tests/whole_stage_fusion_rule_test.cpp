// Unit tests for whole_stage_fusion_rule (#75): detecting chains of 3+ small,
// under-occupied or launch-bound kernels eligible for fusion. No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/whole_stage_fusion_rule.h"
#include "plan_advisor.h"
#include "test_harness.h"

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
  evaluate_whole_stage_fusion_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_chain_of_under_occupied_small_ops_between_matmuls() {
  VariantMeasurement run;
  const int mm_in = advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {}, 120.0, 2.0, 125.0, 0, 0, false, 0.0, 64});
  // 4 under-occupied ops (2 threadgroups on 32-core GPU -> 6.25% coverage).
  const int op1 = advisor_fixture::append_node(
      run, {"A", "Add", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {mm_in}, 15.0, 4.0, 18.0, 0, 0, false, 0.0, 2});
  const int op2 = advisor_fixture::append_node(
      run, {"B", "RMSNorm", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {op1}, 18.0, 4.0, 20.0, 0, 0, false, 0.0, 2});
  const int op3 = advisor_fixture::append_node(
      run, {"C", "SiLU", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {op2}, 14.0, 4.0, 16.0, 0, 0, false, 0.0, 2});
  const int op4 = advisor_fixture::append_node(
      run, {"D", "Multiply", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {op3}, 14.0, 4.0, 16.0, 0, 0, false, 0.0, 2});
  advisor_fixture::append_node(
      run, {"M1", "Matmul", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {op4}, 120.0, 2.0, 125.0, 0, 0, false, 0.0, 64});
  advisor_fixture::finalize_run(run, 32);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "whole_stage_fusion");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{1, 2, 3, 4}));
  // 3 internal intermediates x 2 (write+read) x 4096 B = 24576 B.
  EXPECT_TRUE(findings[0].estimated_savings_bytes == 3ULL * 2ULL * 4096ULL);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds > 0.0);
}

// --- edge / boundary ---

void should_detect_linear_chain_immediately_following_a_candidate_fanout() {
  VariantMeasurement run;
  // Fan-out node F0 feeds two candidate branches; branch B1->B2->B3 must still be detected.
  const int fanout = advisor_fixture::append_node(
      run, {"F0", "Add", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  advisor_fixture::append_node(
      run, {"Side", "SiLU", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {fanout}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  const int b1 = advisor_fixture::append_node(
      run, {"B1", "RMSNorm", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {fanout}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  const int b2 = advisor_fixture::append_node(
      run, {"B2", "SiLU", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {b1}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  advisor_fixture::append_node(
      run, {"B3", "Multiply", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {b2}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  advisor_fixture::finalize_run(run, 32);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{2, 3, 4}));
}

void should_not_flag_chain_shorter_than_three_or_broken_by_zero_launch_view() {
  VariantMeasurement run;
  const int op1 = advisor_fixture::append_node(
      run, {"A", "Add", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  const int op2 = advisor_fixture::append_node(
      run, {"B", "SiLU", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {op1}, 12.0, 3.0, 14.0, 0, 0, false, 0.0, 2});
  // Zero-launch view does not count as a fusible kernel launch.
  advisor_fixture::append_node(
      run, {"V", "Reshape", {1, 1024}, "[1, 1024]", "bfloat16",
            2'048, 0, {op2}, 0.0, 0.0, 0.0, 0, 0, false, 0.0, 0, false});
  advisor_fixture::finalize_run(run, 32);

  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_well_occupied_bandwidth_saturated_elementwise_chain() {
  VariantMeasurement run;
  // 4 MiB tensors moving 8 MiB in 20 µs -> 400 GB/s (data_movement limited) and 64/32 threadgroups.
  const int op1 = advisor_fixture::append_node(
      run, {"A", "Add", {1, 1024, 2048}, "[1, 1024, 2048]", "bfloat16",
            4ULL * 1024 * 1024, 0, {}, 20.0, 1.0, 22.0,
            4ULL * 1024 * 1024, 4ULL * 1024 * 1024, false, 0.0, 64});
  const int op2 = advisor_fixture::append_node(
      run, {"B", "Multiply", {1, 1024, 2048}, "[1, 1024, 2048]", "bfloat16",
            4ULL * 1024 * 1024, 0, {op1}, 20.0, 1.0, 22.0,
            4ULL * 1024 * 1024, 4ULL * 1024 * 1024, false, 0.0, 64});
  advisor_fixture::append_node(
      run, {"C", "SiLU", {1, 1024, 2048}, "[1, 1024, 2048]", "bfloat16",
            4ULL * 1024 * 1024, 0, {op2}, 20.0, 1.0, 22.0,
            4ULL * 1024 * 1024, 4ULL * 1024 * 1024, false, 0.0, 64});
  advisor_fixture::finalize_run(run, 32);

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_flag_opaque_custom_kernel_chain_as_compile_fusible() {
  VariantMeasurement run;
  const int k0 = advisor_fixture::append_node(
      run, {"K0", "CustomKernel", {1, 64, 512}, "[1, 64, 512]", "bfloat16",
            65'536, 0, {}, 500.0, 2.0, 510.0, 65'536, 65'536, false, 0.0, 64, true,
            "custom_kernel_a"});
  const int k1 = advisor_fixture::append_node(
      run, {"K1", "CustomKernel", {1, 64, 512}, "[1, 64, 512]", "bfloat16",
            65'536, 0, {k0}, 500.0, 2.0, 510.0, 65'536, 65'536, false, 0.0, 64, true,
            "custom_kernel_b"});
  advisor_fixture::append_node(
      run, {"K2", "CustomKernel", {1, 64, 512}, "[1, 64, 512]", "bfloat16",
            65'536, 0, {k1}, 500.0, 2.0, 510.0, 65'536, 65'536, false, 0.0, 64, true,
            "custom_kernel_c"});
  advisor_fixture::finalize_run(run, 32);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_chain_of_under_occupied_small_ops_between_matmuls),
      TEST_CASE(should_detect_linear_chain_immediately_following_a_candidate_fanout),
      TEST_CASE(should_not_flag_chain_shorter_than_three_or_broken_by_zero_launch_view),
      TEST_CASE(should_not_flag_well_occupied_bandwidth_saturated_elementwise_chain),
      TEST_CASE(should_not_flag_opaque_custom_kernel_chain_as_compile_fusible),
  });
}
