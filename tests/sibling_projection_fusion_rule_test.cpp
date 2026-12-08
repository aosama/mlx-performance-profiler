// Unit tests for sibling_projection_fusion_rule (#75): QKV and Gate+Up
// common-subexpression projection detection. No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/sibling_projection_fusion_rule.h"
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
  evaluate_sibling_projection_fusion_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_qkv_sibling_projections_sharing_one_activation_producer() {
  VariantMeasurement run;
  const int norm = advisor_fixture::append_node(
      run, {"A", "RMSNorm", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
            4ULL * 1024 * 1024, 0, {}, 40.0});
  advisor_fixture::append_node(
      run, {"Q", "QuantizedMatmul", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
            4ULL * 1024 * 1024, 0, {norm}, 200.0, 6.0});
  advisor_fixture::append_node(
      run, {"K", "QuantizedMatmul", {1, 512, 1024}, "[1, 512, 1024]", "bfloat16",
            1ULL * 1024 * 1024, 0, {norm}, 80.0, 6.0});
  advisor_fixture::append_node(
      run, {"V", "QuantizedMatmul", {1, 512, 1024}, "[1, 512, 1024]", "bfloat16",
            1ULL * 1024 * 1024, 0, {norm}, 80.0, 6.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "sibling_projection_fusion");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{1, 2, 3}));
  // 2 redundant reads of the 4 MiB activation tensor = 8 MiB.
  EXPECT_TRUE(findings[0].estimated_savings_bytes == 8ULL * 1024 * 1024);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds > 0.0);
}

// --- edge / boundary ---

void should_not_group_siblings_across_different_streams_or_dtypes() {
  VariantMeasurement run;
  const int norm = advisor_fixture::append_node(
      run, {"A", "RMSNorm", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 0, {}, 20.0});
  advisor_fixture::append_node(
      run, {"Q", "Matmul", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 0, {norm}, 50.0});
  // Different stream.
  advisor_fixture::append_node(
      run, {"K", "Matmul", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 1, {norm}, 50.0});
  // Different dtype on stream 0.
  advisor_fixture::append_node(
      run, {"V", "Matmul", {1, 64, 1024}, "[1, 64, 1024]", "float32", 262'144, 0, {norm}, 50.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_a_single_projection_or_non_matmul_siblings() {
  VariantMeasurement run;
  const int norm = advisor_fixture::append_node(
      run, {"A", "RMSNorm", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 0, {}, 20.0});
  advisor_fixture::append_node(
      run, {"B", "Matmul", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 0, {norm}, 50.0});
  advisor_fixture::append_node(
      run, {"C", "Add", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 0, {norm}, 5.0});
  advisor_fixture::append_node(
      run, {"D", "Add", {1, 64, 1024}, "[1, 64, 1024]", "bfloat16", 131'072, 0, {norm}, 5.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_qkv_sibling_projections_sharing_one_activation_producer),
      TEST_CASE(should_not_group_siblings_across_different_streams_or_dtypes),
      TEST_CASE(should_not_flag_a_single_projection_or_non_matmul_siblings),
  });
}
