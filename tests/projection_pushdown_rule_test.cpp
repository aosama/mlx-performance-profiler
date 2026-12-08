// Unit tests for projection_pushdown_rule (#75): dead-row pruning across
// stateless row-wise chains preceding a row-narrowing Slice. No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/projection_pushdown_rule.h"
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
  evaluate_projection_pushdown_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_stateless_row_wise_chain_before_trailing_token_slice() {
  VariantMeasurement run;
  const int attn = advisor_fixture::append_node(
      run, {"A", "ScaledDotProductAttention", {1, 256, 1024}, "[1, 256, 1024]", "bfloat16",
            524'288, 0, {}, 500.0});
  const int norm = advisor_fixture::append_node(
      run, {"B", "RMSNorm", {1, 256, 1024}, "[1, 256, 1024]", "bfloat16",
            524'288, 0, {attn}, 100.0});
  const int proj = advisor_fixture::append_node(
      run, {"C", "QuantizedMatmul", {1, 256, 65536}, "[1, 256, 65536]", "bfloat16",
            33'554'432, 0, {norm}, 2000.0});
  advisor_fixture::append_node(
      run, {"D", "Slice", {1, 1, 65536}, "[1, 1, 65536]", "bfloat16",
            131'072, 0, {proj}, 1.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "projection_pushdown");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{1, 2, 3}));
  const double expected_us = (100.0 + 2000.0) * (255.0 / 256.0);
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, expected_us, 1e-6);
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
}

// --- edge / boundary ---

void should_stop_walking_at_multi_consumer_branch_points() {
  VariantMeasurement run;
  const int shared_norm = advisor_fixture::append_node(
      run, {"A", "RMSNorm", {1, 64, 512}, "[1, 64, 512]", "bfloat16", 65'536, 0, {}, 80.0});
  // Branch 1 keeps all 64 rows; branch 2 runs Matmul then slices to 1 row.
  advisor_fixture::append_node(
      run, {"B", "Add", {1, 64, 512}, "[1, 64, 512]", "bfloat16", 65'536, 0, {shared_norm}, 20.0});
  const int proj = advisor_fixture::append_node(
      run, {"C", "Matmul", {1, 64, 4096}, "[1, 64, 4096]", "bfloat16",
            524'288, 0, {shared_norm}, 320.0});
  advisor_fixture::append_node(
      run, {"D", "Slice", {1, 1, 4096}, "[1, 1, 4096]", "bfloat16", 8'192, 0, {proj}, 1.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  // Only C (node 2) and D (node 3) may be pushed; A (node 0) has 2 consumers.
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{2, 3}));
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 320.0 * (63.0 / 64.0), 1e-6);
}

// --- negative ---

void should_not_flag_when_slice_narrows_feature_axis_or_follows_attention() {
  VariantMeasurement run;
  const int attn = advisor_fixture::append_node(
      run, {"A", "ScaledDotProductAttention", {1, 64, 512}, "[1, 64, 512]", "bfloat16",
            65'536, 0, {}, 400.0});
  // Slice directly after attention (nothing stateless in between to push across).
  advisor_fixture::append_node(
      run, {"B", "Slice", {1, 1, 512}, "[1, 1, 512]", "bfloat16", 1'024, 0, {attn}, 1.0});
  // Slice that narrows the last (feature) axis rather than the row axis.
  const int proj = advisor_fixture::append_node(
      run, {"C", "Matmul", {1, 64, 512}, "[1, 64, 512]", "bfloat16", 65'536, 0, {}, 100.0});
  advisor_fixture::append_node(
      run, {"D", "Slice", {1, 64, 128}, "[1, 64, 128]", "bfloat16", 16'384, 0, {proj}, 1.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_push_row_slice_across_opaque_custom_kernel() {
  VariantMeasurement run;
  const int custom = advisor_fixture::append_node(
      run, {"K", "CustomKernel", {1, 256, 1024}, "[1, 256, 1024]", "bfloat16",
            524'288, 0, {}, 800.0, 2.0, 810.0, 0, 0, false, 0.0, 64, true,
            "custom_kernel_sequence_mixing_gdn"});
  advisor_fixture::append_node(
      run, {"S", "Slice", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
            2'048, 0, {custom}, 1.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_stateless_row_wise_chain_before_trailing_token_slice),
      TEST_CASE(should_stop_walking_at_multi_consumer_branch_points),
      TEST_CASE(should_not_flag_when_slice_narrows_feature_axis_or_follows_attention),
      TEST_CASE(should_not_push_row_slice_across_opaque_custom_kernel),
  });
}
