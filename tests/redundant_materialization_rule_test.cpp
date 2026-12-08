// Unit tests for redundant_materialization_rule (#75): oversized tensor
// materialization feeding a tiny reduction and no-op AsType casts. No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/redundant_materialization_rule.h"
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
  evaluate_redundant_materialization_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_oversized_logits_materialized_solely_for_argmax() {
  VariantMeasurement run;
  const int logits = advisor_fixture::append_node(
      run, {"L", "QuantizedMatmul", {1, 16, 151936}, "[1, 16, 151936]", "float32",
            4ULL * 16 * 151936, 0, {}, 900.0});
  advisor_fixture::append_node(
      run, {"T", "ArgMax", {1, 16}, "[1, 16]", "uint32",
            4ULL * 16, 0, {logits}, 85.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "oversized_reduction_materialization");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{0, 1}));
  EXPECT_TRUE(findings[0].estimated_savings_bytes == 2ULL * 4ULL * 16 * 151936);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 85.0);
}

void should_flag_noop_astype_with_identical_producer_dtype() {
  VariantMeasurement run;
  const int producer = advisor_fixture::append_node(
      run, {"A", "RMSNorm", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {}, 30.0});
  advisor_fixture::append_node(
      run, {"B", "AsType", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {producer}, 18.0, 2.0, 20.0, 262'144, 262'144});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "redundant_astype");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{0, 1}));
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 18.0, 1e-9);
  EXPECT_TRUE(findings[0].estimated_savings_bytes == 524'288);
}

// --- edge / boundary ---

void should_not_flag_large_tensor_when_consumed_by_multiple_ops_or_below_threshold() {
  VariantMeasurement run;
  // Multi-consumer large tensor: logits are also used by Softmax, so materialization is needed.
  const int shared_logits = advisor_fixture::append_node(
      run, {"L", "Matmul", {1, 16, 151936}, "[1, 16, 151936]", "float32",
            4ULL * 16 * 151936, 0, {}, 900.0});
  advisor_fixture::append_node(
      run, {"T", "ArgMax", {1, 16}, "[1, 16]", "uint32", 64, 0, {shared_logits}, 50.0});
  advisor_fixture::append_node(
      run, {"P", "Softmax", {1, 16, 151936}, "[1, 16, 151936]", "float32",
            4ULL * 16 * 151936, 0, {shared_logits}, 100.0});
  // Small tensor (< 1 MiB) into ArgMax: below threshold.
  const int small_scores = advisor_fixture::append_node(
      run, {"S", "Matmul", {1, 1, 1024}, "[1, 1, 1024]", "float32", 4'096, 0, {}, 10.0});
  advisor_fixture::append_node(
      run, {"I", "ArgMax", {1, 1}, "[1, 1]", "uint32", 4, 0, {small_scores}, 3.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_real_dtype_conversion_or_zero_launch_astype() {
  VariantMeasurement run;
  const int bf16_node = advisor_fixture::append_node(
      run, {"A", "RMSNorm", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16", 262'144, 0, {}, 20.0});
  // Real conversion bfloat16 -> float32.
  advisor_fixture::append_node(
      run, {"B", "AsType", {1, 64, 2048}, "[1, 64, 2048]", "float32",
            524'288, 0, {bf16_node}, 15.0});
  // Zero-launch no-op AsType view (already elided by MLX).
  advisor_fixture::append_node(
      run, {"C", "AsType", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {bf16_node}, 0.0, 0.0, 0.0, 0, 0, false, 0.0, 0, false});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_oversized_logits_materialized_solely_for_argmax),
      TEST_CASE(should_flag_noop_astype_with_identical_producer_dtype),
      TEST_CASE(should_not_flag_large_tensor_when_consumed_by_multiple_ops_or_below_threshold),
      TEST_CASE(should_not_flag_real_dtype_conversion_or_zero_launch_astype),
  });
}
