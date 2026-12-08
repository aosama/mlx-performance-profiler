// Unit tests for sparse_gather_amplification_rule (#83): detecting Gather/Take
// before SDPA or Matmul when 3x gathered bytes exceed a single source scan.

#include "advisor_fixture.h"
#include "advisor_rules/sparse_gather_amplification_rule.h"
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
  evaluate_sparse_gather_amplification_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_gather_before_sdpa_when_3x_gathered_exceeds_full_scan() {
  VariantMeasurement run;
  // Source K/V each 5329 * 1024 B (~5.2 MiB); gathering 3 * 2048 = 6144 rows (~6.0 MiB)
  // incurs 3x traffic (~18 MiB per tensor) vs ~5.2 MiB single scan (~3.46x amplification).
  const std::size_t source_bytes = 5329ULL * 1024;
  const std::size_t gathered_bytes = 3ULL * 2048 * 1024;
  const int gather_k = advisor_fixture::append_node(
      run, {"GK", "Gather", {1, 3, 2048, 512}, "[1, 3, 2048, 512]", "bfloat16",
            gathered_bytes, 0, {}, 120.0, 2.0, 125.0, gathered_bytes, gathered_bytes,
            false, 0.0, 64, true, "", true, false, 10, 1001, source_bytes});
  const int gather_v = advisor_fixture::append_node(
      run, {"GV", "Take", {1, 3, 2048, 512}, "[1, 3, 2048, 512]", "bfloat16",
            gathered_bytes, 0, {}, 120.0, 2.0, 125.0, gathered_bytes, gathered_bytes,
            false, 0.0, 64, true, "", true, false, 11, 1002, source_bytes});
  // Intervening zero-copy Reshape before SDPA.
  const int reshape_k = advisor_fixture::append_node(
      run, {"RK", "Reshape", {3, 1, 2048, 512}, "[3, 1, 2048, 512]", "bfloat16",
            gathered_bytes, 0, {gather_k}, 0.0, 0.0, 0.0, 0, 0, false, 0.0, 0, false});
  advisor_fixture::append_node(
      run, {"SDPA", "ScaledDotProductAttention", {1, 3, 1, 512}, "[1, 3, 1, 512]", "bfloat16",
            3'072, 0, {reshape_k, gather_v}, 90.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "sparse_gather_amplification");
  EXPECT_TRUE(findings[0].estimated_savings_bytes ==
              (6ULL * gathered_bytes) - (2ULL * source_bytes));
  EXPECT_TRUE(findings[0].estimated_savings_microseconds > 0.0);
}

// --- edge / boundary ---

void should_not_flag_when_long_context_makes_sparse_gather_cheaper_than_full_scan() {
  VariantMeasurement run;
  // K = 32768 (~32 MiB) vs budget = 2048, Q = 1 (~2 MiB): 3 * 2 MiB = 6 MiB < 32 MiB!
  const std::size_t source_bytes = 32768ULL * 1024;
  const std::size_t gathered_bytes = 2048ULL * 1024;
  const int gather_k = advisor_fixture::append_node(
      run, {"GK", "Gather", {1, 1, 2048, 512}, "[1, 1, 2048, 512]", "bfloat16",
            gathered_bytes, 0, {}, 40.0, 2.0, 42.0, gathered_bytes, gathered_bytes,
            false, 0.0, 64, true, "", true, false, 10, 2001, source_bytes});
  advisor_fixture::append_node(
      run, {"SDPA", "ScaledDotProductAttention", {1, 1, 1, 512}, "[1, 1, 1, 512]", "bfloat16",
            1'024, 0, {gather_k}, 30.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_sdpa_without_gather_inputs() {
  VariantMeasurement run;
  const int k_proj = advisor_fixture::append_node(
      run, {"K", "Matmul", {1, 8, 512, 128}, "[1, 8, 512, 128]", "bfloat16",
            1ULL * 1024 * 1024, 0, {}, 80.0});
  advisor_fixture::append_node(
      run, {"SDPA", "ScaledDotProductAttention", {1, 8, 512, 128}, "[1, 8, 512, 128]", "bfloat16",
            1ULL * 1024 * 1024, 0, {k_proj}, 150.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_gather_before_sdpa_when_3x_gathered_exceeds_full_scan),
      TEST_CASE(should_not_flag_when_long_context_makes_sparse_gather_cheaper_than_full_scan),
      TEST_CASE(should_not_flag_sdpa_without_gather_inputs),
  });
}
