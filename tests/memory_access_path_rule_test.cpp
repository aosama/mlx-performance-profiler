// Unit tests for memory_access_path_rule (#76): bandwidth-saturated roofline
// classification, masked full-scan SDPA crossover, and memory-ceiling stalls.

#include "advisor_fixture.h"
#include "advisor_rules/memory_access_path_rule.h"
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
  evaluate_memory_access_path_rule(context, findings);
  return findings;
}

// --- positive ---

void should_classify_dominant_bandwidth_saturated_matmul_as_algorithmic_target() {
  VariantMeasurement run;
  // 160 MiB moved in 500 µs at 400 GB/s reading ceiling -> 80% data_movement_share.
  advisor_fixture::append_node(
      run, {"M0", "QuantizedMatmul", {1, 1, 151936}, "[1, 1, 151936]", "bfloat16",
            303'872, 0, {}, 500.0, 2.0, 510.0,
            160ULL * 1024 * 1024, 303'872, true, 1e8});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "roofline_opportunity_classification");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::info);
}

void should_flag_masked_full_scan_sdpa_when_key_length_exceeds_4x_sparse_budget() {
  VariantMeasurement run;
  const int q = advisor_fixture::append_node(
      run, {"Q", "Matmul", {1, 8, 1, 128}, "[1, 8, 1, 128]", "bfloat16", 2'048, 0, {}, 10.0});
  const int k = advisor_fixture::append_node(
      run, {"K", "Matmul", {1, 8, 32768, 128}, "[1, 8, 32768, 128]", "bfloat16",
            64ULL * 1024 * 1024, 0, {}, 20.0});
  const int v = advisor_fixture::append_node(
      run, {"V", "Matmul", {1, 8, 32768, 128}, "[1, 8, 32768, 128]", "bfloat16",
            64ULL * 1024 * 1024, 0, {}, 20.0});
  // Sparse TopK selector choosing 2048 active keys (32768 / 2048 = 16x scan ratio).
  const int topk = advisor_fixture::append_node(
      run, {"TK", "TopK", {1, 1, 2048}, "[1, 1, 2048]", "uint32", 8'192, 0, {}, 30.0});
  const int mask = advisor_fixture::append_node(
      run, {"M", "Broadcast", {1, 1, 1, 32768}, "[1, 1, 1, 32768]", "bool",
            32'768, 0, {topk}, 2.0});
  advisor_fixture::append_node(
      run, {"SDPA", "ScaledDotProductAttention", {1, 8, 1, 128}, "[1, 8, 1, 128]", "bfloat16",
            2'048, 0, {q, k, v, mask}, 900.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "sparse_full_scan_sdpa");
  EXPECT_TRUE(findings[0].evidence.at("scan_ratio") == "16x");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
}

void should_flag_unexplained_wall_gap_under_tight_wired_memory_headroom() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16", 262'144, 0, {}, 1000.0});
  run.job_totals.job_wall_microseconds = 6000.0;
  WiredMemorySample tight_sample;
  tight_sample.wire_limit_bytes = 32ULL * 1024 * 1024 * 1024;
  tight_sample.system_wired_bytes = 32ULL * 1024 * 1024 * 1024 - 128ULL * 1024 * 1024;
  run.serial_telemetry.wired_memory_samples = {tight_sample};
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "memory_ceiling_stall");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
}

// --- edge / boundary & negative ---

void should_not_flag_short_context_sdpa_or_ample_wire_headroom() {
  VariantMeasurement run;
  const int q = advisor_fixture::append_node(
      run, {"Q", "Matmul", {1, 8, 1, 128}, "[1, 8, 1, 128]", "bfloat16", 2'048, 0, {}, 10.0});
  // Key length 4096 with budget 2048 -> 2x ratio (< 4x threshold).
  const int k = advisor_fixture::append_node(
      run, {"K", "Matmul", {1, 8, 4096, 128}, "[1, 8, 4096, 128]", "bfloat16",
            8ULL * 1024 * 1024, 0, {}, 20.0});
  const int v = advisor_fixture::append_node(
      run, {"V", "Matmul", {1, 8, 4096, 128}, "[1, 8, 4096, 128]", "bfloat16",
            8ULL * 1024 * 1024, 0, {}, 20.0});
  const int topk = advisor_fixture::append_node(
      run, {"TK", "TopK", {1, 1, 2048}, "[1, 1, 2048]", "uint32", 8'192, 0, {}, 15.0});
  advisor_fixture::append_node(
      run, {"SDPA", "ScaledDotProductAttention", {1, 8, 1, 128}, "[1, 8, 1, 128]", "bfloat16",
            2'048, 0, {q, k, v, topk}, 100.0});
  run.job_totals.job_wall_microseconds = 4000.0;
  WiredMemorySample roomy_sample;
  roomy_sample.wire_limit_bytes = 32ULL * 1024 * 1024 * 1024;
  roomy_sample.system_wired_bytes = 12ULL * 1024 * 1024 * 1024;
  run.serial_telemetry.wired_memory_samples = {roomy_sample};
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_classify_dominant_bandwidth_saturated_matmul_as_algorithmic_target),
      TEST_CASE(should_flag_masked_full_scan_sdpa_when_key_length_exceeds_4x_sparse_budget),
      TEST_CASE(should_flag_unexplained_wall_gap_under_tight_wired_memory_headroom),
      TEST_CASE(should_not_flag_short_context_sdpa_or_ample_wire_headroom),
  });
}
