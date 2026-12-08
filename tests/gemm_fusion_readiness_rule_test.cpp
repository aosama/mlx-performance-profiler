// Unit tests for gemm_fusion_readiness_rule (#87): near-ceiling native GEMM +
// tiny epilogue (positive) vs. under-utilized small-M GEMM (negative). No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/gemm_fusion_readiness_rule.h"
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
  evaluate_gemm_fusion_readiness_rule(context, findings);
  return findings;
}

// --- positive ---

void should_advise_keeping_near_ceiling_native_gemm_and_fusing_epilogue_only() {
  VariantMeasurement run;
  // TEST_MACHINE_CEILINGS: 400 GB/s, 20 TFLOP/s.
  // 500 µs GEMM doing 8e9 ops -> 8e9 / 20e12 = 400 µs -> 80% arithmetic ceiling!
  advisor_fixture::append_node(
      run, {"G0", "Matmul", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
            4ULL * 1024 * 1024, 0, {}, 500.0, 2.0, 510.0,
            32ULL * 1024 * 1024, 4ULL * 1024 * 1024, true, 8e9});
  advisor_fixture::append_node(
      run, {"E0", "Maximum", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
            4ULL * 1024 * 1024, 0, {0}, 20.0});
  advisor_fixture::append_node(
      run, {"E1", "Sum", {1, 512, 1}, "[1, 512, 1]", "bfloat16",
            1024, 0, {1}, 15.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "gemm_fusion_readiness");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::info);
  EXPECT_TRUE(findings[0].node_positions.size() == 3);
}

// --- negative ---

void should_not_emit_readiness_note_for_low_utilization_gemm_or_heavy_epilogue() {
  VariantMeasurement low_util;
  // Only 10% ceiling utilization -> custom kernel might still beat native GEMM.
  advisor_fixture::append_node(
      low_util, {"G0", "QuantizedMatmul", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16",
                 16'384, 0, {}, 500.0, 2.0, 510.0,
                 16ULL * 1024 * 1024, 16'384, true, 1e8});
  advisor_fixture::append_node(
      low_util, {"E0", "ReLU", {1, 4, 2048}, "[1, 4, 2048]", "bfloat16", 16'384, 0, {0}, 15.0});
  advisor_fixture::finalize_run(low_util);
  EXPECT_TRUE(run_rule(low_util).empty());

  // Near-ceiling GEMM, but epilogue is 25% of chain time (>= 15%) -> do not suppress full fusion.
  VariantMeasurement heavy_epilogue;
  advisor_fixture::append_node(
      heavy_epilogue, {"G0", "Matmul", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
                       4ULL * 1024 * 1024, 0, {}, 300.0, 2.0, 310.0,
                       32ULL * 1024 * 1024, 4ULL * 1024 * 1024, true, 5e9});
  advisor_fixture::append_node(
      heavy_epilogue, {"E0", "Softmax", {1, 512, 4096}, "[1, 512, 4096]", "bfloat16",
                       4ULL * 1024 * 1024, 0, {0}, 100.0});
  advisor_fixture::finalize_run(heavy_epilogue);
  EXPECT_TRUE(run_rule(heavy_epilogue).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_advise_keeping_near_ceiling_native_gemm_and_fusing_epilogue_only),
      TEST_CASE(should_not_emit_readiness_note_for_low_utilization_gemm_or_heavy_epilogue),
  });
}
