// Unit tests for topk_over_materialization_rule (#85): ArgPartition / ArgSort
// followed by narrow Slice keeping K << N elements, rolled up across layers.

#include "advisor_fixture.h"
#include "advisor_rules/topk_over_materialization_rule.h"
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
  evaluate_topk_over_materialization_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_and_roll_up_multi_layer_argpartition_narrow_slice() {
  VariantMeasurement run;
  // Two layers each running ArgPartition [1, 512, 28800] -> Slice [1, 512, 512] (K/N = 1.78%).
  for (int layer = 0; layer < 2; ++layer) {
    const int part = advisor_fixture::append_node(
        run, {"P" + std::to_string(layer), "ArgPartition", {1, 512, 28800}, "[1, 512, 28800]",
              "uint32", 4ULL * 512 * 28800, 0, {}, 650.0});
    advisor_fixture::append_node(
        run, {"S" + std::to_string(layer), "Slice", {1, 512, 512}, "[1, 512, 512]",
              "uint32", 4ULL * 512 * 512, 0, {part}, 4.0});
  }
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "topk_over_materialization");
  EXPECT_TRUE(findings[0].node_positions.size() == 4);
  EXPECT_TRUE(findings[0].evidence.at("instance_count") == "2");
  EXPECT_TRUE(findings[0].evidence.at("rows") == "512");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
  EXPECT_TRUE(findings[0].recommendation.find("rows = 512 >= 2") != std::string::npos);
}

// --- edge / boundary ---

void should_include_single_row_crossover_caution_when_rows_is_one() {
  VariantMeasurement run;
  const int sort = advisor_fixture::append_node(
      run, {"A", "ArgSort", {1, 1, 28800}, "[1, 1, 28800]", "uint32",
            4ULL * 28800, 0, {}, 300.0});
  advisor_fixture::append_node(
      run, {"B", "Slice", {1, 1, 128}, "[1, 1, 128]", "uint32",
            4ULL * 128, 0, {sort}, 2.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].evidence.at("rows") == "1");
  EXPECT_TRUE(findings[0].recommendation.find("Single-row workload (rows = 1)") !=
              std::string::npos);
}

// --- negative ---

void should_not_flag_wide_slice_or_multi_consumer_argpartition() {
  VariantMeasurement run;
  // Wide slice keeping 50% (K/N = 0.50 > 0.15).
  const int wide_part = advisor_fixture::append_node(
      run, {"P0", "ArgPartition", {1, 512, 1024}, "[1, 512, 1024]", "uint32",
            4ULL * 512 * 1024, 0, {}, 400.0});
  advisor_fixture::append_node(
      run, {"S0", "Slice", {1, 512, 512}, "[1, 512, 512]", "uint32",
            4ULL * 512 * 512, 0, {wide_part}, 2.0});
  // Multi-consumer ArgPartition: full index buffer is needed by another consumer.
  const int shared_part = advisor_fixture::append_node(
      run, {"P1", "ArgPartition", {1, 512, 28800}, "[1, 512, 28800]", "uint32",
            4ULL * 512 * 28800, 0, {}, 600.0});
  advisor_fixture::append_node(
      run, {"S1", "Slice", {1, 512, 512}, "[1, 512, 512]", "uint32",
            4ULL * 512 * 512, 0, {shared_part}, 2.0});
  advisor_fixture::append_node(
      run, {"U1", "Add", {1, 512, 28800}, "[1, 512, 28800]", "uint32",
            4ULL * 512 * 28800, 0, {shared_part}, 10.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_and_roll_up_multi_layer_argpartition_narrow_slice),
      TEST_CASE(should_include_single_row_crossover_caution_when_rows_is_one),
      TEST_CASE(should_not_flag_wide_slice_or_multi_consumer_argpartition),
  });
}
