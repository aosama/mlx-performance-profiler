// Unit tests for async_pipelining_rule (#82): early async_eval pipelining on
// deep un-overlapped graphs and partial-graph mid-build submission warnings.

#include "advisor_fixture.h"
#include "advisor_rules/async_pipelining_rule.h"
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
      run.machine_ceilings, totals, run.graph_build_passes, run.unsplit_submission_record);
  std::vector<AdvisorFinding> findings;
  evaluate_async_pipelining_rule(context, findings);
  return findings;
}

// --- positive ---

void should_recommend_early_async_eval_pipelining_on_deep_graph_with_long_build() {
  VariantMeasurement run;
  for (int node_index = 0; node_index < 240; ++node_index) {
    advisor_fixture::append_node(
        run, {"N" + std::to_string(node_index), "Add", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
              2'048, 0, {}, 50.0});
  }
  advisor_fixture::finalize_run(run);
  run.job_totals.job_wall_microseconds = 20'000.0;

  GraphBuildPass job_wall_pass;
  job_wall_pass.pass_name = "job_wall";
  job_wall_pass.call_microseconds = {1800.0, 1850.0, 1780.0};
  run.graph_build_passes = {job_wall_pass};

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "early_async_eval_pipelining");
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 1800.0, 1e-6);
}

void should_warn_on_partial_graph_when_mid_build_async_submission_occurred() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"N0", "Add", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16", 2'048, 0, {}, 50.0});
  advisor_fixture::finalize_run(run);

  GraphBuildPass timeline_pass;
  timeline_pass.pass_name = "timeline";
  timeline_pass.call_microseconds = {400.0};
  timeline_pass.mid_build_command_buffer_count = 3;
  run.graph_build_passes = {timeline_pass};

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "partial_graph_mid_build_submission");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::info);
  EXPECT_TRUE(findings[0].evidence.at("mid_build_command_buffers_per_call") == "3");
}

// --- edge / boundary & negative ---

void should_not_recommend_pipelining_for_deep_graph_with_fast_build() {
  VariantMeasurement run;
  for (int node_index = 0; node_index < 240; ++node_index) {
    advisor_fixture::append_node(
        run, {"N" + std::to_string(node_index), "Add", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
              2'048, 0, {}, 50.0});
  }
  advisor_fixture::finalize_run(run);
  run.job_totals.job_wall_microseconds = 20'000.0;

  GraphBuildPass job_wall_pass;
  job_wall_pass.pass_name = "job_wall";
  job_wall_pass.call_microseconds = {400.0, 420.0, 410.0};
  run.graph_build_passes = {job_wall_pass};

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_recommend_pipelining_for_short_graph() {
  VariantMeasurement run;
  for (int node_index = 0; node_index < 20; ++node_index) {
    advisor_fixture::append_node(
        run, {"N" + std::to_string(node_index), "Add", {1, 1, 1024}, "[1, 1, 1024]", "bfloat16",
              2'048, 0, {}, 50.0});
  }
  advisor_fixture::finalize_run(run);
  run.job_totals.job_wall_microseconds = 5000.0;

  GraphBuildPass job_wall_pass;
  job_wall_pass.pass_name = "job_wall";
  job_wall_pass.call_microseconds = {1500.0};
  run.graph_build_passes = {job_wall_pass};

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_recommend_early_async_eval_pipelining_on_deep_graph_with_long_build),
      TEST_CASE(should_warn_on_partial_graph_when_mid_build_async_submission_occurred),
      TEST_CASE(should_not_recommend_pipelining_for_deep_graph_with_fast_build),
      TEST_CASE(should_not_recommend_pipelining_for_short_graph),
  });
}
