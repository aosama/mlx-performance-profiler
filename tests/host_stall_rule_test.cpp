// Unit tests for host_stall_rule (#78): host graph-build bottlenecks with
// ranked host spans and blocking mid-graph sync detection. No GPU.

#include "advisor_fixture.h"
#include "advisor_rules/host_stall_rule.h"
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
  evaluate_host_stall_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_host_graph_build_bottleneck_and_rank_top_host_spans() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16", 262'144, 0, {}, 2000.0});
  advisor_fixture::finalize_run(run);

  GraphBuildPass job_wall_pass;
  job_wall_pass.pass_name = "job_wall";
  job_wall_pass.call_microseconds = {1200.0, 1250.0, 1300.0};
  job_wall_pass.host_spans = {
      {"storage_read", 0.0, 900.0, 0},
      {"host_routing", 900.0, 1100.0, 0},
      {"storage_read", 0.0, 950.0, 0},
      {"storage_read", 0.0, 920.0, 0},
  };
  run.graph_build_passes = {job_wall_pass};

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "host_graph_build_bottleneck");
  EXPECT_TRUE(findings[0].evidence.at("top_host_span_1").find("storage_read") != std::string::npos);
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
}

void should_flag_blocking_mid_graph_sync_during_build() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16", 4'096, 0, {}, 500.0});
  advisor_fixture::finalize_run(run);

  GraphBuildPass timeline_pass;
  timeline_pass.pass_name = "timeline";
  timeline_pass.call_microseconds = {50.0, 50.0};
  timeline_pass.mid_build_blocking_wait_count = 2;
  timeline_pass.mid_build_blocking_wait_microseconds = 420.0;
  timeline_pass.mid_build_wait_events = {
      {BlockingWaitCategory::eval_event_wait, 210.0, 1, "slice_u32", "build_single_expert_views (worker)"},
      {BlockingWaitCategory::eval_event_wait, 210.0, 1, "slice_u32", "build_single_expert_views (worker)"},
  };
  run.graph_build_passes = {timeline_pass};

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "mid_graph_sync_during_build");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 210.0, 1e-6);
  EXPECT_TRUE(findings[0].evidence.at("top_wait_call_site_1").find("build_single_expert_views") !=
              std::string::npos);
  EXPECT_TRUE(findings[0].summary.find("at build_single_expert_views") != std::string::npos);
}

// --- edge / boundary & negative ---

void should_ignore_warm_up_pass_and_fast_host_builds() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16", 262'144, 0, {}, 5000.0});
  advisor_fixture::finalize_run(run);

  GraphBuildPass warm_up_pass;
  warm_up_pass.pass_name = "warm_up";
  warm_up_pass.call_microseconds = {20'000.0};
  warm_up_pass.mid_build_blocking_wait_count = 3;
  warm_up_pass.mid_build_blocking_wait_microseconds = 9'000.0;

  GraphBuildPass job_wall_pass;
  job_wall_pass.pass_name = "job_wall";
  job_wall_pass.call_microseconds = {100.0, 120.0, 110.0};
  run.graph_build_passes = {warm_up_pass, job_wall_pass};

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_double_count_mid_build_gpu_wait_as_host_graph_build_bottleneck() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16", 262'144, 0, {}, 7000.0});
  advisor_fixture::finalize_run(run);

  // Build call wall = 12.24 ms, of which 11.89 ms was a blocking GPU wait
  // (11.50 ms productive GPU work + 0.39 ms sync bubble) and only 0.35 ms was
  // pure host CPU graph construction (~1.9% of 18.5 ms total GPU compute).
  GraphBuildPass job_wall_pass;
  job_wall_pass.pass_name = "job_wall";
  job_wall_pass.call_microseconds = {12'240.0, 12'240.0};
  job_wall_pass.mid_build_blocking_wait_count = 2;
  job_wall_pass.mid_build_blocking_wait_microseconds = 23'780.0;
  job_wall_pass.mid_build_gpu_busy_microseconds = 23'000.0;
  run.graph_build_passes = {job_wall_pass};

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "mid_graph_sync_during_build");
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 390.0, 1e-6);
  EXPECT_TRUE(findings[0].evidence.count("mid_build_gpu_busy_per_call_us") == 1);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_host_graph_build_bottleneck_and_rank_top_host_spans),
      TEST_CASE(should_flag_blocking_mid_graph_sync_during_build),
      TEST_CASE(should_ignore_warm_up_pass_and_fast_host_builds),
      TEST_CASE(should_not_double_count_mid_build_gpu_wait_as_host_graph_build_bottleneck),
  });
}
