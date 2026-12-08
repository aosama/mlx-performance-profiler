// Unit and Metal integration tests for command_buffer_fragmentation_rule and
// SubmissionRecord::command_buffers (#71).

#include "advisor_fixture.h"
#include "advisor_rules/command_buffer_fragmentation_rule.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "plan_advisor.h"
#include "submission_recorder.h"
#include "test_harness.h"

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
  evaluate_command_buffer_fragmentation_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_fragmented_eval_with_50_mb_forced_commits_and_serialize_buffers() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"G0", "GatherQMM", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16", 4'096, 0, {}, 1000.0});
  advisor_fixture::finalize_run(run);

  run.unsplit_submission_record.committed_command_buffer_count = 3;
  run.unsplit_submission_record.total_command_buffer_gap_microseconds = 180.0;
  run.unsplit_submission_record.command_buffers = {
      {0, 0.0, 20.0, 320.0, 20.0, 0.0, 64ULL * 1024 * 1024, "bound_input_bytes_exceeded"},
      {1, 310.0, 410.0, 710.0, 100.0, 90.0, 64ULL * 1024 * 1024, "bound_input_bytes_exceeded"},
      {2, 700.0, 800.0, 1000.0, 100.0, 90.0, 64ULL * 1024 * 1024, ""},
  };

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "command_buffer_fragmentation");
  EXPECT_TRUE(findings[0].evidence.at("forced_commit_count") == "2");
  EXPECT_NEAR(findings[0].estimated_savings_microseconds, 180.0, 1e-6);

  const JsonValue doc = parse_json(write_json(build_measurement_document(run)));
  const JsonValue& cbs = doc.at("job").at("command_buffers");
  EXPECT_NEAR(cbs.at("total_gap_us").as_number(), 180.0, 1e-6);
  EXPECT_TRUE(cbs.at("unsplit_buffers").as_array().size() == 3);
  EXPECT_TRUE(cbs.at("unsplit_buffers").as_array()[0].at("forced_commit_reason").as_string() ==
              "bound_input_bytes_exceeded");
}

void should_record_command_buffer_records_during_live_mlx_eval() {
  if (!install_submission_recorder()) {
    return;
  }
  const mlx::core::array lhs = mlx::core::ones({128, 128});
  const mlx::core::array rhs = mlx::core::ones({128, 128});
  mlx::core::eval({lhs, rhs});

  SubmissionRecordingScope scope;
  const mlx::core::array product = mlx::core::matmul(lhs, rhs);
  mlx::core::eval(product);
  const SubmissionRecord record = scope.finish_and_take_record();
  EXPECT_TRUE(record.committed_command_buffer_count >= 1);
  EXPECT_TRUE(!record.command_buffers.empty());
  EXPECT_TRUE(record.command_buffers[0].gpu_end_microseconds >=
              record.command_buffers[0].gpu_start_microseconds);
  EXPECT_TRUE(record.total_command_buffer_gap_microseconds >= 0.0);
}

// --- negative ---

void should_not_flag_single_unsplit_command_buffer() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"M0", "Matmul", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16", 262'144, 0, {}, 1000.0});
  advisor_fixture::finalize_run(run);
  run.unsplit_submission_record.committed_command_buffer_count = 1;
  run.unsplit_submission_record.command_buffers = {
      {0, 0.0, 15.0, 1015.0, 15.0, 0.0, 1024, ""},
  };

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_flag_overlapping_forced_commits_with_tiny_gap() {
  VariantMeasurement run;
  advisor_fixture::append_node(
      run, {"G0", "QuantizedMatmul", {2048, 512}, "[2048, 512]", "bfloat16",
            2ULL * 1024 * 1024, 0, {}, 7000.0});
  advisor_fixture::finalize_run(run);
  run.unsplit_submission_record.committed_command_buffer_count = 4;
  run.unsplit_submission_record.total_command_buffer_gap_microseconds = 52.6;
  run.unsplit_submission_record.command_buffers = {
      {0, 0.0, 148.5, 12011.5, 148.5, 0.0, 259'725'316, "bound_input_bytes_exceeded"},
      {1, 38.5, 7694.5, 13843.6, 7656.0, 0.0, 259'725'316, "bound_input_bytes_exceeded"},
      {2, 80.6, 13844.4, 14698.4, 13763.8, 0.75, 259'725'316, "bound_input_bytes_exceeded"},
      {3, 82.9, 14750.2, 14750.2, 14667.3, 51.85, 259'725'316, ""},
  };
  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_fragmented_eval_with_50_mb_forced_commits_and_serialize_buffers),
      TEST_CASE(should_record_command_buffer_records_during_live_mlx_eval),
      TEST_CASE(should_not_flag_single_unsplit_command_buffer),
      TEST_CASE(should_not_flag_overlapping_forced_commits_with_tiny_gap),
  });
}
