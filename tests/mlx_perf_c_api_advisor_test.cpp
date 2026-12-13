// Unit and integration tests for C API Plan Advisor access (#103):
// mlx_perf_last_advisor_summary, mlx_perf_last_advisor_finding, and
// mlx_perf_profile_options advisor callback / summary output.

#include "c_api_advisor.h"
#include "json_value.h"
#include "mlx/c/array.h"
#include "mlx/c/ops.h"
#include "mlx/c/stream.h"
#include "mlx/c/vector.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "test_harness.h"

#include <cstddef>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

struct CapturedCFinding {
  std::string rule_id;
  std::string category;
  std::string kernel_family;
  int severity = 0;
  double estimated_savings_us = 0.0;
  uint64_t estimated_savings_bytes = 0;
  std::string title;
  std::string summary;
  std::string recommendation;
  size_t node_count = 0;
  int grouped = 0;
  size_t group_size = 0;
};

void record_finding_callback(const mlx_perf_advisor_finding* finding, void* payload) {
  auto* captured_findings = static_cast<std::vector<CapturedCFinding>*>(payload);
  CapturedCFinding copy;
  copy.rule_id = finding->rule_id;
  copy.category = finding->category;
  copy.kernel_family = finding->kernel_family;
  copy.severity = finding->severity;
  copy.estimated_savings_us = finding->estimated_savings_us;
  copy.estimated_savings_bytes = finding->estimated_savings_bytes;
  copy.title = finding->title;
  copy.summary = finding->summary;
  copy.recommendation = finding->recommendation;
  copy.node_count = finding->node_count;
  copy.grouped = finding->grouped;
  copy.group_size = finding->group_size;
  captured_findings->push_back(std::move(copy));
}

// Builds a graph with a trailing-row Slice after a wide Matmul + Add so the
// Plan Advisor reliably emits at least one finding (e.g. projection_pushdown).
int build_pushdown_job(mlx_vector_array fresh_outputs, void* /*payload*/) {
  const mlx_stream gpu_stream = mlx_default_gpu_stream_new();
  const int lhs_shape[3] = {1, 64, 256};
  const int rhs_shape[2] = {256, 512};
  mlx_array lhs = mlx_array_new();
  mlx_array rhs = mlx_array_new();
  mlx_ones(&lhs, lhs_shape, 3, MLX_FLOAT32, gpu_stream);
  mlx_ones(&rhs, rhs_shape, 2, MLX_FLOAT32, gpu_stream);
  mlx_array product = mlx_array_new();
  mlx_matmul(&product, lhs, rhs, gpu_stream);
  mlx_array shifted = mlx_array_new();
  mlx_add(&shifted, product, product, gpu_stream);
  const int start[3] = {0, 63, 0};
  const int stop[3] = {1, 64, 512};
  const int strides[3] = {1, 1, 1};
  mlx_array sliced = mlx_array_new();
  mlx_slice(&sliced, shifted, start, 3, stop, 3, strides, 3, gpu_stream);
  mlx_vector_array_append_value(fresh_outputs, sliced);
  mlx_array_free(lhs);
  mlx_array_free(rhs);
  mlx_array_free(product);
  mlx_array_free(shifted);
  mlx_array_free(sliced);
  mlx_stream_free(gpu_stream);
  return 0;
}

std::string read_file_text(const std::string& file_path) {
  std::ifstream input_stream(file_path);
  return std::string(std::istreambuf_iterator<char>(input_stream), {});
}

// --- positive ---

void should_surface_advisor_summary_and_findings_matching_json_output() {
  mlx_perf_set_console_output(0);
  mlx_perf_advisor_summary options_summary{};
  std::vector<CapturedCFinding> callback_findings;
  mlx_perf_profile_options profile_options{};
  profile_options.struct_size = sizeof(mlx_perf_profile_options);
  profile_options.advisor_finding_callback = record_finding_callback;
  profile_options.advisor_finding_callback_payload = &callback_findings;
  profile_options.advisor_summary_out = &options_summary;

  mlx_perf_job_summary job_summary{};
  const int status = mlx_perf_profile_to_measurements_with_options(
      build_pushdown_job, nullptr, "pushdown_job", ".", "c_api_advisor_test_out",
      &profile_options, &job_summary);
  mlx_perf_set_console_output(1);
  EXPECT_TRUE(status == 0);

  mlx_perf_advisor_summary queried_summary{};
  EXPECT_TRUE(mlx_perf_last_advisor_summary(&queried_summary) == 0);
  EXPECT_TRUE(queried_summary.advisor_finding_count == options_summary.advisor_finding_count);
  EXPECT_TRUE(queried_summary.grouped_finding_count == options_summary.grouped_finding_count);
  EXPECT_TRUE(queried_summary.high_impact_finding_count ==
              options_summary.high_impact_finding_count);
  EXPECT_TRUE(queried_summary.advisor_finding_count == callback_findings.size());

  const mlx_perf::JsonValue document =
      mlx_perf::parse_json(read_file_text("c_api_advisor_test_out.json"));
  const mlx_perf::JsonValue& advisor_json = document.at("advisor");
  const auto& json_findings = advisor_json.at("findings").as_array();
  EXPECT_TRUE(queried_summary.advisor_finding_count == json_findings.size());
  EXPECT_TRUE(queried_summary.grouped_finding_count ==
              static_cast<size_t>(advisor_json.at("grouped_finding_count").as_number()));
  EXPECT_TRUE(queried_summary.advisor_finding_count >= 1);

  for (size_t finding_index = 0; finding_index < json_findings.size(); ++finding_index) {
    mlx_perf_advisor_finding queried_finding{};
    EXPECT_TRUE(mlx_perf_last_advisor_finding(finding_index, &queried_finding) == 0);
    const mlx_perf::JsonValue& json_finding = json_findings[finding_index];
    EXPECT_TRUE(std::string(queried_finding.rule_id) == json_finding.at("rule_id").as_string());
    EXPECT_TRUE(std::string(queried_finding.category) == json_finding.at("category").as_string());
    EXPECT_TRUE(std::string(queried_finding.kernel_family) ==
                json_finding.at("kernel_family").as_string());
    EXPECT_TRUE(std::string(queried_finding.title) == json_finding.at("title").as_string());
    EXPECT_TRUE(queried_finding.grouped == (json_finding.at("grouped").as_bool() ? 1 : 0));
    EXPECT_TRUE(queried_finding.group_size ==
                static_cast<size_t>(json_finding.at("group_size").as_number()));
    EXPECT_TRUE(callback_findings[finding_index].rule_id == std::string(queried_finding.rule_id));
  }
}

void should_populate_advisor_snapshot_from_profile_to_report_and_clear_on_failure() {
  mlx_perf_set_console_output(0);
  mlx_perf_job_summary job_summary{};
  const int report_status = mlx_perf_profile_to_report(
      build_pushdown_job, nullptr, "report_job", "Pushdown Report", ".",
      "c_api_advisor_report_out", &job_summary);
  EXPECT_TRUE(report_status == 0);
  mlx_perf_advisor_summary report_summary{};
  EXPECT_TRUE(mlx_perf_last_advisor_summary(&report_summary) == 0);
  EXPECT_TRUE(report_summary.advisor_finding_count >= 1);

  // A subsequent failed profile call must clear stale findings from the prior run.
  const int failed_status = mlx_perf_profile_to_report(
      nullptr, nullptr, "bad_job", "Bad", ".", "unused_out", nullptr);
  mlx_perf_set_console_output(1);
  EXPECT_TRUE(failed_status != 0);
  mlx_perf_advisor_summary cleared_summary{};
  EXPECT_TRUE(mlx_perf_last_advisor_summary(&cleared_summary) == 0);
  EXPECT_TRUE(cleared_summary.advisor_finding_count == 0);
}

void should_publish_grouped_counts_and_severity_totals_from_snapshot() {
  mlx_perf::AdvisorFinding high_finding;
  high_finding.rule_id = "projection_pushdown";
  high_finding.category = "dead_work";
  high_finding.kernel_family = "QuantizedMatmul";
  high_finding.severity = mlx_perf::AdvisorSeverity::high_impact;
  high_finding.title = "Pushdown";
  high_finding.summary = "Summary";
  high_finding.recommendation = "Fix";
  high_finding.node_positions = {1, 2};
  high_finding.estimated_savings_microseconds = 900.0;
  high_finding.estimated_savings_bytes = 4096;

  mlx_perf::AdvisorFinding warning_one = high_finding;
  warning_one.rule_id = "serial_gpu_bubble";
  warning_one.kernel_family = "Add";
  warning_one.severity = mlx_perf::AdvisorSeverity::warning;
  warning_one.estimated_savings_microseconds = 80.0;

  mlx_perf::AdvisorFinding warning_two = warning_one;
  warning_two.node_positions = {3};
  warning_two.estimated_savings_microseconds = 60.0;

  mlx_perf_advisor_summary published_summary{};
  mlx_perf::publish_last_advisor_findings(
      {high_finding, warning_one, warning_two}, nullptr, &published_summary, nullptr, nullptr);
  EXPECT_TRUE(published_summary.advisor_finding_count == 3);
  EXPECT_TRUE(published_summary.grouped_finding_count == 2);
  EXPECT_TRUE(published_summary.high_impact_finding_count == 1);
  EXPECT_TRUE(published_summary.warning_finding_count == 2);
  EXPECT_TRUE(published_summary.info_finding_count == 0);

  mlx_perf_advisor_finding second_finding{};
  EXPECT_TRUE(mlx_perf_last_advisor_finding(1, &second_finding) == 0);
  EXPECT_TRUE(second_finding.severity == MLX_PERF_ADVISOR_SEVERITY_WARNING);
  EXPECT_TRUE(second_finding.grouped == 1);
  EXPECT_TRUE(second_finding.group_size == 2);
}

// --- edge / boundary ---

void should_return_zero_summary_when_no_findings_exist() {
  mlx_perf::clear_last_advisor_findings();
  mlx_perf_advisor_summary empty_summary{};
  EXPECT_TRUE(mlx_perf_last_advisor_summary(&empty_summary) == 0);
  EXPECT_TRUE(empty_summary.advisor_finding_count == 0);
  EXPECT_TRUE(empty_summary.grouped_finding_count == 0);
  EXPECT_TRUE(empty_summary.high_impact_finding_count == 0);

  mlx_perf_advisor_finding out_finding{};
  EXPECT_TRUE(mlx_perf_last_advisor_finding(0, &out_finding) != 0);
  EXPECT_TRUE(std::strlen(mlx_perf_last_error()) > 0);
}

void should_accept_older_profile_options_struct_size_without_advisor_fields() {
  mlx_perf_set_console_output(0);
  mlx_perf_profile_options legacy_options{};
  // Prefix ending at build_graph_for_round (the pre-#103 layout).
  legacy_options.struct_size = offsetof(mlx_perf_profile_options, advisor_finding_callback);
  mlx_perf_job_summary job_summary{};
  const int status = mlx_perf_profile_to_measurements_with_options(
      build_pushdown_job, nullptr, "legacy_opts", ".", "c_api_advisor_legacy_out",
      &legacy_options, &job_summary);
  mlx_perf_set_console_output(1);
  EXPECT_TRUE(status == 0);
}

// --- negative ---

void should_reject_null_outputs_and_out_of_range_finding_indices() {
  EXPECT_TRUE(mlx_perf_last_advisor_summary(nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("summary_out") != std::string::npos);

  EXPECT_TRUE(mlx_perf_last_advisor_finding(0, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("finding_out") != std::string::npos);

  mlx_perf_advisor_summary current_summary{};
  EXPECT_TRUE(mlx_perf_last_advisor_summary(&current_summary) == 0);
  mlx_perf_advisor_finding out_finding{};
  EXPECT_TRUE(mlx_perf_last_advisor_finding(current_summary.advisor_finding_count + 5,
                                            &out_finding) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("out of range") != std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_surface_advisor_summary_and_findings_matching_json_output),
      TEST_CASE(should_populate_advisor_snapshot_from_profile_to_report_and_clear_on_failure),
      TEST_CASE(should_publish_grouped_counts_and_severity_totals_from_snapshot),
      TEST_CASE(should_return_zero_summary_when_no_findings_exist),
      TEST_CASE(should_accept_older_profile_options_struct_size_without_advisor_fields),
      TEST_CASE(should_reject_null_outputs_and_out_of_range_finding_indices),
  });
}
