// Unit tests for profile_diff, profile_diff_record, report_profile_diff_page,
// and mlx_perf_diff_measurement_files (#74). Pure — no GPU.

#include "json_writer.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "profile_diff.h"
#include "profile_diff_record.h"
#include "report_profile_diff_page.h"
#include "report_writer.h"
#include "test_harness.h"

#include <filesystem>
#include <string>

namespace {

using namespace mlx_perf;

JsonValue make_measurement_json(const std::string& variant,
                                double job_wall_us,
                                double gpu_exec_us,
                                int node_count,
                                int cb_count,
                                double matmul_us,
                                double norm_us,
                                bool include_advisor,
                                const std::string& advisor_rule_id = "") {
  JsonValue::Array op_totals;
  op_totals.push_back(JsonValue(JsonValue::Object{
      {"op_name", json_text("QuantizedMatmul")},
      {"kernel_name", json_text("qmv_proj")},
      {"output_shape", json_text("[1, 1, 2048]")},
      {"output_dtype", json_text("bfloat16")},
      {"node_count", json_number(40)},
      {"total_compute_us", json_number(matmul_us)},
      {"data_and_arithmetic", JsonValue(JsonValue::Object{
                                  {"data_movement_share", json_number(0.75)},
                                  {"arithmetic_share", json_number(0.10)}})}}));
  op_totals.push_back(JsonValue(JsonValue::Object{
      {"op_name", json_text("RMSNorm")},
      {"kernel_name", json_text("rmsnorm")},
      {"output_shape", json_text("[1, 1, 2048]")},
      {"output_dtype", json_text("bfloat16")},
      {"node_count", json_number(40)},
      {"total_compute_us", json_number(norm_us)}}));

  JsonValue::Object doc{
      {"schema_version", json_number(2)},
      {"variant", json_text(variant)},
      {"job", JsonValue(JsonValue::Object{
                  {"job_wall_median_us", json_number(job_wall_us)},
                  {"measured_gpu_execution_us", json_number(gpu_exec_us)},
                  {"cross_stream_stall_us", json_number(10.0)},
                  {"executed_node_count", json_number(node_count)},
                  {"command_buffers",
                   JsonValue(JsonValue::Object{{"observed_command_buffer_count", json_number(cb_count)}})}})},
      {"operation_totals", JsonValue(std::move(op_totals))}};
  if (include_advisor) {
    JsonValue::Array findings;
    if (!advisor_rule_id.empty()) {
      findings.push_back(JsonValue(JsonValue::Object{
          {"rule_id", json_text(advisor_rule_id)},
          {"title", json_text("Finding " + advisor_rule_id)},
          {"severity", json_text("high_impact")},
          {"estimated_savings_us", json_number(400.0)}}));
    }
    doc["advisor"] = JsonValue(JsonValue::Object{{"findings", JsonValue(std::move(findings))}});
  }
  return JsonValue(std::move(doc));
}

// --- positive ---

void should_detect_clear_win_downstream_regression_and_advisor_diff() {
  const JsonValue baseline =
      make_measurement_json("baseline", 5000.0, 4800.0, 200, 3, 4000.0, 300.0, true, "sibling_fusion");
  const JsonValue candidate =
      make_measurement_json("candidate", 4200.0, 4000.0, 140, 1, 3000.0, 520.0, true, "new_cliff");

  const ProfileDiffResult diff = diff_measurement_documents(baseline, candidate);
  EXPECT_TRUE(diff.overall_verdict == ProfileDiffVerdict::faster);
  EXPECT_NEAR(diff.job_wall_microseconds.delta_value, -800.0, 1e-6);
  EXPECT_TRUE(diff.executed_node_count_delta == -60);
  EXPECT_TRUE(diff.command_buffer_count_delta == -2);
  EXPECT_TRUE(diff.improved_groups.size() == 1);
  EXPECT_TRUE(diff.regressed_groups.size() == 1);
  EXPECT_TRUE(diff.regressed_groups[0].op_name == "RMSNorm");
  EXPECT_TRUE(diff.resolved_findings.size() == 1);
  EXPECT_TRUE(diff.new_findings.size() == 1);

  const JsonValue record = parse_json(write_json(build_profile_diff_record(diff)));
  EXPECT_TRUE(record.at("kind").as_string() == "profile_diff");
  EXPECT_TRUE(record.at("overall_verdict").as_string() == "faster");

  const std::string html = build_profile_diff_report_document(diff, "Wave 4 Diff");
  EXPECT_TRUE(html.find("RMSNorm") != std::string::npos);
  EXPECT_TRUE(build_profile_diff_markdown(diff).find("faster") != std::string::npos);
}

void should_run_c_api_diff_on_files_and_clean_up() {
  const std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "mlx_perf_profile_diff_test";
  std::filesystem::create_directories(temp_dir);
  const std::string base_path = (temp_dir / "base.json").string();
  const std::string cand_path = (temp_dir / "cand.json").string();
  write_text_file(base_path, write_json(make_measurement_json("base", 2000.0, 1800.0, 80, 2, 1500.0, 200.0, false)));
  write_text_file(cand_path, write_json(make_measurement_json("cand", 1500.0, 1300.0, 60, 1, 1000.0, 200.0, false)));

  mlx_perf_profile_diff_summary summary{};
  EXPECT_TRUE(mlx_perf_diff_measurement_files(base_path.c_str(), cand_path.c_str(), "C API Diff",
                                              temp_dir.string().c_str(), "diff_out", 0.0, 0.0,
                                              &summary) == 0);
  EXPECT_TRUE(summary.overall_verdict == -1);
  EXPECT_TRUE(summary.improved_group_count == 1);
  EXPECT_TRUE(std::filesystem::exists(temp_dir / "diff_out.json"));
  EXPECT_TRUE(std::filesystem::exists(temp_dir / "diff_out.html"));
  EXPECT_TRUE(std::filesystem::exists(temp_dir / "diff_out.md"));
  std::filesystem::remove_all(temp_dir);
}

// --- edge / boundary & negative ---

void should_classify_within_noise_as_unchanged_and_reject_bad_schema() {
  const JsonValue baseline =
      make_measurement_json("base", 5000.0, 4800.0, 100, 1, 4000.0, 300.0, false);
  const JsonValue candidate =
      make_measurement_json("cand", 5010.0, 4815.0, 100, 1, 4010.0, 305.0, false);
  const ProfileDiffResult diff = diff_measurement_documents(baseline, candidate);
  EXPECT_TRUE(diff.overall_verdict == ProfileDiffVerdict::unchanged);
  EXPECT_TRUE(diff.regressed_groups.empty());

  const JsonValue wrong_version = JsonValue(JsonValue::Object{
      {"schema_version", json_number(1)}, {"job", JsonValue(JsonValue::Object{})}});
  bool threw = false;
  try {
    (void)diff_measurement_documents(wrong_version, candidate);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

void should_read_schema_v2_nested_job_wall_array_shapes_and_top_level_shares() {
  auto make_v2 = [](const std::string& variant, double wall_median, double add_small,
                    double add_large, double data_share) {
    JsonValue::Array totals;
    totals.push_back(JsonValue(JsonValue::Object{
        {"op_name", json_text("Add")},
        {"kernel_name", JsonValue()},
        {"output_shape", JsonValue(JsonValue::Array{json_number(256), json_number(1024)})},
        {"output_dtype", json_text("float32")},
        {"node_count", json_number(1)},
        {"total_compute_us", json_number(add_small)},
        {"data_movement_share", json_number(data_share)},
        {"arithmetic_share", JsonValue()}}));
    totals.push_back(JsonValue(JsonValue::Object{
        {"op_name", json_text("Add")},
        {"kernel_name", JsonValue()},
        {"output_shape", JsonValue(JsonValue::Array{json_number(2048), json_number(1024)})},
        {"output_dtype", json_text("float32")},
        {"node_count", json_number(1)},
        {"total_compute_us", json_number(add_large)},
        {"data_movement_share", json_number(0.8)},
        {"arithmetic_share", json_number(0.0)}}));
    return JsonValue(JsonValue::Object{
        {"schema_version", json_number(2)},
        {"variant", json_text(variant)},
        {"job", JsonValue(JsonValue::Object{
                    {"job_wall_us", JsonValue(JsonValue::Object{
                                        {"median", json_number(wall_median)},
                                        {"min", json_number(wall_median - 10.0)},
                                        {"max", json_number(wall_median + 10.0)}})},
                    {"measured_gpu_execution_us", json_number(add_small + add_large)},
                    {"executed_node_count", json_number(2)}})},
        {"operation_totals", JsonValue(std::move(totals))}});
  };
  const ProfileDiffResult diff =
      diff_measurement_documents(make_v2("eager", 600.0, 20.0, 120.0, 0.5),
                                 make_v2("compiled", 450.0, 15.0, 60.0, 0.4));
  EXPECT_TRUE(diff.job_wall_microseconds.has_relative_change);
  EXPECT_NEAR(diff.job_wall_microseconds.baseline_value, 600.0, 1e-6);
  EXPECT_NEAR(diff.job_wall_microseconds.candidate_value, 450.0, 1e-6);
  EXPECT_NEAR(diff.job_wall_microseconds.delta_value, -150.0, 1e-6);
  EXPECT_NEAR(diff.job_wall_microseconds.relative_change, -0.25, 1e-6);
  EXPECT_TRUE(diff.operation_groups.size() == 2);
  EXPECT_TRUE(diff.operation_groups[0].output_shape == "[2048, 1024]");
  EXPECT_TRUE(diff.operation_groups[1].output_shape == "[256, 1024]");
  EXPECT_NEAR(diff.operation_groups[1].baseline_data_movement_share, 0.5, 1e-6);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_detect_clear_win_downstream_regression_and_advisor_diff),
      TEST_CASE(should_run_c_api_diff_on_files_and_clean_up),
      TEST_CASE(should_classify_within_noise_as_unchanged_and_reject_bad_schema),
      TEST_CASE(should_read_schema_v2_nested_job_wall_array_shapes_and_top_level_shares),
  });
}
