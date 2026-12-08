// Unit and integration tests for round_profiler, round_profile_record,
// report_round_page, and the mlx_perf_round_* C API (#73).

#include "json_writer.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "report_round_page.h"
#include "round_profile_record.h"
#include "round_profiler.h"
#include "test_harness.h"

#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_summarize_overlapping_gpu_windows_idle_gaps_and_repeated_projections() {
  KernelDispatch heavy_lm_head;
  heavy_lm_head.kernel_function_name = "qmv_lm_head_bfloat16";
  heavy_lm_head.grid = {256, 1, 1};
  heavy_lm_head.threads_per_threadgroup = {256, 1, 1};

  RoundStageInput verify_stage;
  verify_stage.stage_name = "target_verify";
  verify_stage.start_microseconds = 0.0;
  verify_stage.end_microseconds = 500.0;
  verify_stage.submission_record.committed_command_buffer_count = 1;
  verify_stage.submission_record.command_buffer_windows = {{0.0010, 0.0014}};  // 400 µs
  verify_stage.kernel_dispatches = {heavy_lm_head};

  RoundStageInput draft_stage;
  draft_stage.stage_name = "mtp_draft";
  draft_stage.start_microseconds = 500.0;
  draft_stage.end_microseconds = 1000.0;
  draft_stage.submission_record.committed_command_buffer_count = 1;
  // Overlaps 100 µs with verify_stage ([0.0013, 0.0016] -> union [0.0010, 0.0016] = 600 µs).
  draft_stage.submission_record.command_buffer_windows = {{0.0013, 0.0016}};
  draft_stage.submission_record.blocking_wait_count = 1;
  draft_stage.submission_record.blocking_wait_microseconds = 180.0;
  draft_stage.kernel_dispatches = {heavy_lm_head};
  draft_stage.host_spans = {{"host_route_readback", 0.0, 90.0, 0}};

  const RoundProfileResult round_profile = summarize_round_stages(
      "speculative_round", 1000.0, {verify_stage, draft_stage}, {"Synthetic GPU", 32, 32768});
  EXPECT_NEAR(round_profile.total_gpu_busy_microseconds, 600.0, 1e-6);
  EXPECT_NEAR(round_profile.total_gpu_idle_microseconds, 400.0, 1e-6);
  EXPECT_NEAR(round_profile.gpu_utilization_share, 0.6, 1e-6);
  EXPECT_NEAR(round_profile.total_blocking_wait_microseconds, 180.0, 1e-6);
  EXPECT_TRUE(round_profile.repeated_projections.size() == 1);
  EXPECT_TRUE(round_profile.repeated_projections[0].kernel_function_name ==
              "qmv_lm_head_bfloat16");
  EXPECT_TRUE(round_profile.repeated_projections[0].stage_names.size() == 2);

  const JsonValue record = parse_json(write_json(build_round_profile_record(round_profile)));
  EXPECT_TRUE(record.at("kind").as_string() == "round_profile");
  EXPECT_TRUE(record.at("stages").as_array().size() == 2);
  EXPECT_TRUE(record.at("repeated_projections").as_array().size() == 1);

  const std::string html = build_round_report_document(round_profile, "Speculative Round");
  EXPECT_TRUE(html.find("target_verify") != std::string::npos);
  EXPECT_TRUE(html.find("qmv_lm_head_bfloat16") != std::string::npos);
}

void should_profile_live_multi_eval_round_through_c_api() {
  const mlx::core::array matrix_a = mlx::core::ones({64, 64});
  const mlx::core::array matrix_b = mlx::core::ones({64, 64});
  mlx::core::eval({matrix_a, matrix_b});

  mlx_perf_round* round = mlx_perf_round_create("live_multi_eval");
  EXPECT_TRUE(round != nullptr);
  EXPECT_TRUE(mlx_perf_round_begin_stage(round, "stage_one") == 0);
  mlx_perf_begin_host_span("prep_stage_one");
  const mlx::core::array first = mlx::core::matmul(matrix_a, matrix_b);
  mlx_perf_end_host_span();
  mlx::core::eval(first);
  EXPECT_TRUE(mlx_perf_round_end_stage(round) == 0);

  EXPECT_TRUE(mlx_perf_round_begin_stage(round, "stage_two") == 0);
  const mlx::core::array second = mlx::core::matmul(first, matrix_b);
  mlx::core::eval(second);
  EXPECT_TRUE(mlx_perf_round_end_stage(round) == 0);

  const std::filesystem::path output_dir =
      std::filesystem::temp_directory_path() / "mlx_perf_round_profiler_test";
  std::filesystem::create_directories(output_dir);
  mlx_perf_round_summary summary{};
  EXPECT_TRUE(mlx_perf_round_finish_to_report(
                  round, "Live Round", output_dir.string().c_str(), "round_out", &summary) == 0);
  EXPECT_TRUE(summary.stage_count == 2);
  EXPECT_TRUE(summary.round_wall_us > 0.0);
  EXPECT_TRUE(summary.command_buffer_count >= 2);
  EXPECT_TRUE(std::filesystem::exists(output_dir / "round_out.json"));
  EXPECT_TRUE(std::filesystem::exists(output_dir / "round_out.html"));
  std::filesystem::remove_all(output_dir);
  mlx_perf_round_destroy(round);
}

// --- edge / boundary & negative ---

void should_handle_empty_round_escape_html_and_reject_null_c_api_handles() {
  const RoundProfileResult empty = summarize_round_stages("empty", 0.0, {}, {});
  EXPECT_TRUE(empty.stages.empty());
  EXPECT_NEAR(empty.gpu_utilization_share, 0.0, 1e-9);
  const std::string html = build_round_report_document(empty, "Bad <script>");
  EXPECT_TRUE(html.find("<script>alert") == std::string::npos);
  EXPECT_TRUE(html.find("Bad &lt;script&gt;") != std::string::npos);

  EXPECT_TRUE(mlx_perf_round_begin_stage(nullptr, "s") != 0);
  EXPECT_TRUE(mlx_perf_round_end_stage(nullptr) != 0);
  EXPECT_TRUE(mlx_perf_round_finish_to_report(nullptr, "t", ".", "base", nullptr) != 0);
  mlx_perf_round_destroy(nullptr);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_summarize_overlapping_gpu_windows_idle_gaps_and_repeated_projections),
      TEST_CASE(should_profile_live_multi_eval_round_through_c_api),
      TEST_CASE(should_handle_empty_round_escape_html_and_reject_null_c_api_handles),
  });
}
