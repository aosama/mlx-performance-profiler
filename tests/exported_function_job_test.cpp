// Integration tests for profiling and comparing MLX exported functions
// (`.mlxfn` + `.safetensors`) on the real GPU via both the C++ module and
// the C API (#97).

#include "exported_function_job.h"
#include "json_value.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "test_harness.h"

#include "mlx/export.h"
#include "mlx/io.h"
#include "mlx/mlx.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace mlx::core;

std::string read_text_file(const std::string& file_path) {
  std::ifstream input_stream(file_path);
  return std::string(std::istreambuf_iterator<char>(input_stream), {});
}

// --- positive ---

void should_profile_exported_function_with_positional_and_keyword_inputs() {
  const fs::path work_dir = fs::temp_directory_path() / "mlx_perf_exported_fn_pos";
  fs::remove_all(work_dir);
  fs::create_directories(work_dir);

  const array activations = ones({16, 64}, float32);
  const array weights = ones({64, 64}, float32);
  const array bias = full({16, 64}, 0.5f, float32);
  eval({activations, weights, bias});

  const std::string mlxfn_path = (work_dir / "linear_bias.mlxfn").string();
  const std::string inputs_path = (work_dir / "linear_bias_inputs.safetensors").string();

  export_function(
      mlxfn_path,
      [](const Args& args, const Kwargs& kwargs) -> std::vector<array> {
        return {add(matmul(args[0], args[1]), kwargs.at("bias"))};
      },
      {activations, weights}, {{"bias", bias}});
  save_safetensors(inputs_path, {{"arg_0", activations}, {"arg_1", weights}, {"kw_bias", bias}});

  mlx_perf_set_console_output(0);
  mlx_perf_job_summary summary{};
  const int status = mlx_perf_profile_exported_function_to_report(
      mlxfn_path.c_str(), inputs_path.c_str(), "exported_linear", "Exported Linear",
      work_dir.c_str(), "linear_report", 0, &summary);
  EXPECT_TRUE(status == 0);
  EXPECT_TRUE(summary.executed_node_count >= 2);
  EXPECT_TRUE(summary.job_wall_median_us > 0.0);
  EXPECT_TRUE(fs::exists(work_dir / "linear_report.html"));
  EXPECT_TRUE(fs::exists(work_dir / "linear_report.json"));

  const mlx_perf::JsonValue measurement_doc =
      mlx_perf::parse_json_file((work_dir / "linear_report.json").string());
  EXPECT_TRUE(measurement_doc.at("variant_name").as_string() == "exported_linear");
  EXPECT_TRUE(measurement_doc.at("nodes").as_array().size() >= 2);
  EXPECT_TRUE(measurement_doc.at("logical_plan").at("logical_node_count").as_number() >= 1);

  fs::remove_all(work_dir);
}

void should_compare_two_exported_functions_and_write_comparison_bundle() {
  const fs::path work_dir = fs::temp_directory_path() / "mlx_perf_exported_fn_cmp";
  fs::remove_all(work_dir);
  fs::create_directories(work_dir);

  const array matrix_a = ones({32, 32}, float32);
  const array matrix_b = full({32, 32}, 2.0f, float32);
  eval({matrix_a, matrix_b});

  const std::string baseline_fn = (work_dir / "base.mlxfn").string();
  const std::string candidate_fn = (work_dir / "cand.mlxfn").string();
  const std::string shared_inputs = (work_dir / "inputs.safetensors").string();

  export_function(
      baseline_fn,
      [](const Args& args) -> std::vector<array> {
        return {add(matmul(args[0], args[1]), zeros({32, 32}, float32))};
      },
      {matrix_a, matrix_b});
  export_function(
      candidate_fn,
      [](const Args& args) -> std::vector<array> { return {matmul(args[0], args[1])}; },
      {matrix_a, matrix_b});
  save_safetensors(shared_inputs, {{"arg_0", matrix_a}, {"arg_1", matrix_b}});

  mlx_perf_set_console_output(0);
  mlx_perf_comparison_summary summary{};
  const int status = mlx_perf_compare_exported_functions_to_report(
      "base", baseline_fn.c_str(), shared_inputs.c_str(), "cand", candidate_fn.c_str(),
      shared_inputs.c_str(), "Exported Comparison", work_dir.c_str(), "cmp_bundle", 0, 1,
      &summary);
  EXPECT_TRUE(status == 0);
  EXPECT_TRUE(summary.job_wall.round_count == 12);
  EXPECT_TRUE(std::isfinite(summary.max_absolute_output_difference));
  EXPECT_TRUE(summary.max_absolute_output_difference < 1e-4);
  EXPECT_TRUE(fs::exists(work_dir / "cmp_bundle.html"));
  EXPECT_TRUE(fs::exists(work_dir / "cmp_bundle.json"));
  EXPECT_TRUE(read_text_file((work_dir / "cmp_bundle.html").string())
                  .find("\"hover_payloads_omitted\":true") != std::string::npos);

  fs::remove_all(work_dir);
}

// --- edge / boundary ---

void should_profile_zero_input_exported_function_without_safetensors_file() {
  const fs::path work_dir = fs::temp_directory_path() / "mlx_perf_exported_fn_zero";
  fs::remove_all(work_dir);
  fs::create_directories(work_dir);

  const std::string mlxfn_path = (work_dir / "no_args.mlxfn").string();
  export_function(
      mlxfn_path,
      [](const Args&) -> std::vector<array> {
        return {exp(ones({16, 16}, float32))};
      },
      Args{});

  mlx_perf_set_console_output(0);
  mlx_perf_job_summary summary{};
  const int status = mlx_perf_profile_exported_function_to_report(
      mlxfn_path.c_str(), nullptr, "zero_args", "Zero Args", work_dir.c_str(), "zero_report", 1,
      &summary);
  EXPECT_TRUE(status == 0);
  EXPECT_TRUE(summary.executed_node_count >= 1);
  EXPECT_TRUE(read_text_file((work_dir / "zero_report.html").string())
                  .find("\"hover_payloads_omitted\":true") != std::string::npos);

  fs::remove_all(work_dir);
}

// --- negative ---

void should_reject_missing_files_gapped_positional_keys_and_null_arguments() {
  const fs::path work_dir = fs::temp_directory_path() / "mlx_perf_exported_fn_neg";
  fs::remove_all(work_dir);
  fs::create_directories(work_dir);

  mlx_perf_set_console_output(0);
  // Null path rejected cleanly via C API error string.
  EXPECT_TRUE(mlx_perf_profile_exported_function_to_report(
                  nullptr, nullptr, "v", "t", work_dir.c_str(), "r", 0, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("null argument") != std::string::npos);

  // Missing .mlxfn rejected cleanly.
  EXPECT_TRUE(mlx_perf_profile_exported_function_to_report(
                  (work_dir / "missing.mlxfn").c_str(), nullptr, "v", "t", work_dir.c_str(), "r",
                  0, nullptr) != 0);
  EXPECT_TRUE(std::string(mlx_perf_last_error()).find("does not exist") != std::string::npos);

  // Non-contiguous positional keys (`arg_0`, `arg_2` without `arg_1`) rejected.
  const array sample = ones({4}, float32);
  eval(sample);
  const std::string gapped_inputs = (work_dir / "gapped.safetensors").string();
  save_safetensors(gapped_inputs, {{"arg_0", sample}, {"arg_2", sample}});
  bool threw_on_gap = false;
  try {
    (void)mlx_perf::load_exported_function_inputs(gapped_inputs);
  } catch (const std::invalid_argument& error) {
    threw_on_gap = std::string(error.what()).find("arg_1") != std::string::npos;
  }
  EXPECT_TRUE(threw_on_gap);

  fs::remove_all(work_dir);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_profile_exported_function_with_positional_and_keyword_inputs),
      TEST_CASE(should_compare_two_exported_functions_and_write_comparison_bundle),
      TEST_CASE(should_profile_zero_input_exported_function_without_safetensors_file),
      TEST_CASE(should_reject_missing_files_gapped_positional_keys_and_null_arguments),
  });
}
