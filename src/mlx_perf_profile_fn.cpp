// Out-of-process CLI for profiling and comparing MLX exported functions
// (`.mlxfn` + `.safetensors`), designed to be invoked directly or from the
// optional Python wrapper in python/mlx_perf (#97, #14).

#include "mlx_perf/mlx_perf_c_api.h"

#include <cstdio>
#include <string>
#include <utility>

namespace {

void print_usage() {
  std::fprintf(
      stderr,
      "Usage:\n"
      "  mlx_perf_profile_fn profile --fn <path.mlxfn> [--inputs <inputs.safetensors>]\n"
      "      --out-dir <dir> --base <file_base> [--variant <name>] [--title <title>]\n"
      "      [--compact] [--quiet]\n"
      "  mlx_perf_profile_fn compare --baseline-fn <a.mlxfn> [--baseline-inputs <a.safetensors>]\n"
      "      [--baseline-name <name>] --candidate-fn <b.mlxfn> [--candidate-inputs <b.safetensors>]\n"
      "      [--candidate-name <name>] --out-dir <dir> --base <file_base> [--title <title>]\n"
      "      [--allow-different-outputs] [--compact] [--quiet]\n");
}

enum class FlagMatch { not_matched, matched, missing_value };

FlagMatch match_value_flag(const std::string& flag, const char* expected_flag, int argc,
                           char** argv, int& arg_index, std::string& target_value) {
  if (flag != expected_flag) {
    return FlagMatch::not_matched;
  }
  if (arg_index + 1 >= argc) {
    std::fprintf(stderr, "error: missing value for %s\n", expected_flag);
    return FlagMatch::missing_value;
  }
  target_value = argv[++arg_index];
  return FlagMatch::matched;
}

int run_profile_command(int argc, char** argv) {
  std::string mlxfn_path;
  std::string inputs_path;
  std::string output_directory = ".";
  std::string file_base = "profile";
  std::string variant_name = "exported";
  std::string report_title = "MLX Exported Function Profile";
  bool is_compact = false;
  bool is_quiet = false;

  const std::pair<const char*, std::string*> value_flags[] = {
      {"--fn", &mlxfn_path},         {"--inputs", &inputs_path},
      {"--out-dir", &output_directory}, {"--base", &file_base},
      {"--variant", &variant_name},  {"--title", &report_title},
  };
  for (int arg_index = 2; arg_index < argc; ++arg_index) {
    const std::string flag = argv[arg_index];
    bool is_handled = false;
    for (const auto& [expected_flag, target_ptr] : value_flags) {
      const FlagMatch match =
          match_value_flag(flag, expected_flag, argc, argv, arg_index, *target_ptr);
      if (match == FlagMatch::missing_value) return 2;
      if (match == FlagMatch::matched) { is_handled = true; break; }
    }
    if (is_handled) continue;
    if (flag == "--compact") { is_compact = true; continue; }
    if (flag == "--quiet") { is_quiet = true; continue; }
    std::fprintf(stderr, "error: unknown option %s\n", flag.c_str());
    return 2;
  }
  if (mlxfn_path.empty()) {
    std::fprintf(stderr, "error: --fn is required\n");
    return 2;
  }
  mlx_perf_set_console_output(is_quiet ? 0 : 1);
  mlx_perf_install_launch_recorder();
  const int status = mlx_perf_profile_exported_function_to_report(
      mlxfn_path.c_str(), inputs_path.empty() ? nullptr : inputs_path.c_str(),
      variant_name.c_str(), report_title.c_str(), output_directory.c_str(), file_base.c_str(),
      is_compact ? 1 : 0, nullptr);
  if (status != 0) {
    std::fprintf(stderr, "error: %s\n", mlx_perf_last_error());
    return 1;
  }
  return 0;
}

int run_compare_command(int argc, char** argv) {
  std::string baseline_name = "baseline";
  std::string baseline_fn;
  std::string baseline_inputs;
  std::string candidate_name = "candidate";
  std::string candidate_fn;
  std::string candidate_inputs;
  std::string output_directory = ".";
  std::string file_base = "compare";
  std::string report_title = "MLX Exported Function Comparison";
  bool allow_different_outputs = false;
  bool is_compact = false;
  bool is_quiet = false;

  const std::pair<const char*, std::string*> value_flags[] = {
      {"--baseline-fn", &baseline_fn},         {"--baseline-inputs", &baseline_inputs},
      {"--baseline-name", &baseline_name},     {"--candidate-fn", &candidate_fn},
      {"--candidate-inputs", &candidate_inputs}, {"--candidate-name", &candidate_name},
      {"--out-dir", &output_directory},        {"--base", &file_base},
      {"--title", &report_title},
  };
  for (int arg_index = 2; arg_index < argc; ++arg_index) {
    const std::string flag = argv[arg_index];
    bool is_handled = false;
    for (const auto& [expected_flag, target_ptr] : value_flags) {
      const FlagMatch match =
          match_value_flag(flag, expected_flag, argc, argv, arg_index, *target_ptr);
      if (match == FlagMatch::missing_value) return 2;
      if (match == FlagMatch::matched) { is_handled = true; break; }
    }
    if (is_handled) continue;
    if (flag == "--allow-different-outputs") { allow_different_outputs = true; continue; }
    if (flag == "--compact") { is_compact = true; continue; }
    if (flag == "--quiet") { is_quiet = true; continue; }
    std::fprintf(stderr, "error: unknown option %s\n", flag.c_str());
    return 2;
  }
  if (baseline_fn.empty() || candidate_fn.empty()) {
    std::fprintf(stderr, "error: --baseline-fn and --candidate-fn are required\n");
    return 2;
  }
  mlx_perf_set_console_output(is_quiet ? 0 : 1);
  mlx_perf_install_launch_recorder();
  const int status = mlx_perf_compare_exported_functions_to_report(
      baseline_name.c_str(), baseline_fn.c_str(),
      baseline_inputs.empty() ? nullptr : baseline_inputs.c_str(),
      candidate_name.c_str(), candidate_fn.c_str(),
      candidate_inputs.empty() ? nullptr : candidate_inputs.c_str(),
      report_title.c_str(), output_directory.c_str(), file_base.c_str(),
      allow_different_outputs ? 1 : 0, is_compact ? 1 : 0, nullptr);
  if (status != 0) {
    std::fprintf(stderr, "error: %s\n", mlx_perf_last_error());
    return 1;
  }
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 2;
  }
  const std::string subcommand = argv[1];
  if (subcommand == "--help" || subcommand == "-h") {
    print_usage();
    return 0;
  }
  if (subcommand == "profile") {
    return run_profile_command(argc, argv);
  }
  if (subcommand == "compare") {
    return run_compare_command(argc, argv);
  }
  std::fprintf(stderr, "error: unknown subcommand %s\n", subcommand.c_str());
  print_usage();
  return 2;
}
