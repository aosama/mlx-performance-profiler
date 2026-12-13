// Unit tests for mlx_prefix_doctor and the mlx_perf_doctor C API (#98).
// Uses synthetic temporary directories; no GPU required.

#include "mlx_perf/mlx_perf_c_api.h"
#include "mlx_prefix_doctor.h"
#include "test_harness.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace mlx_perf;

void write_file_text(const fs::path& file_path, const std::string& content) {
  fs::create_directories(file_path.parent_path());
  std::ofstream output_stream(file_path);
  output_stream << content;
}

fs::path create_synthetic_prefix(const fs::path& root_dir,
                                 const std::string& version_header_content,
                                 bool include_c_headers,
                                 bool include_libraries) {
  write_file_text(root_dir / "include/mlx/mlx.h", "// mlx\n");
  if (!version_header_content.empty()) {
    write_file_text(root_dir / "include/mlx/version.h", version_header_content);
  }
  if (include_c_headers) {
    write_file_text(root_dir / "include/mlx/c/vector.h", "// mlx-c\n");
  }
  if (include_libraries) {
    write_file_text(root_dir / "lib/libmlx.a", "stub");
    write_file_text(root_dir / "lib/libmlxc.a", "stub");
  }
  return root_dir;
}

// --- positive ---

void should_discover_tested_prefix_and_recommend_it_over_untested() {
  const fs::path scratch_root = fs::temp_directory_path() / "mlx_perf_doctor_test_positive";
  fs::remove_all(scratch_root);
  create_synthetic_prefix(
      scratch_root / "untested/prefix",
      "#define MLX_VERSION_MAJOR 0\n#define MLX_VERSION_MINOR 99\n#define MLX_VERSION_PATCH 0\n",
      true, true);
  const fs::path tested_prefix = create_synthetic_prefix(
      scratch_root / "tested/prefix",
      "#define MLX_VERSION_MAJOR 0\n#define MLX_VERSION_MINOR 32\n#define MLX_VERSION_PATCH 5\n",
      true, true);

  const DoctorReport report =
      run_mlx_prefix_doctor({scratch_root.string()}, {"0.32.4", "0.32.5"});
  EXPECT_TRUE(report.candidates.size() == 2);
  EXPECT_TRUE(report.candidates[0].mlx_version == "0.32.5");
  EXPECT_TRUE(report.candidates[0].is_tested_release);
  EXPECT_TRUE(report.candidates[1].mlx_version == "0.99.0");
  EXPECT_TRUE(!report.candidates[1].is_tested_release);
  EXPECT_TRUE(report.recommended_prefix == tested_prefix.lexically_normal().string());

  const std::string formatted = format_doctor_report(report);
  EXPECT_TRUE(formatted.find("-DMLX_PREFIX=" + report.recommended_prefix) != std::string::npos);
  EXPECT_TRUE(formatted.find("ready (tested release)") != std::string::npos);
  EXPECT_TRUE(formatted.find("ready (untested release)") != std::string::npos);

  mlx_perf_doctor_summary c_summary{};
  char report_buffer[4096];
  EXPECT_TRUE(mlx_perf_doctor(scratch_root.c_str(), &c_summary, report_buffer,
                              sizeof(report_buffer)) == 0);
  EXPECT_TRUE(c_summary.candidate_count >= 2);
  EXPECT_TRUE(c_summary.tested_candidate_count >= 1);
  EXPECT_TRUE(c_summary.has_recommended_prefix == 1);
  EXPECT_TRUE(std::string(report_buffer).find("mlx_perf doctor") != std::string::npos);
  fs::remove_all(scratch_root);
}

// --- edge / boundary ---

void should_flag_incomplete_prefix_and_truncate_small_c_buffer_safely() {
  const fs::path scratch_root = fs::temp_directory_path() / "mlx_perf_doctor_test_edge";
  fs::remove_all(scratch_root);
  const fs::path incomplete_prefix = create_synthetic_prefix(
      scratch_root / "no_libs",
      "#define MLX_VERSION_MAJOR 0\n#define MLX_VERSION_MINOR 32\n#define MLX_VERSION_PATCH 5\n",
      true, false);

  const MlxPrefixCandidate inspected =
      inspect_mlx_prefix(incomplete_prefix.string(), {"0.32.4", "0.32.5"});
  EXPECT_TRUE(inspected.has_mlx_headers);
  EXPECT_TRUE(inspected.has_mlx_c_headers);
  EXPECT_TRUE(!inspected.has_mlx_libraries);
  EXPECT_TRUE(!inspected.is_ready());
  EXPECT_TRUE(inspected.status_note.find("libmlxc") != std::string::npos);

  char tiny_buffer[16];
  std::memset(tiny_buffer, 'X', sizeof(tiny_buffer));
  EXPECT_TRUE(mlx_perf_doctor(scratch_root.c_str(), nullptr, tiny_buffer, sizeof(tiny_buffer)) == 0);
  EXPECT_TRUE(tiny_buffer[sizeof(tiny_buffer) - 1] == '\0');
  EXPECT_TRUE(std::strlen(tiny_buffer) == sizeof(tiny_buffer) - 1);
  fs::remove_all(scratch_root);
}

// --- negative ---

void should_handle_missing_directories_and_malformed_version_header() {
  const fs::path scratch_root = fs::temp_directory_path() / "mlx_perf_doctor_test_negative";
  fs::remove_all(scratch_root);
  const DoctorReport empty_report =
      run_mlx_prefix_doctor({(scratch_root / "does_not_exist").string()}, {"0.32.4", "0.32.5"});
  EXPECT_TRUE(empty_report.candidates.empty());
  EXPECT_TRUE(empty_report.recommended_prefix.empty());
  EXPECT_TRUE(!empty_report.fix_it_steps.empty());

  const fs::path bad_version_prefix = create_synthetic_prefix(
      scratch_root / "bad_version", "#define MLX_VERSION_MAJOR 0\n", true, true);
  const MlxPrefixCandidate bad_candidate =
      inspect_mlx_prefix(bad_version_prefix.string(), {"0.32.4", "0.32.5"});
  EXPECT_TRUE(bad_candidate.mlx_version.empty());
  EXPECT_TRUE(!bad_candidate.is_ready());
  EXPECT_TRUE(bad_candidate.status_note.find("version.h") != std::string::npos);
  fs::remove_all(scratch_root);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_discover_tested_prefix_and_recommend_it_over_untested),
      TEST_CASE(should_flag_incomplete_prefix_and_truncate_small_c_buffer_safely),
      TEST_CASE(should_handle_missing_directories_and_malformed_version_header),
  });
}
