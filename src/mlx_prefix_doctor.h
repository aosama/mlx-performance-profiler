#pragma once

// MLX prefix doctor: one concern only — inspect known local locations for
// prebuilt MLX prefixes, read each candidate's MLX release, compare against
// MLX_PERF_TESTED_MLX_VERSIONS, and produce an actionable fix-it report (#98).
// Never reads MLX_PREFIX from the environment: suggests values, never binds them.

#include <string>
#include <vector>

namespace mlx_perf {

struct MlxPrefixCandidate {
  std::string prefix_path;
  std::string mlx_version;
  bool has_mlx_headers = false;
  bool has_mlx_c_headers = false;
  bool has_mlx_libraries = false;
  bool is_tested_release = false;
  std::string status_note;

  bool is_ready() const {
    return has_mlx_headers && has_mlx_c_headers && has_mlx_libraries && !mlx_version.empty();
  }
};

struct DoctorReport {
  std::vector<std::string> tested_mlx_versions;
  std::vector<MlxPrefixCandidate> candidates;
  std::string recommended_prefix;
  std::vector<std::string> fix_it_steps;
};

// Tested MLX releases compiled in from cmake/mlx_perf_mlx_prefix.cmake.
std::vector<std::string> default_tested_mlx_versions();

// Standard candidate locations (mlx-bridge native cache, Homebrew, common
// install directories). Never reads MLX_PREFIX from the environment.
std::vector<std::string> default_mlx_prefix_search_paths();

// Parses MAJOR.MINOR.PATCH from `<prefix>/include/mlx/version.h`, or empty if absent/malformed.
std::string read_mlx_prefix_version(const std::string& prefix_path);

// Evaluates a single candidate prefix directory against `tested_versions`.
MlxPrefixCandidate inspect_mlx_prefix(const std::string& prefix_path,
                                      const std::vector<std::string>& tested_versions);

// Scans each entry in `search_paths` along with its one-level child directories
// and `<child>/prefix` subdirectories, returning a ranked, deduplicated
// DoctorReport with actionable fix-it steps.
DoctorReport run_mlx_prefix_doctor(const std::vector<std::string>& search_paths,
                                   const std::vector<std::string>& tested_versions);

std::string format_doctor_report(const DoctorReport& doctor_report);

} // namespace mlx_perf
