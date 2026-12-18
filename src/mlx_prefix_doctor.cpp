#include "mlx_prefix_doctor.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

namespace mlx_perf {
namespace {

namespace fs = std::filesystem;

#ifndef MLX_PERF_TESTED_MLX_VERSIONS_CSV
#define MLX_PERF_TESTED_MLX_VERSIONS_CSV "0.32.4,0.32.5,0.33.0"
#endif

std::vector<std::string> split_csv(const std::string& csv_text) {
  std::vector<std::string> entries;
  std::stringstream stream(csv_text);
  std::string entry;
  while (std::getline(stream, entry, ',')) {
    if (!entry.empty()) {
      entries.push_back(entry);
    }
  }
  return entries;
}

bool has_any_existing_file(const fs::path& directory,
                           const std::vector<std::string>& relative_paths) {
  std::error_code status_error;
  for (const std::string& relative_path : relative_paths) {
    if (fs::exists(directory / relative_path, status_error)) {
      return true;
    }
  }
  return false;
}

std::string build_status_note(const MlxPrefixCandidate& candidate) {
  if (!candidate.has_mlx_headers) {
    return "missing include/mlx/mlx.h";
  }
  if (!candidate.has_mlx_c_headers) {
    return "missing include/mlx/c/vector.h (MLX-C headers required)";
  }
  if (!candidate.has_mlx_libraries) {
    return "missing lib/libmlx.* or lib/libmlxc.a";
  }
  if (candidate.mlx_version.empty()) {
    return "cannot parse MLX version from include/mlx/version.h";
  }
  return candidate.is_tested_release ? "ready (tested release)" : "ready (untested release)";
}

void collect_candidate_paths(const std::string& search_path,
                             std::vector<std::string>& discovered_paths,
                             std::set<std::string>& seen_paths) {
  std::error_code fs_error;
  const fs::path root_path(search_path);
  if (!fs::exists(root_path, fs_error) || !fs::is_directory(root_path, fs_error)) {
    return;
  }
  auto add_if_prefix = [&](const fs::path& candidate_path) {
    if (fs::exists(candidate_path / "include/mlx/mlx.h", fs_error) ||
        fs::exists(candidate_path / "include/mlx/version.h", fs_error)) {
      const std::string normalized = candidate_path.lexically_normal().string();
      if (seen_paths.insert(normalized).second) {
        discovered_paths.push_back(normalized);
      }
    }
  };
  add_if_prefix(root_path);
  for (const fs::directory_entry& child : fs::directory_iterator(root_path, fs_error)) {
    if (!child.is_directory(fs_error)) {
      continue;
    }
    add_if_prefix(child.path());
    add_if_prefix(child.path() / "prefix");
  }
}

std::string join_versions(const std::vector<std::string>& versions) {
  std::ostringstream versions_text;
  for (std::size_t version_index = 0; version_index < versions.size(); ++version_index) {
    if (version_index > 0) {
      versions_text << ", ";
    }
    versions_text << versions[version_index];
  }
  return versions_text.str();
}

bool candidate_ranks_ahead(const MlxPrefixCandidate& left, const MlxPrefixCandidate& right) {
  if (left.is_ready() != right.is_ready()) {
    return left.is_ready();
  }
  if (left.is_tested_release != right.is_tested_release) {
    return left.is_tested_release;
  }
  if (left.mlx_version != right.mlx_version) {
    return left.mlx_version > right.mlx_version;
  }
  return left.prefix_path < right.prefix_path;
}

} // namespace

std::vector<std::string> default_tested_mlx_versions() {
  return split_csv(MLX_PERF_TESTED_MLX_VERSIONS_CSV);
}

std::vector<std::string> default_mlx_prefix_search_paths() {
  std::vector<std::string> search_paths;
  if (const char* home_dir = std::getenv("HOME"); home_dir != nullptr && home_dir[0] != '\0') {
    const fs::path home_path(home_dir);
    search_paths.push_back((home_path / ".cache/mlx-bridge/native").string());
    search_paths.push_back((home_path / ".local").string());
  }
  search_paths.push_back("/opt/homebrew");
  search_paths.push_back("/usr/local");
  search_paths.push_back("build/mlx-prefix");
  search_paths.push_back("../mlx/build/install");
  return search_paths;
}

std::string read_mlx_prefix_version(const std::string& prefix_path) {
  const fs::path version_header = fs::path(prefix_path) / "include/mlx/version.h";
  std::ifstream input_stream(version_header);
  if (!input_stream.is_open()) {
    return std::string();
  }
  std::ostringstream header_stream;
  header_stream << input_stream.rdbuf();
  const std::string header_text = header_stream.str();

  auto match_part = [&](const char* macro_name) -> std::string {
    const std::regex pattern(std::string("#define\\s+") + macro_name + "\\s+([0-9]+)");
    std::smatch match;
    return std::regex_search(header_text, match, pattern) ? match[1].str() : std::string();
  };
  const std::string major = match_part("MLX_VERSION_MAJOR");
  const std::string minor = match_part("MLX_VERSION_MINOR");
  const std::string patch = match_part("MLX_VERSION_PATCH");
  if (major.empty() || minor.empty() || patch.empty()) {
    return std::string();
  }
  return major + "." + minor + "." + patch;
}

MlxPrefixCandidate inspect_mlx_prefix(const std::string& prefix_path,
                                      const std::vector<std::string>& tested_versions) {
  MlxPrefixCandidate candidate;
  candidate.prefix_path = prefix_path;
  const fs::path root(prefix_path);
  std::error_code fs_error;
  candidate.has_mlx_headers = fs::exists(root / "include/mlx/mlx.h", fs_error);
  candidate.has_mlx_c_headers = fs::exists(root / "include/mlx/c/vector.h", fs_error);
  const bool has_mlx_lib =
      has_any_existing_file(root, {"lib/libmlx.a", "lib/libmlx.dylib", "lib/libmlx.so"});
  const bool has_mlxc_lib =
      has_any_existing_file(root, {"lib/libmlxc.a", "lib/libmlxc.dylib", "lib/libmlxc.so"});
  candidate.has_mlx_libraries = has_mlx_lib && has_mlxc_lib;
  candidate.mlx_version = read_mlx_prefix_version(prefix_path);
  candidate.is_tested_release =
      !candidate.mlx_version.empty() &&
      std::find(tested_versions.begin(), tested_versions.end(), candidate.mlx_version) !=
          tested_versions.end();
  candidate.status_note = build_status_note(candidate);
  return candidate;
}

DoctorReport run_mlx_prefix_doctor(const std::vector<std::string>& search_paths,
                                   const std::vector<std::string>& tested_versions) {
  DoctorReport report;
  report.tested_mlx_versions = tested_versions;
  std::vector<std::string> candidate_paths;
  std::set<std::string> seen_paths;
  for (const std::string& search_path : search_paths) {
    collect_candidate_paths(search_path, candidate_paths, seen_paths);
  }
  for (const std::string& candidate_path : candidate_paths) {
    report.candidates.push_back(inspect_mlx_prefix(candidate_path, tested_versions));
  }
  std::sort(report.candidates.begin(), report.candidates.end(), candidate_ranks_ahead);
  for (const MlxPrefixCandidate& candidate : report.candidates) {
    if (candidate.is_ready()) {
      report.recommended_prefix = candidate.prefix_path;
      break;
    }
  }
  if (!report.recommended_prefix.empty()) {
    report.fix_it_steps.push_back(
        "Configure with: cmake -S . -B build -DMLX_PREFIX=" + report.recommended_prefix);
  } else {
    report.fix_it_steps.push_back(
        "No ready MLX + MLX-C prefix was found. Build or install a tested MLX release (" +
        join_versions(tested_versions) +
        ") containing include/mlx/, include/mlx/c/, lib/libmlx.a, and lib/libmlxc.a.");
    report.fix_it_steps.push_back(
        "Then configure with: cmake -S . -B build -DMLX_PREFIX=/path/to/mlx/prefix");
  }
  return report;
}

std::string format_doctor_report(const DoctorReport& doctor_report) {
  std::ostringstream report_text;
  report_text << "mlx_perf doctor (tested MLX releases: "
              << join_versions(doctor_report.tested_mlx_versions) << ")\n";
  if (doctor_report.candidates.empty()) {
    report_text << "  found: no MLX prefixes in standard search locations\n";
  } else {
    report_text << "  discovered prefixes:\n";
    for (const MlxPrefixCandidate& candidate : doctor_report.candidates) {
      const std::string version_text =
          candidate.mlx_version.empty() ? "unknown" : candidate.mlx_version;
      report_text << "    - " << candidate.prefix_path << "  [MLX " << version_text << "]  "
                  << candidate.status_note << "\n";
    }
  }
  report_text << "  next steps:\n";
  for (const std::string& step : doctor_report.fix_it_steps) {
    report_text << "    * " << step << "\n";
  }
  return report_text.str();
}

} // namespace mlx_perf
