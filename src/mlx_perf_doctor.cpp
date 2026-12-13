// mlx_perf_doctor: search standard local locations for prebuilt MLX prefixes,
// report each candidate's release against MLX_PERF_TESTED_MLX_VERSIONS, and
// print concrete configure commands (#98). Orchestration only.

#include "mlx_prefix_doctor.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argument_count, char** argument_values) {
  std::vector<std::string> search_paths = mlx_perf::default_mlx_prefix_search_paths();
  for (int arg_index = 1; arg_index < argument_count; ++arg_index) {
    search_paths.emplace_back(argument_values[arg_index]);
  }
  const mlx_perf::DoctorReport report =
      mlx_perf::run_mlx_prefix_doctor(search_paths, mlx_perf::default_tested_mlx_versions());
  std::printf("%s", mlx_perf::format_doctor_report(report).c_str());
  return report.recommended_prefix.empty() ? 1 : 0;
}
