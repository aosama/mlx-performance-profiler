// CLI analyzer for before-vs-after profile diff (#74) and multi-row scaling
// audit (#79): mlx_perf_diff <baseline.json> <candidate.json> [--output-dir DIR]
// [--multi-row-audit --base-rows 1 --wide-rows 4]

#include "json_writer.h"
#include "multi_row_scaling_audit.h"
#include "profile_diff.h"
#include "profile_diff_record.h"
#include "report_multi_row_audit_section.h"
#include "report_profile_diff_page.h"
#include "report_writer.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage() {
  std::cerr << "Usage: mlx_perf_diff <baseline.json> <candidate.json> "
            << "[--output-dir DIR] [--base-name NAME] [--multi-row-audit] "
            << "[--base-rows N] [--wide-rows N]\n";
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    print_usage();
    return 2;
  }
  const std::string baseline_path = argv[1];
  const std::string candidate_path = argv[2];
  std::string output_dir = ".";
  std::string base_name = "profile_diff";
  bool multi_row_mode = false;
  mlx_perf::MultiRowAuditOptions audit_options;

  for (int arg_index = 3; arg_index < argc; ++arg_index) {
    const std::string arg = argv[arg_index];
    if (arg == "--output-dir" && arg_index + 1 < argc) {
      output_dir = argv[++arg_index];
    } else if (arg == "--base-name" && arg_index + 1 < argc) {
      base_name = argv[++arg_index];
    } else if (arg == "--multi-row-audit") {
      multi_row_mode = true;
    } else if (arg == "--base-rows" && arg_index + 1 < argc) {
      audit_options.base_row_count = std::atoi(argv[++arg_index]);
    } else if (arg == "--wide-rows" && arg_index + 1 < argc) {
      audit_options.wide_row_count = std::atoi(argv[++arg_index]);
    } else {
      print_usage();
      return 2;
    }
  }

  try {
    const std::string out_prefix = output_dir + "/" + base_name;
    if (multi_row_mode) {
      const mlx_perf::MultiRowScalingAuditResult audit =
          mlx_perf::audit_multi_row_scaling_documents(
              mlx_perf::parse_json_file(baseline_path),
              mlx_perf::parse_json_file(candidate_path), audit_options);
      if (!mlx_perf::write_text_file(
              out_prefix + ".json",
              mlx_perf::write_json(mlx_perf::build_multi_row_audit_record(audit))) ||
          !mlx_perf::write_text_file(
              out_prefix + ".html",
              mlx_perf::build_multi_row_audit_report_document(audit, "Multi-Row Scaling Audit"))) {
        throw std::runtime_error("failed to write multi-row audit files to " + output_dir);
      }
      std::cout << "Multi-row audit findings: " << audit.findings.size() << "\n";
    } else {
      const mlx_perf::ProfileDiffResult diff_result =
          mlx_perf::diff_measurement_files(baseline_path, candidate_path);
      if (!mlx_perf::write_text_file(
              out_prefix + ".json",
              mlx_perf::write_json(mlx_perf::build_profile_diff_record(diff_result))) ||
          !mlx_perf::write_text_file(
              out_prefix + ".html",
              mlx_perf::build_profile_diff_report_document(diff_result, "Profile Diff Report")) ||
          !mlx_perf::write_text_file(
              out_prefix + ".md", mlx_perf::build_profile_diff_markdown(diff_result))) {
        throw std::runtime_error("failed to write profile diff files to " + output_dir);
      }
      std::cout << mlx_perf::build_profile_diff_markdown(diff_result);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "mlx_perf_diff: " << error.what() << "\n";
    return 1;
  }
}
