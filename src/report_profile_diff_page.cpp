#include "report_profile_diff_page.h"

#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

std::string format_signed_percent(double ratio, bool has_ratio) {
  if (!has_ratio) {
    return "n/a";
  }
  char formatted[32];
  std::snprintf(formatted, sizeof(formatted), "%+.1f%%", ratio * 100.0);
  return formatted;
}

std::string render_card(const std::string& value, const std::string& label, const std::string& detail) {
  return "<div class=\"card\"><div class=\"card-value\">" + escape_html_text(value) +
         "</div><div class=\"card-label\">" + escape_html_text(label) +
         "</div><div class=\"card-detail\">" + escape_html_text(detail) + "</div></div>";
}

std::string render_top_level_cards(const ProfileDiffResult& diff_result) {
  std::ostringstream html;
  html << "<section id=\"diff-summary\"><h2>Profile diff verdict</h2><div class=\"cards\">"
       << render_card(profile_diff_verdict_name(diff_result.overall_verdict), "Overall verdict",
                      diff_result.baseline_variant_name + " -> " + diff_result.candidate_variant_name)
       << render_card(format_microseconds(diff_result.job_wall_microseconds.delta_value),
                      "Job wall delta",
                      format_signed_percent(diff_result.job_wall_microseconds.relative_change,
                                            diff_result.job_wall_microseconds.has_relative_change))
       << render_card(format_microseconds(diff_result.gpu_execution_microseconds.delta_value),
                      "GPU execution delta",
                      format_signed_percent(diff_result.gpu_execution_microseconds.relative_change,
                                            diff_result.gpu_execution_microseconds.has_relative_change))
       << render_card(std::to_string(diff_result.executed_node_count_delta), "Node count delta",
                      std::to_string(diff_result.baseline_executed_node_count) + " -> " +
                          std::to_string(diff_result.candidate_executed_node_count))
       << "</div></section>";
  return html.str();
}

std::string render_groups_table(const ProfileDiffResult& diff_result) {
  std::ostringstream html;
  html << "<section id=\"diff-groups\"><h2>Grouped operation &amp; kernel deltas</h2>"
       << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
       << "<th>Op / Kernel</th><th>Shape</th><th>Nodes</th><th>Baseline</th><th>Candidate</th>"
       << "<th>Delta</th><th>Change</th><th>Verdict</th></tr></thead><tbody>";
  for (const OperationGroupDiff& group : diff_result.operation_groups) {
    const std::string display_name =
        group.kernel_name.empty() ? group.op_name : (group.op_name + " (" + group.kernel_name + ")");
    html << "<tr><td>" << escape_html_text(display_name) << "</td><td>"
         << escape_html_text(group.output_shape) << "</td><td>"
         << group.baseline_node_count << " -> " << group.candidate_node_count << "</td>"
         << render_duration_cell(group.baseline_compute_microseconds)
         << render_duration_cell(group.candidate_compute_microseconds)
         << render_duration_cell(group.delta_microseconds) << "<td>"
         << escape_html_text(format_signed_percent(group.relative_change, group.has_relative_change))
         << "</td><td>" << escape_html_text(profile_diff_verdict_name(group.verdict))
         << "</td></tr>";
  }
  html << "</tbody></table></div></section>";
  return html.str();
}

std::string render_advisor_diff_section(const ProfileDiffResult& diff_result) {
  std::ostringstream html;
  html << "<section id=\"advisor-diff\"><h2>Advisor finding changes</h2><p>"
       << "Resolved: " << diff_result.resolved_findings.size()
       << " · Persisting: " << diff_result.persisting_findings.size()
       << " · New: " << diff_result.new_findings.size() << "</p></section>";
  return html.str();
}

} // namespace

std::string build_profile_diff_report_document(const ProfileDiffResult& diff_result,
                                               const std::string& report_title) {
  std::ostringstream html;
  html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
       << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
       << "<title>" << escape_html_text(report_title) << "</title><style>" << report_stylesheet()
       << "</style></head><body><header><h1>" << escape_html_text(report_title)
       << "</h1><p>mlx-performance-profiler — before vs. after profile diff</p></header>"
       << render_top_level_cards(diff_result) << render_groups_table(diff_result)
       << render_advisor_diff_section(diff_result) << "<script>" << report_sort_script()
       << "</script></body></html>\n";
  return html.str();
}

std::string build_profile_diff_markdown(const ProfileDiffResult& diff_result) {
  std::ostringstream md;
  md << "# Profile Diff: " << diff_result.baseline_variant_name << " vs. "
     << diff_result.candidate_variant_name << "\n\n"
     << "- **Overall verdict:** `" << profile_diff_verdict_name(diff_result.overall_verdict) << "`\n"
     << "- **Job wall delta:** " << format_microseconds(diff_result.job_wall_microseconds.delta_value)
     << " (" << format_signed_percent(diff_result.job_wall_microseconds.relative_change,
                                      diff_result.job_wall_microseconds.has_relative_change) << ")\n"
     << "- **GPU execution delta:** "
     << format_microseconds(diff_result.gpu_execution_microseconds.delta_value) << "\n"
     << "- **Node count:** " << diff_result.baseline_executed_node_count << " -> "
     << diff_result.candidate_executed_node_count << "\n"
     << "- **Regressed groups:** " << diff_result.regressed_groups.size()
     << " | **Improved groups:** " << diff_result.improved_groups.size() << "\n";
  return md.str();
}

} // namespace mlx_perf
