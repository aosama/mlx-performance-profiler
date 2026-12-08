#include "report_multi_row_audit_section.h"

#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

std::string format_scaling(double ratio, bool has_ratio) {
  if (!has_ratio) {
    return "n/a";
  }
  char formatted[24];
  std::snprintf(formatted, sizeof(formatted), "%.2fx", ratio);
  return formatted;
}

} // namespace

std::string build_multi_row_audit_report_document(const MultiRowScalingAuditResult& audit_result,
                                                  const std::string& report_title) {
  std::ostringstream html;
  html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
       << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
       << "<title>" << escape_html_text(report_title) << "</title><style>" << report_stylesheet()
       << "</style></head><body><header><h1>" << escape_html_text(report_title)
       << "</h1><p>Multi-row scaling audit: M=" << audit_result.base_row_count << " vs M="
       << audit_result.wide_row_count << "</p></header>";
  html << "<section id=\"multi-row-findings\"><h2>Findings (" << audit_result.findings.size()
       << ")</h2><div class=\"advisor-findings\">";
  for (const AdvisorFinding& finding : audit_result.findings) {
    html << "<article class=\"advisor-card severity-warning\"><h3>"
         << escape_html_text(finding.title) << "</h3><p class=\"advisor-summary\">"
         << escape_html_text(finding.summary) << "</p><p class=\"advisor-recommendation\">"
         << escape_html_text(finding.recommendation) << "</p></article>";
  }
  html << "</div></section><section id=\"multi-row-table\"><h2>Normalized operator scaling</h2>"
       << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
       << "<th>Op / Kernel</th><th>Width</th><th>Nodes</th><th>M=" << audit_result.base_row_count
       << "</th><th>M=" << audit_result.wide_row_count
       << "</th><th>Scaling</th></tr></thead><tbody>";
  for (const MultiRowGroupScaling& group : audit_result.scaled_groups) {
    const std::string label =
        group.kernel_name.empty() ? group.op_name : (group.op_name + " (" + group.kernel_name + ")");
    html << "<tr><td>" << escape_html_text(label) << "</td><td>"
         << escape_html_text(group.output_width) << "</td><td>" << group.base_node_count << " -> "
         << group.wide_node_count << "</td>" << render_duration_cell(group.base_compute_microseconds)
         << render_duration_cell(group.wide_compute_microseconds) << "<td>"
         << escape_html_text(format_scaling(group.scaling_ratio, group.has_scaling_ratio))
         << "</td></tr>";
  }
  html << "</tbody></table></div></section><script>" << report_sort_script()
       << "</script></body></html>\n";
  return html.str();
}

} // namespace mlx_perf
