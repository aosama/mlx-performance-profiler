#include "report_speculative_plan_section.h"

#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

std::string format_fixed(double value, const char* fmt) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), fmt, value);
  return buf;
}

std::string render_card(const std::string& value, const std::string& label, const std::string& detail) {
  return "<div class=\"card\"><div class=\"card-value\">" + escape_html_text(value) +
         "</div><div class=\"card-label\">" + escape_html_text(label) +
         "</div><div class=\"card-detail\">" + escape_html_text(detail) + "</div></div>";
}

} // namespace

std::string render_speculative_plan_section(const SpeculativePlanResult& plan_result) {
  std::ostringstream html;
  html << "<section id=\"speculative-plan\"><h2>Speculative Decoding Plan Frontier</h2>"
       << "<div class=\"cards\">"
       << render_card(plan_result.should_auto_park ? "AUTO-PARK (d*=0)"
                                                   : ("d* = " + std::to_string(plan_result.optimal_depth)),
                      "Optimal draft depth",
                      "Verify width cap: " + std::to_string(plan_result.recommended_verify_width_cap))
       << render_card(format_fixed(plan_result.optimal_tokens_per_second, "%.1f tok/s"),
                      "Optimal throughput",
                      format_fixed(plan_result.speedup_vs_plain_decode, "%.2fx vs plain decode"))
       << render_card(format_fixed(plan_result.break_even_acceptance_probability * 100.0, "%.1f%%"),
                      "Auto-park break-even p",
                      "Plain decode: " + format_fixed(plan_result.plain_decode_tokens_per_second, "%.1f tok/s"))
       << "</div><div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
       << "<th>Depth d</th><th>Verify M</th><th>E[tokens]</th><th>Round latency</th>"
       << "<th>Throughput</th><th>Speedup</th></tr></thead><tbody>";
  for (const SpeculativeDepthEvaluation& point : plan_result.depth_curve) {
    html << "<tr><td>" << point.draft_depth << "</td><td>" << point.verify_width << "</td><td>"
         << format_fixed(point.expected_accepted_tokens, "%.2f") << "</td>"
         << render_duration_cell(point.round_latency_microseconds) << "<td>"
         << format_fixed(point.tokens_per_second, "%.1f tok/s") << "</td><td>"
         << format_fixed(point.speedup_vs_plain_decode, "%.2fx") << "</td></tr>";
  }
  html << "</tbody></table></div><h3>Component sensitivity ranking</h3>"
       << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
       << "<th>Component</th><th>Reduction</th><th>New d*</th><th>Gain (tok/s)</th>"
       << "<th>Gain / ms saved</th></tr></thead><tbody>";
  for (const SpeculativeSensitivityEntry& entry : plan_result.sensitivity_table) {
    html << "<tr><td>" << escape_html_text(entry.component_name) << "</td><td>"
         << format_fixed(entry.reduction_fraction * 100.0, "-%.0f%%") << "</td><td>"
         << entry.optimal_depth << "</td><td>+"
         << format_fixed(entry.throughput_gain_tokens_per_second, "%.1f") << "</td><td>"
         << format_fixed(entry.throughput_gain_per_ms_saved, "%.1f") << "</td></tr>";
  }
  html << "</tbody></table></div></section>";
  return html.str();
}

std::string build_speculative_plan_report_document(const SpeculativePlanResult& plan_result,
                                                   const std::string& report_title) {
  std::ostringstream html;
  html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
       << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
       << "<title>" << escape_html_text(report_title) << "</title><style>" << report_stylesheet()
       << "</style></head><body><header><h1>" << escape_html_text(report_title)
       << "</h1><p>mlx-performance-profiler — cost-based speculative decoding plan simulator</p></header>"
       << render_speculative_plan_section(plan_result) << "<script>" << report_sort_script()
       << "</script></body></html>\n";
  return html.str();
}

} // namespace mlx_perf
