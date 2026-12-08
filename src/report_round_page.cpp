#include "report_round_page.h"

#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

std::string format_percent(double share) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", share * 100.0);
  return formatted_percent;
}

std::string render_metric_card(const std::string& metric_value,
                               const std::string& metric_label,
                               const std::string& metric_detail) {
  return "<div class=\"card\"><div class=\"card-value\">" + escape_html_text(metric_value) +
         "</div><div class=\"card-label\">" + escape_html_text(metric_label) +
         "</div><div class=\"card-detail\">" + escape_html_text(metric_detail) + "</div></div>";
}

std::string render_round_cards(const RoundProfileResult& round_profile) {
  std::ostringstream cards_html;
  cards_html << "<section id=\"round-summary\"><h2>Round summary</h2><div class=\"cards\">"
             << render_metric_card(format_microseconds(round_profile.round_wall_microseconds),
                                   "Round wall",
                                   std::to_string(round_profile.stages.size()) + " stages")
             << render_metric_card(format_microseconds(round_profile.total_gpu_busy_microseconds),
                                   "GPU busy (union)",
                                   format_percent(round_profile.gpu_utilization_share) +
                                       " utilization")
             << render_metric_card(format_microseconds(round_profile.total_gpu_idle_microseconds),
                                   "GPU idle gap",
                                   "Blocking waits: " +
                                       format_microseconds(
                                           round_profile.total_blocking_wait_microseconds))
             << render_metric_card(
                    std::to_string(round_profile.total_command_buffer_count),
                    "Command buffers",
                    std::to_string(round_profile.total_kernel_dispatch_count) + " dispatches")
             << "</div></section>";
  return cards_html.str();
}

std::string render_stage_table(const RoundProfileResult& round_profile) {
  std::ostringstream table_html;
  table_html << "<section id=\"round-stages\"><h2>Stages</h2>"
             << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
             << "<th>Stage</th><th>Wall</th><th>GPU busy</th><th>GPU idle</th>"
             << "<th>Host wait</th><th>Host spans</th><th>Cmd buffers</th><th>Dispatches</th>"
             << "</tr></thead><tbody>";
  for (const RoundStageMetrics& stage : round_profile.stages) {
    table_html << "<tr><td>" << escape_html_text(stage.stage_name) << "</td>"
               << render_duration_cell(stage.wall_microseconds)
               << render_duration_cell(stage.gpu_busy_microseconds)
               << render_duration_cell(stage.gpu_idle_microseconds)
               << render_duration_cell(stage.blocking_wait_microseconds)
               << render_duration_cell(stage.host_span_microseconds)
               << render_number_cell(static_cast<double>(stage.command_buffer_count),
                                     std::to_string(stage.command_buffer_count))
               << render_number_cell(static_cast<double>(stage.kernel_dispatch_count),
                                     std::to_string(stage.kernel_dispatch_count))
               << "</tr>";
  }
  table_html << "</tbody></table></div></section>";
  return table_html.str();
}

std::string render_repeated_projections(const RoundProfileResult& round_profile) {
  if (round_profile.repeated_projections.empty()) {
    return "";
  }
  std::ostringstream section_html;
  section_html << "<section id=\"repeated-projections\"><h2>Repeated heavyweight projections</h2>"
               << "<div class=\"advisor-findings\">";
  for (const RepeatedProjectionWarning& warning : round_profile.repeated_projections) {
    std::string joined_stages;
    for (std::size_t stage_index = 0; stage_index < warning.stage_names.size(); ++stage_index) {
      if (stage_index > 0) {
        joined_stages += ", ";
      }
      joined_stages += warning.stage_names[stage_index];
    }
    section_html << "<article class=\"advisor-card severity-warning\"><h3>"
                 << escape_html_text(warning.kernel_function_name)
                 << "</h3><p class=\"advisor-summary\">Launched " << warning.total_launch_count
                 << " times across multiple stages (" << escape_html_text(joined_stages)
                 << ") within one round.</p></article>";
  }
  section_html << "</div></section>";
  return section_html.str();
}

} // namespace

std::string build_round_report_document(const RoundProfileResult& round_profile,
                                        const std::string& report_title) {
  std::ostringstream document_html;
  document_html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
                << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
                << "<title>" << escape_html_text(report_title) << "</title><style>"
                << report_stylesheet() << "</style></head><body><header><h1>"
                << escape_html_text(report_title)
                << "</h1><p>mlx-performance-profiler — multi-stage round profile</p></header>"
                << render_round_cards(round_profile) << render_stage_table(round_profile)
                << render_repeated_projections(round_profile) << "<script>"
                << report_sort_script() << "</script></body></html>\n";
  return document_html.str();
}

} // namespace mlx_perf
