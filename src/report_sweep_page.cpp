#include "report_sweep_page.h"

#include "console_output.h"
#include "measurement_file.h"
#include "report_assets.h"
#include "report_components.h"
#include "report_writer.h"
#include "sweep_record.h"
#include "text_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

std::string format_ratio(double current_value, double reference_value) {
  if (reference_value <= 0.0) {
    return "—";
  }
  char formatted_ratio[24];
  std::snprintf(formatted_ratio, sizeof(formatted_ratio), "%.2f×", current_value / reference_value);
  return formatted_ratio;
}

std::string format_signed_us(double delta_us) {
  return (delta_us < 0.0 ? "−" : "+") + format_microseconds(std::abs(delta_us));
}

std::string format_share_percent(double share) {
  char formatted_share[24];
  std::snprintf(formatted_share, sizeof(formatted_share), "%.0f%%", share * 100.0);
  return formatted_share;
}

std::string render_limit_badge(WorkLimit work_limit) {
  switch (work_limit) {
    case WorkLimit::data_movement:
      return "<span class=\"limit-badge limit-data\">data movement</span>";
    case WorkLimit::arithmetic:
      return "<span class=\"limit-badge limit-arithmetic\">arithmetic</span>";
    case WorkLimit::neither:
      return "<span class=\"limit-badge limit-neither\">neither</span>";
    case WorkLimit::not_judged:
      return "—";
  }
  return "—";
}

// Compact horizontal bar chart with min–max range ticks and GPU span overlay.
std::string render_scaling_chart_svg(const SweepMeasurement& sweep_measurement) {
  if (sweep_measurement.points.empty()) {
    return "";
  }
  double max_us = 1.0;
  for (const SweepPointMeasurement& point : sweep_measurement.points) {
    max_us = std::max({max_us, point.job_wall_summary.maximum, point.gpu_span_summary.median});
  }
  constexpr int LEFT_MARGIN = 140;
  constexpr int BAR_AREA_WIDTH = 520;
  constexpr int RIGHT_MARGIN = 120;
  constexpr int ROW_HEIGHT = 34;
  constexpr int TOP_MARGIN = 22;
  const int svg_width = LEFT_MARGIN + BAR_AREA_WIDTH + RIGHT_MARGIN;
  const int svg_height = TOP_MARGIN + static_cast<int>(sweep_measurement.points.size()) * ROW_HEIGHT + 16;

  std::ostringstream chart_svg;
  chart_svg << "<svg class=\"sweep-chart\" viewBox=\"0 0 " << svg_width << " " << svg_height
            << "\" width=\"" << svg_width << "\" height=\"" << svg_height
            << "\" role=\"img\" aria-label=\"Scaling sweep chart\">";
  for (std::size_t point_index = 0; point_index < sweep_measurement.points.size(); ++point_index) {
    const SweepPointMeasurement& point = sweep_measurement.points[point_index];
    const int row_y = TOP_MARGIN + static_cast<int>(point_index) * ROW_HEIGHT;
    const double wall_width = point.job_wall_summary.median / max_us * BAR_AREA_WIDTH;
    const double gpu_width = point.gpu_span_summary.median / max_us * BAR_AREA_WIDTH;
    const double min_x = LEFT_MARGIN + point.job_wall_summary.minimum / max_us * BAR_AREA_WIDTH;
    const double max_x = LEFT_MARGIN + point.job_wall_summary.maximum / max_us * BAR_AREA_WIDTH;
    chart_svg << "<text x=\"" << (LEFT_MARGIN - 8) << "\" y=\"" << (row_y + 15)
              << "\" text-anchor=\"end\" fill=\"var(--ink)\" font-size=\"12\">"
              << escape_html_text(point.point_name) << "</text>"
              << "<rect x=\"" << LEFT_MARGIN << "\" y=\"" << (row_y + 2) << "\" width=\""
              << std::max(1.0, wall_width)
              << "\" height=\"16\" rx=\"3\" fill=\"var(--slice-queued)\" opacity=\"0.85\"/>"
              << "<rect x=\"" << LEFT_MARGIN << "\" y=\"" << (row_y + 20) << "\" width=\""
              << std::max(1.0, gpu_width)
              << "\" height=\"6\" rx=\"2\" fill=\"var(--slice-compute)\"/>"
              << "<line x1=\"" << min_x << "\" y1=\"" << (row_y + 10) << "\" x2=\"" << max_x
              << "\" y2=\"" << (row_y + 10) << "\" stroke=\"var(--ink)\" stroke-width=\"1.2\"/>"
              << "<text x=\"" << (LEFT_MARGIN + std::max(wall_width, max_x - LEFT_MARGIN) + 8)
              << "\" y=\"" << (row_y + 15) << "\" fill=\"var(--muted)\" font-size=\"11\">"
              << escape_html_text(format_microseconds(point.job_wall_summary.median)) << "</text>";
  }
  chart_svg << "</svg>";
  return chart_svg.str();
}

std::string render_point_row(const SweepMeasurement& sweep_measurement, std::size_t point_index) {
  if (point_index >= sweep_measurement.points.size()) {
    return "";
  }
  const SweepPointMeasurement& point = sweep_measurement.points[point_index];
  const SweepPointMeasurement& baseline = sweep_measurement.points.front();
  const double delta_baseline = point.job_wall_summary.median - baseline.job_wall_summary.median;
  const std::string vs_baseline_text = point_index == 0
      ? "baseline"
      : format_signed_us(delta_baseline) + " (" +
            format_ratio(point.job_wall_summary.median, baseline.job_wall_summary.median) + ")";
  std::string vs_previous_cell = "<td class=\"number\" data-sort-value=\"0\">—</td>";
  if (point_index > 0) {
    const SweepPointMeasurement& previous = sweep_measurement.points[point_index - 1];
    const double delta_from_previous_us =
        point.job_wall_summary.median - previous.job_wall_summary.median;
    vs_previous_cell = render_number_cell(
        delta_from_previous_us,
        format_signed_us(delta_from_previous_us) + " (" +
            format_ratio(point.job_wall_summary.median, previous.job_wall_summary.median) + ")");
  }
  const WorkJudgement& judgement = point.aggregate_work_judgement;
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(point.point_name) << "</td>"
           << render_number_cell(
                  point.job_wall_summary.median,
                  format_microseconds(point.job_wall_summary.median) + " (" +
                      format_microseconds(point.job_wall_summary.lower_quartile) + " – " +
                      format_microseconds(point.job_wall_summary.upper_quartile) + ")")
           << render_duration_cell(point.gpu_span_summary.median)
           << render_duration_cell(point.host_submission_summary.median)
           << render_number_cell(delta_baseline, vs_baseline_text)
           << vs_previous_cell
           << (judgement.has_shares
                   ? render_number_cell(judgement.data_movement_share,
                                        format_share_percent(judgement.data_movement_share))
                   : "<td class=\"number\" data-sort-value=\"-1\">—</td>")
           << (judgement.has_shares && judgement.has_arithmetic_time
                   ? render_number_cell(judgement.arithmetic_share,
                                        format_share_percent(judgement.arithmetic_share))
                   : "<td class=\"number\" data-sort-value=\"-1\">—</td>")
           << "<td>" << render_limit_badge(judgement.limited_by) << "</td></tr>";
  return row_html.str();
}

} // namespace

std::string build_sweep_document(const std::string& page_title,
                                 const SweepMeasurement& sweep_measurement) {
  std::ostringstream page_html;
  page_html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            << "<title>" << escape_html_text(page_title) << "</title><style>"
            << report_stylesheet() << "</style></head><body><header><h1>"
            << escape_html_text(page_title) << "</h1><p>N-way interleaved scaling sweep ("
            << sweep_measurement.points.size() << " points, " << sweep_measurement.round_count
            << " rotated rounds)</p></header>"
            << "<section id=\"scaling-chart\"><h2>Scaling curve</h2>"
            << "<p class=\"note\">Blue bar = median uninstrumented job wall with min–max whiskers;"
            << " green bar = median GPU span. Every round visits all points in rotated order to"
            << " spread thermal drift evenly.</p><div class=\"gantt-wrap\">"
            << render_scaling_chart_svg(sweep_measurement) << "</div></section>"
            << "<section id=\"scaling-table\"><h2>Scaling summary</h2>"
            << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
            << "<th>Point</th><th>Job wall median (IQR)</th><th>GPU span median</th>"
            << "<th>Host submission</th><th>vs. baseline</th><th>vs. previous (marginal)</th>"
            << "<th>Data share</th><th>Arith. share</th><th>Limit</th>"
            << "</tr></thead><tbody>";
  for (std::size_t point_index = 0; point_index < sweep_measurement.points.size(); ++point_index) {
    page_html << render_point_row(sweep_measurement, point_index);
  }
  page_html << "</tbody></table></div></section><script>" << report_sort_script()
            << "</script></body></html>\n";
  return page_html.str();
}

bool write_sweep_report_files(const std::string& page_title,
                              const SweepMeasurement& sweep_measurement,
                              const std::string& output_directory,
                              const std::string& file_base) {
  const std::string html_path = output_directory + "/" + file_base + ".html";
  const bool is_html_written =
      write_text_file(html_path, build_sweep_document(page_title, sweep_measurement));
  if (!is_html_written) {
    print_error_line("error: could not write %s\n", html_path.c_str());
  } else {
    print_progress_line("report: %s (sweep)\n", html_path.c_str());
  }
  const std::string json_path =
      write_json_file(build_sweep_record(sweep_measurement), output_directory, file_base);
  if (json_path.empty()) {
    print_error_line("error: could not write the sweep record %s.json\n", file_base.c_str());
  } else {
    print_progress_line("measurements: %s (sweep)\n", json_path.c_str());
  }
  return is_html_written && !json_path.empty();
}

} // namespace mlx_perf
