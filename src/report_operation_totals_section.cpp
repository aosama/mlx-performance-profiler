#include "report_operation_totals_section.h"

#include "operation_totals.h"
#include "report_components.h"
#include "text_format.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace mlx_perf {
namespace {

std::string display_operation_name(const OperationGroupKey& group_key) {
  return group_key.kernel_name.empty() ? group_key.op_name : group_key.kernel_name;
}

std::string format_percent(double share) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", share * 100.0);
  return formatted_percent;
}

std::string format_signed_microseconds(double delta_microseconds) {
  return (delta_microseconds < 0.0 ? "−" : "+") +
         format_microseconds(std::abs(delta_microseconds));
}

std::string format_percent_change(double baseline_value, double candidate_value) {
  if (baseline_value <= 0.0) {
    return "—";
  }
  char formatted_change[32];
  std::snprintf(formatted_change, sizeof(formatted_change), "%+.1f%%",
                100.0 * (candidate_value - baseline_value) / baseline_value);
  return formatted_change;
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

std::string render_share_cell(bool has_share, double share) {
  return has_share ? render_number_cell(share, format_percent(share))
                   : "<td class=\"number\" data-sort-value=\"-1\">—</td>";
}

std::string render_single_row(const OperationTotal& group_total) {
  const NodeWork& work = group_total.total_work;
  const WorkJudgement& judgement = group_total.work_judgement;
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(display_operation_name(group_total.key))
           << "</td><td>" << escape_html_text(group_total.shape_string)
           << "</td><td>" << escape_html_text(group_total.key.output_dtype) << "</td>"
           << render_number_cell(static_cast<double>(group_total.node_count),
                                 std::to_string(group_total.node_count))
           << (group_total.is_per_node_timed
                   ? render_duration_cell(group_total.total_compute_microseconds)
                   : "<td class=\"number\" data-sort-value=\"-1\">—</td>")
           << render_share_cell(group_total.has_share_of_gpu_execution,
                                group_total.share_of_gpu_execution)
           << (group_total.has_serial_duration
                   ? render_duration_cell(group_total.total_serial_duration_microseconds)
                   : "<td class=\"number\" data-sort-value=\"-1\">—</td>")
           << render_number_cell(static_cast<double>(work.bytes_read + work.bytes_written),
                                 format_bytes(work.bytes_read + work.bytes_written))
           << (work.is_arithmetic_counted
                   ? render_number_cell(work.arithmetic_operations,
                                        format_operation_count(work.arithmetic_operations))
                   : "<td class=\"number\" data-sort-value=\"-1\">not counted</td>")
           << render_share_cell(judgement.has_shares, judgement.data_movement_share)
           << render_share_cell(judgement.has_shares && judgement.has_arithmetic_time,
                                judgement.arithmetic_share)
           << "<td>" << render_limit_badge(judgement.limited_by) << "</td></tr>";
  return row_html.str();
}

double group_comparison_time(const OperationTotal& group_total, bool uses_serial) {
  if (!uses_serial && group_total.is_per_node_timed) {
    return group_total.total_compute_microseconds;
  }
  return group_total.has_serial_duration ? group_total.total_serial_duration_microseconds : 0.0;
}

void append_side_cells(std::ostringstream& row_html,
                       bool is_present,
                       const OperationTotal& group_total,
                       bool uses_serial) {
  if (!is_present) {
    row_html << "<td class=\"number\" data-sort-value=\"0\">—</td>"
             << "<td class=\"number\" data-sort-value=\"0\">—</td>";
    return;
  }
  const double time_us = group_comparison_time(group_total, uses_serial);
  row_html << render_number_cell(static_cast<double>(group_total.node_count),
                                 std::to_string(group_total.node_count))
           << render_duration_cell(time_us);
}

std::string render_paired_row(const PairedOperationTotal& paired_group, bool uses_serial) {
  const double baseline_time =
      paired_group.has_baseline ? group_comparison_time(paired_group.baseline, uses_serial) : 0.0;
  const double candidate_time =
      paired_group.has_candidate ? group_comparison_time(paired_group.candidate, uses_serial) : 0.0;
  const double delta_us = candidate_time - baseline_time;
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(display_operation_name(paired_group.key))
           << "</td><td>" << escape_html_text(paired_group.shape_string)
           << "</td><td>" << escape_html_text(paired_group.key.output_dtype) << "</td>";
  append_side_cells(row_html, paired_group.has_baseline, paired_group.baseline, uses_serial);
  append_side_cells(row_html, paired_group.has_candidate, paired_group.candidate, uses_serial);
  row_html << render_number_cell(delta_us, format_signed_microseconds(delta_us))
           << "<td class=\"number\">"
           << format_percent_change(baseline_time, candidate_time) << "</td></tr>";
  return row_html.str();
}

} // namespace

std::string render_operation_totals_section(const ReportInputs& report_inputs) {
  const std::vector<OperationTotal> totals = compute_operation_totals(
      report_inputs.gpu_timeline, report_inputs.serial_telemetry, report_inputs.machine_ceilings);
  if (totals.empty()) {
    return "";
  }
  std::ostringstream section_html;
  section_html << "<section id=\"operation-totals\"><h2>Totals by kernel and shape</h2>"
               << "<p class=\"note\">All executed nodes grouped by operation (or custom kernel),"
               << " output shape and dtype, sorted by cost. GPU compute sums match the job's"
               << " measured GPU execution; aggregate shares judge the group's total bytes and"
               << " arithmetic against the machine's ceilings.</p>"
               << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
               << "<th>Operation</th><th>Shape</th><th>Dtype</th><th>Nodes</th>"
               << "<th>GPU compute</th><th>% GPU</th><th>Serial Σ</th>"
               << "<th>Data moved</th><th>Arithmetic</th>"
               << "<th>Data share</th><th>Arith. share</th><th>Limit</th>"
               << "</tr></thead><tbody>";
  for (const OperationTotal& group_total : totals) {
    section_html << render_single_row(group_total);
  }
  section_html << "</tbody></table></div></section>";
  return section_html.str();
}

std::string render_comparison_operation_totals_section(
    const VariantMeasurement& baseline, const VariantMeasurement& candidate) {
  const auto baseline_totals = compute_operation_totals(
      baseline.gpu_timeline, baseline.serial_telemetry, baseline.machine_ceilings);
  const auto candidate_totals = compute_operation_totals(
      candidate.gpu_timeline, candidate.serial_telemetry, candidate.machine_ceilings);
  const auto paired_totals = pair_operation_totals(baseline_totals, candidate_totals);
  if (paired_totals.empty()) {
    return "";
  }
  const bool uses_serial =
      baseline.gpu_timeline.granularity == TimelineGranularity::per_stage ||
      candidate.gpu_timeline.granularity == TimelineGranularity::per_stage;
  const char* time_column_label = uses_serial ? " serial Σ" : " GPU compute";
  std::ostringstream section_html;
  section_html << "<section id=\"operation-totals\"><h2>Totals by kernel and shape</h2>"
               << "<p class=\"note\">Executed nodes grouped by operation (or custom kernel),"
               << " output shape and dtype, paired across variants so the kernel families"
               << " behind a speedup or regression stand out. Negative delta means "
               << escape_html_text(candidate.variant_name) << " took less time.</p>"
               << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
               << "<th>Operation</th><th>Shape</th><th>Dtype</th><th>"
               << escape_html_text(baseline.variant_name) << " nodes</th><th>"
               << escape_html_text(baseline.variant_name) << time_column_label << "</th><th>"
               << escape_html_text(candidate.variant_name) << " nodes</th><th>"
               << escape_html_text(candidate.variant_name) << time_column_label
               << "</th><th>Delta</th><th>Change</th></tr></thead><tbody>";
  for (const PairedOperationTotal& paired_group : paired_totals) {
    section_html << render_paired_row(paired_group, uses_serial);
  }
  section_html << "</tbody></table></div></section>";
  return section_html.str();
}

} // namespace mlx_perf
