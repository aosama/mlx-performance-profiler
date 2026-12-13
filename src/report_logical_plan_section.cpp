#include "report_logical_plan_section.h"

#include "operation_totals.h"
#include "text_format.h"

#include <algorithm>
#include <sstream>

namespace mlx_perf {
namespace {

std::string join_positions_csv(const std::vector<int>& node_positions) {
  std::ostringstream csv_stream;
  for (std::size_t position_index = 0; position_index < node_positions.size(); ++position_index) {
    if (position_index > 0) {
      csv_stream << ",";
    }
    csv_stream << node_positions[position_index];
  }
  return csv_stream.str();
}

const char* phase_badge_label(WorkloadPhase workload_phase) {
  switch (workload_phase) {
    case WorkloadPhase::batch_prefill: return "Batch / Prefill";
    case WorkloadPhase::single_row_decode: return "Single-Row / Decode";
    case WorkloadPhase::mixed: return "Mixed Workload";
    case WorkloadPhase::generic: break;
  }
  return "Generic Graph";
}

std::string render_annotations(const std::vector<LogicalPlanAnnotation>& annotations) {
  if (annotations.empty()) {
    return "";
  }
  std::ostringstream badges_html;
  for (const LogicalPlanAnnotation& annotation : annotations) {
    const char* severity_class = annotation.severity == AdvisorSeverity::high_impact
                                     ? "severity-high"
                                     : (annotation.severity == AdvisorSeverity::warning
                                            ? "severity-warning"
                                            : "severity-low");
    badges_html << " <span class=\"advisor-badge " << severity_class << "\" title=\""
                << escape_html_text(annotation.title) << "\">"
                << escape_html_text(annotation.rule_id) << "</span>";
  }
  return badges_html.str();
}

std::string render_plan_row(const LogicalPlanNode& logical_node) {
  std::ostringstream row_html;
  const std::string indent_prefix =
      logical_node.depth > 0
          ? std::string(static_cast<std::size_t>(logical_node.depth) * 2, ' ') + "+- "
          : "";
  row_html << "<li class=\"explain-row\">"
           << "<span class=\"explain-tree-line\"><code>" << escape_html_text(indent_prefix)
           << "</code><strong class=\"explain-relational\">"
           << escape_html_text(logical_node.relational_label)
           << "</strong><strong class=\"explain-primitive\">"
           << escape_html_text(logical_node.primitive_summary) << "</strong></span>"
           << "<span class=\"explain-desc explain-relational\">"
           << escape_html_text(logical_node.relational_description) << "</span>"
           << "<span class=\"explain-desc explain-primitive\">"
           << logical_node.node_positions.size()
           << (logical_node.node_positions.size() == 1 ? " MLX op" : " MLX ops") << "</span>"
           << "<span class=\"explain-metrics\">";
  if (logical_node.rows_in > 0 && logical_node.rows_out > 0) {
    row_html << "rows " << logical_node.rows_in << "→" << logical_node.rows_out << " · ";
  }
  row_html << escape_html_text(format_microseconds(logical_node.gpu_time_microseconds)) << " · "
           << escape_html_text(format_bytes(static_cast<std::size_t>(logical_node.bytes_moved)))
           << "</span>" << render_annotations(logical_node.advisor_annotations);
  if (!logical_node.node_positions.empty()) {
    row_html << " <button type=\"button\" class=\"advisor-node-link explain-highlight\""
             << " data-advisor-nodes=\"" << join_positions_csv(logical_node.node_positions)
             << "\">Highlight (" << logical_node.node_positions.size() << ")</button>";
  }
  row_html << "</li>";
  return row_html.str();
}

} // namespace

std::string render_logical_plan_panel(const LogicalPlan& logical_plan) {
  std::ostringstream section_html;
  section_html << "<section id=\"explain-plan\" class=\"explain-section\">"
               << "<div class=\"explain-header\"><h2>Execution Plan (EXPLAIN ANALYZE)</h2>"
               << "<span class=\"explain-phase-badge\">"
               << phase_badge_label(logical_plan.workload_phase) << "</span>"
               << "<span class=\"explain-toggle\" role=\"group\" aria-label=\"Plan vocabulary\">"
               << "<button type=\"button\" class=\"explain-mode-btn\" data-explain-mode=\"relational\""
               << " aria-pressed=\"true\">Relational / SQL</button>"
               << "<button type=\"button\" class=\"explain-mode-btn\" data-explain-mode=\"primitives\""
               << " aria-pressed=\"false\">MLX Primitives</button></span></div>"
               << "<p class=\"note\">" << escape_html_text(logical_plan.workload_summary) << " · "
               << logical_plan.physical_node_count << " physical "
               << (logical_plan.physical_node_count == 1 ? "op" : "ops") << " lifted into "
               << logical_plan.nodes.size() << " logical "
               << (logical_plan.nodes.size() == 1 ? "operator" : "operators")
               << ". Click any row's Highlight button to locate its backing nodes in the execution"
               << " graph.</p>";
  if (logical_plan.nodes.empty()) {
    section_html << "<p class=\"note\">No executed operators to explain.</p></section>";
    return section_html.str();
  }
  constexpr std::size_t MAX_RENDERED_LOGICAL_ROWS = 200;
  const bool should_open_by_default = logical_plan.nodes.size() <= 40;
  const std::size_t rendered_count =
      std::min(logical_plan.nodes.size(), MAX_RENDERED_LOGICAL_ROWS);
  section_html << "<details class=\"explain-details\""
               << (should_open_by_default ? " open" : "") << "><summary>Show EXPLAIN tree ("
               << logical_plan.nodes.size() << " logical operators)</summary>"
               << "<ol class=\"explain-tree\">";
  const int stop_index = static_cast<int>(logical_plan.nodes.size() - rendered_count);
  for (int node_index = static_cast<int>(logical_plan.nodes.size()) - 1; node_index >= stop_index;
       --node_index) {
    section_html << render_plan_row(logical_plan.nodes[node_index]);
  }
  section_html << "</ol>";
  if (logical_plan.nodes.size() > rendered_count) {
    section_html << "<p class=\"note\">Showing the top " << rendered_count << " of "
                 << logical_plan.nodes.size()
                 << " logical operators to keep this single-file report compact; the full"
                 << " logical plan is stored in the measurement JSON file.</p>";
  }
  section_html << "</details></section>";
  return section_html.str();
}

std::string render_logical_plan_section(const ReportInputs& report_inputs) {
  const std::vector<OperationTotal> operation_totals = compute_operation_totals(
      report_inputs.gpu_timeline, report_inputs.serial_telemetry, report_inputs.machine_ceilings);
  const PlanAdvisorContext advisor_context = build_plan_advisor_context(
      report_inputs.timeline_graph, report_inputs.gpu_timeline, report_inputs.serial_telemetry,
      report_inputs.job_totals, report_inputs.machine_ceilings, operation_totals,
      report_inputs.graph_build_passes, report_inputs.unsplit_submission_record);
  const std::vector<AdvisorFinding> advisor_findings = run_plan_advisor(advisor_context);
  return render_logical_plan_panel(lift_logical_plan(advisor_context, advisor_findings));
}

} // namespace mlx_perf
