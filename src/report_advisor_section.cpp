#include "report_advisor_section.h"

#include "text_format.h"

#include <algorithm>
#include <sstream>

namespace mlx_perf {
namespace {

const char* severity_css_class(AdvisorSeverity severity) {
  switch (severity) {
    case AdvisorSeverity::high_impact: return "severity-high";
    case AdvisorSeverity::warning: return "severity-warning";
    case AdvisorSeverity::info: break;
  }
  return "severity-low";
}

const char* severity_display_label(AdvisorSeverity severity) {
  switch (severity) {
    case AdvisorSeverity::high_impact: return "High impact";
    case AdvisorSeverity::warning: return "Warning";
    case AdvisorSeverity::info: break;
  }
  return "Info";
}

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

std::string describe_node_labels(const GpuTimeline& gpu_timeline,
                                 const std::vector<int>& node_positions) {
  constexpr std::size_t MAX_SHOWN_LABELS = 5;
  std::ostringstream labels_stream;
  const std::size_t shown_count = std::min(node_positions.size(), MAX_SHOWN_LABELS);
  for (std::size_t position_index = 0; position_index < shown_count; ++position_index) {
    if (position_index > 0) {
      labels_stream << ", ";
    }
    const int position = node_positions[position_index];
    if (position >= 0 && static_cast<std::size_t>(position) < gpu_timeline.nodes.size() &&
        gpu_timeline.nodes[position].node != nullptr) {
      labels_stream << gpu_timeline.nodes[position].node->label;
    } else {
      labels_stream << "#" << position;
    }
  }
  if (node_positions.size() > MAX_SHOWN_LABELS) {
    labels_stream << ", … +" << (node_positions.size() - MAX_SHOWN_LABELS);
  }
  return labels_stream.str();
}

std::string render_savings_summary(const AdvisorFinding& finding) {
  std::ostringstream savings_stream;
  bool has_previous = false;
  if (finding.estimated_savings_microseconds > 0.0) {
    savings_stream << "~" << format_microseconds(finding.estimated_savings_microseconds)
                   << " est. time";
    has_previous = true;
  }
  if (finding.estimated_savings_bytes > 0) {
    if (has_previous) {
      savings_stream << " · ";
    }
    savings_stream << format_bytes(static_cast<std::size_t>(finding.estimated_savings_bytes))
                   << " est. traffic";
  }
  return savings_stream.str();
}

std::string render_evidence_details(const std::map<std::string, std::string>& evidence) {
  if (evidence.empty()) {
    return "";
  }
  std::ostringstream details_html;
  details_html << "<details class=\"advisor-evidence\"><summary>Evidence ("
               << evidence.size() << ")</summary><dl>";
  for (const auto& [evidence_key, evidence_value] : evidence) {
    details_html << "<dt>" << escape_html_text(evidence_key) << "</dt><dd>"
                 << escape_html_text(evidence_value) << "</dd>";
  }
  details_html << "</dl></details>";
  return details_html.str();
}

std::string render_finding_card(const GpuTimeline& gpu_timeline, const AdvisorFinding& finding) {
  std::ostringstream card_html;
  const char* severity_class = severity_css_class(finding.severity);
  const std::string savings_text = render_savings_summary(finding);
  card_html << "<article class=\"advisor-card " << severity_class << "\">"
            << "<div class=\"advisor-card-header\">"
            << "<span class=\"advisor-badge " << severity_class << "\">"
            << severity_display_label(finding.severity) << "</span>"
            << "<span class=\"advisor-category\">" << escape_html_text(finding.category)
            << "</span>"
            << "<code class=\"advisor-rule\">" << escape_html_text(finding.rule_id) << "</code>";
  if (!savings_text.empty()) {
    card_html << "<span class=\"advisor-savings\">" << escape_html_text(savings_text) << "</span>";
  }
  card_html << "</div><h3>" << escape_html_text(finding.title) << "</h3>"
            << "<p class=\"advisor-summary\">" << escape_html_text(finding.summary) << "</p>"
            << "<p class=\"advisor-recommendation\"><b>Recommendation:</b> "
            << escape_html_text(finding.recommendation) << "</p>";
  if (!finding.node_positions.empty()) {
    const std::string labels_text = describe_node_labels(gpu_timeline, finding.node_positions);
    card_html << "<div class=\"advisor-actions\">"
              << "<button type=\"button\" class=\"advisor-node-link\" data-advisor-nodes=\""
              << join_positions_csv(finding.node_positions) << "\">Highlight "
              << finding.node_positions.size()
              << (finding.node_positions.size() == 1 ? " node" : " nodes") << " in graph ("
              << escape_html_text(labels_text) << ")</button></div>";
  }
  card_html << render_evidence_details(finding.evidence) << "</article>";
  return card_html.str();
}

} // namespace

std::string render_advisor_findings_section(const GpuTimeline& gpu_timeline,
                                            const std::vector<AdvisorFinding>& findings) {
  std::ostringstream section_html;
  section_html << "<section id=\"plan-advisor\"><h2>Plan Advisor</h2>"
               << "<p class=\"note\">Deterministic cost-based rules over the executed MLX graph,"
               << " ranked by estimated GPU time and memory traffic savings. Click any finding's"
               << " node button to highlight those operations in the execution graph below.</p>";
  if (findings.empty()) {
    section_html << "<p class=\"note advisor-empty\">No high-impact execution plan inefficiencies"
                 << " were flagged for this run.</p></section>";
    return section_html.str();
  }
  section_html << "<div class=\"advisor-findings\">";
  for (const AdvisorFinding& finding : findings) {
    section_html << render_finding_card(gpu_timeline, finding);
  }
  section_html << "</div></section>";
  return section_html.str();
}

std::string render_advisor_section(const ReportInputs& report_inputs) {
  const std::vector<AdvisorFinding> findings = analyze_measurement_plan(
      report_inputs.timeline_graph, report_inputs.gpu_timeline, report_inputs.serial_telemetry,
      report_inputs.job_totals, report_inputs.machine_ceilings, report_inputs.graph_build_passes,
      report_inputs.unsplit_submission_record);
  return render_advisor_findings_section(report_inputs.gpu_timeline, findings);
}

} // namespace mlx_perf
