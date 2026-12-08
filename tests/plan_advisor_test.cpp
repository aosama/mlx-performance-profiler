// Unit and component tests for plan_advisor, plan_advisor_record, and
// report_advisor_section (#75): finding ranking, severity thresholds, per-stage
// fallback, JSON serialization, HTML rendering, and XSS escaping. No GPU.

#include "advisor_fixture.h"
#include "json_value.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "plan_advisor.h"
#include "plan_advisor_record.h"
#include "report_advisor_section.h"
#include "report_writer.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;
using advisor_fixture::SyntheticNodeSpec;

VariantMeasurement build_multi_finding_run() {
  VariantMeasurement run;
  run.variant_name = "prefill_plan";
  // Node 0: attention output [1, 512, 2048]
  const int attn = advisor_fixture::append_node(
      run, {"A", "ScaledDotProductAttention", {1, 512, 2048}, "[1, 512, 2048]", "bfloat16",
            2ULL * 512 * 2048, 0, {}, 800.0, 2.0, 820.0});
  // Node 1 & 2: stateless row-wise RMSNorm + LM head Matmul over all 512 rows,
  // followed by Node 3 Slice keeping only 1 row.
  const int norm = advisor_fixture::append_node(
      run, {"B", "RMSNorm", {1, 512, 2048}, "[1, 512, 2048]", "bfloat16",
            2ULL * 512 * 2048, 0, {attn}, 120.0, 2.0, 125.0});
  const int lm_head = advisor_fixture::append_node(
      run, {"C", "QuantizedMatmul", {1, 512, 151936}, "[1, 512, 151936]", "bfloat16",
            2ULL * 512 * 151936, 0, {norm}, 4000.0, 4.0, 4100.0});
  advisor_fixture::append_node(
      run, {"D", "Slice", {1, 1, 151936}, "[1, 1, 151936]", "bfloat16",
            2ULL * 151936, 0, {lm_head}, 1.0, 1.0, 2.0});
  // Node 4: redundant no-op AsType on a small sibling branch.
  const int small_in = advisor_fixture::append_node(
      run, {"E", "RMSNorm", {1, 1, 2048}, "[1, 1, 2048]", "float32",
            4ULL * 2048, 0, {}, 10.0, 1.0, 12.0});
  advisor_fixture::append_node(
      run, {"F", "AsType", {1, 1, 2048}, "[1, 1, 2048]", "float32",
            4ULL * 2048, 0, {small_in}, 8.0, 1.0, 10.0});
  advisor_fixture::finalize_run(run);
  return run;
}

// --- positive ---

void should_rank_findings_descending_by_estimated_savings() {
  const VariantMeasurement run = build_multi_finding_run();
  const std::vector<AdvisorFinding> findings = analyze_measurement_plan(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings);
  EXPECT_TRUE(findings.size() >= 2);
  EXPECT_TRUE(findings[0].rule_id == "projection_pushdown");
  EXPECT_TRUE(findings[0].severity == AdvisorSeverity::high_impact);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >
              findings[1].estimated_savings_microseconds);
}

void should_serialize_advisor_findings_in_the_measurement_document() {
  const VariantMeasurement run = build_multi_finding_run();
  const JsonValue document = parse_json(write_json(build_measurement_document(run)));
  const JsonValue& advisor = document.at("advisor");
  const auto& findings_array = advisor.at("findings").as_array();
  EXPECT_TRUE(advisor.at("finding_count").as_number() == static_cast<double>(findings_array.size()));
  EXPECT_TRUE(!findings_array.empty());
  const JsonValue& top = findings_array[0];
  EXPECT_TRUE(top.at("rule_id").as_string() == "projection_pushdown");
  EXPECT_TRUE(top.at("category").as_string() == "dead_work");
  EXPECT_TRUE(top.at("severity").as_string() == "high_impact");
  EXPECT_TRUE(top.at("estimated_savings_us").as_number() > 4000.0);
  EXPECT_TRUE(top.at("node_positions").as_array().size() == 3);
  EXPECT_TRUE(top.at("evidence").at("producer_rows").as_string() == "512");
}

void should_render_advisor_section_with_graph_highlight_links() {
  const VariantMeasurement run = build_multi_finding_run();
  const ReportInputs report_inputs{"Prefill", run.timeline_graph, run.gpu_timeline,
                                   run.serial_telemetry, run.job_totals, run.machine_ceilings};
  const std::string document_html = build_report_document(report_inputs, "{\"nodes\": []}");
  EXPECT_TRUE(document_html.find("href=\"#plan-advisor\"") != std::string::npos);
  EXPECT_TRUE(document_html.find("id=\"plan-advisor\"") != std::string::npos);
  EXPECT_TRUE(document_html.find("data-advisor-nodes=\"1,2,3\"") != std::string::npos);
  EXPECT_TRUE(document_html.find("High impact") != std::string::npos);
  EXPECT_TRUE(document_html.find("projection_pushdown") != std::string::npos);
}

// --- edge / boundary ---

void should_use_serial_durations_when_timed_per_stage() {
  VariantMeasurement stage_run = build_multi_finding_run();
  stage_run.gpu_timeline.granularity = TimelineGranularity::per_stage;
  stage_run.gpu_timeline.measured_gpu_compute_microseconds = 0.0;
  for (NodeTimeline& timeline_node : stage_run.gpu_timeline.nodes) {
    timeline_node.breakdown.compute_microseconds = 0.0;
    timeline_node.breakdown.is_compute_measured = false;
  }
  const std::vector<AdvisorFinding> findings = analyze_measurement_plan(
      stage_run.timeline_graph, stage_run.gpu_timeline, stage_run.serial_telemetry,
      stage_run.job_totals, stage_run.machine_ceilings);
  EXPECT_TRUE(!findings.empty());
  EXPECT_TRUE(findings[0].rule_id == "projection_pushdown");
  EXPECT_TRUE(findings[0].estimated_savings_microseconds > 4000.0);
}

void should_render_clean_empty_state_for_empty_graph() {
  VariantMeasurement empty_run;
  const std::vector<AdvisorFinding> findings = analyze_measurement_plan(
      empty_run.timeline_graph, empty_run.gpu_timeline, empty_run.serial_telemetry,
      empty_run.job_totals, empty_run.machine_ceilings);
  EXPECT_TRUE(findings.empty());
  const ReportInputs report_inputs{"Empty", empty_run.timeline_graph, empty_run.gpu_timeline,
                                   empty_run.serial_telemetry, empty_run.job_totals,
                                   empty_run.machine_ceilings};
  const std::string html = render_advisor_section(report_inputs);
  EXPECT_TRUE(html.find("id=\"plan-advisor\"") != std::string::npos);
  EXPECT_TRUE(html.find("No high-impact execution plan inefficiencies") != std::string::npos);
}

void should_classify_severity_tiers_at_exact_boundaries() {
  EXPECT_TRUE(classify_savings_severity(500.0, 100'000.0, 0) == AdvisorSeverity::high_impact);
  EXPECT_TRUE(classify_savings_severity(50.0, 100'000.0, 0) == AdvisorSeverity::warning);
  EXPECT_TRUE(classify_savings_severity(10.0, 100'000.0, 0) == AdvisorSeverity::info);
  EXPECT_TRUE(classify_savings_severity(0.0, 0.0, 16ULL * 1024 * 1024) ==
              AdvisorSeverity::high_impact);
}

// --- negative ---

void should_escape_hostile_strings_in_rendered_advisor_cards() {
  GpuTimeline empty_timeline;
  AdvisorFinding hostile_finding;
  hostile_finding.rule_id = "rule_<script>";
  hostile_finding.category = "cat_<img>";
  hostile_finding.severity = AdvisorSeverity::warning;
  hostile_finding.title = "Bad <script>alert(1)</script>";
  hostile_finding.summary = "Summary <b>raw</b>";
  hostile_finding.recommendation = "Fix & <tag>";
  hostile_finding.evidence = {{"k<1>", "v<2>"}};
  const std::string html = render_advisor_findings_section(empty_timeline, {hostile_finding});
  EXPECT_TRUE(html.find("<script>") == std::string::npos);
  EXPECT_TRUE(html.find("Bad &lt;script&gt;") != std::string::npos);
  EXPECT_TRUE(html.find("k&lt;1&gt;") != std::string::npos);
  EXPECT_TRUE(html.find("v&lt;2&gt;") != std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_rank_findings_descending_by_estimated_savings),
      TEST_CASE(should_serialize_advisor_findings_in_the_measurement_document),
      TEST_CASE(should_render_advisor_section_with_graph_highlight_links),
      TEST_CASE(should_use_serial_durations_when_timed_per_stage),
      TEST_CASE(should_render_clean_empty_state_for_empty_graph),
      TEST_CASE(should_classify_severity_tiers_at_exact_boundaries),
      TEST_CASE(should_escape_hostile_strings_in_rendered_advisor_cards),
  });
}
