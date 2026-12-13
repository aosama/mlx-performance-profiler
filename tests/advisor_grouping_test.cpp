// Unit and component tests for advisor_grouping, grouped JSON metadata, and
// HTML top-N collapsing (#96). Pure: no GPU.

#include "advisor_fixture.h"
#include "advisor_grouping.h"
#include "json_value.h"
#include "json_writer.h"
#include "plan_advisor_record.h"
#include "report_advisor_section.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

AdvisorFinding make_finding(const std::string& rule_id,
                            const std::string& kernel_family,
                            const std::string& title,
                            std::vector<int> node_positions,
                            double savings_us,
                            std::uint64_t savings_bytes = 0,
                            AdvisorSeverity severity = AdvisorSeverity::warning) {
  AdvisorFinding finding;
  finding.rule_id = rule_id;
  finding.category = "kernel_fusion";
  finding.kernel_family = kernel_family;
  finding.severity = severity;
  finding.title = title;
  finding.summary = "Summary for " + title;
  finding.recommendation = "Optimize " + kernel_family;
  finding.node_positions = std::move(node_positions);
  finding.estimated_savings_microseconds = savings_us;
  finding.estimated_savings_bytes = savings_bytes;
  return finding;
}

// --- positive ---

void should_group_repeated_findings_by_rule_and_kernel_and_rank_by_total_savings() {
  const std::vector<AdvisorFinding> raw_findings = {
      // Three repeated Add findings (40 + 60 + 50 = 150 µs) should outrank a single 100 µs finding.
      make_finding("serial_gpu_bubble", "Add", "Add layer 0", {0}, 40.0, 1024),
      make_finding("serial_gpu_bubble", "Add", "Add layer 1 (worst)", {2}, 60.0, 2048),
      make_finding("serial_gpu_bubble", "Add", "Add layer 2", {4}, 50.0, 1024),
      // Distinct rule/kernel stays separate.
      make_finding("projection_pushdown", "QuantizedMatmul", "LM head pushdown", {5, 6}, 100.0, 0,
                   AdvisorSeverity::high_impact),
      // Same rule but different kernel family stays in its own group.
      make_finding("serial_gpu_bubble", "SiLU", "SiLU layer 0", {1}, 30.0, 512),
  };

  const std::vector<GroupedAdvisorFinding> groups = group_and_rank_advisor_findings(raw_findings);
  EXPECT_TRUE(groups.size() == 3);

  EXPECT_TRUE(groups[0].rule_id == "serial_gpu_bubble");
  EXPECT_TRUE(groups[0].kernel_family == "Add");
  EXPECT_TRUE(groups[0].occurrence_count == 3);
  EXPECT_TRUE(groups[0].representative.title == "Add layer 1 (worst)");
  EXPECT_NEAR(groups[0].total_estimated_savings_microseconds, 150.0, 1e-6);
  EXPECT_TRUE(groups[0].total_estimated_savings_bytes == 4096);
  EXPECT_TRUE(groups[0].all_node_positions == (std::vector<int>{0, 2, 4}));

  EXPECT_TRUE(groups[1].rule_id == "projection_pushdown");
  EXPECT_TRUE(groups[1].occurrence_count == 1);
  EXPECT_NEAR(groups[1].total_estimated_savings_microseconds, 100.0, 1e-6);

  EXPECT_TRUE(groups[2].rule_id == "serial_gpu_bubble");
  EXPECT_TRUE(groups[2].kernel_family == "SiLU");
  EXPECT_TRUE(groups[2].occurrence_count == 1);
}

void should_keep_all_raw_findings_in_json_with_grouped_markers() {
  const std::vector<AdvisorFinding> raw_findings = {
      make_finding("serial_gpu_bubble", "Add", "Add 0", {0}, 40.0),
      make_finding("serial_gpu_bubble", "Add", "Add 1", {1}, 60.0),
      make_finding("host_graph_build_bottleneck", "graph", "Slow host build", {}, 200.0),
  };

  const JsonValue advisor_json = parse_json(write_json(build_plan_advisor_record(raw_findings)));
  EXPECT_TRUE(advisor_json.at("finding_count").as_number() == 3.0);
  EXPECT_TRUE(advisor_json.at("grouped_finding_count").as_number() == 2.0);
  const auto& json_findings = advisor_json.at("findings").as_array();
  EXPECT_TRUE(json_findings.size() == 3);

  EXPECT_TRUE(json_findings[0].at("grouped").as_bool() == true);
  EXPECT_TRUE(json_findings[0].at("group_size").as_number() == 2.0);
  EXPECT_TRUE(json_findings[0].at("kernel_family").as_string() == "Add");
  EXPECT_TRUE(json_findings[1].at("grouped").as_bool() == true);
  EXPECT_TRUE(json_findings[1].at("group_size").as_number() == 2.0);
  EXPECT_TRUE(json_findings[2].at("grouped").as_bool() == false);
  EXPECT_TRUE(json_findings[2].at("group_size").as_number() == 1.0);
  EXPECT_TRUE(json_findings[2].at("kernel_family").as_string() == "graph");
}

void should_collapse_groups_and_overflow_beyond_top_n_in_html() {
  GpuTimeline empty_timeline;
  std::vector<AdvisorFinding> many_findings;
  // 12 distinct groups, with the top group repeated 4 times.
  for (int instance_index = 0; instance_index < 4; ++instance_index) {
    many_findings.push_back(make_finding(
        "serial_gpu_bubble", "Add", "Add #" + std::to_string(instance_index),
        {instance_index}, 100.0 + instance_index * 10.0));
  }
  for (int family_index = 1; family_index <= 11; ++family_index) {
    many_findings.push_back(make_finding(
        "tiny_kernel_fusion_chain", "Chain" + std::to_string(family_index),
        "Chain #" + std::to_string(family_index), {10 + family_index},
        100.0 - family_index * 5.0));
  }

  const std::string html = render_advisor_findings_section(empty_timeline, many_findings);
  EXPECT_TRUE(html.find("×4 (Add)") != std::string::npos);
  EXPECT_TRUE(html.find("data-advisor-nodes=\"0,1,2,3\"") != std::string::npos);
  EXPECT_TRUE(html.find("…and 2 more grouped findings (15 total findings)") != std::string::npos);
}

// --- edge / boundary ---

void should_derive_kernel_family_from_timeline_nodes_for_single_and_chain_findings() {
  VariantMeasurement run;
  const int op0 = advisor_fixture::append_node(
      run, {"N0", "Arange", {128}, "[128]", "int32", 512, 0, {}, 2.0, 2.0, 4.0});
  const int op1 = advisor_fixture::append_node(
      run, {"N1", "Add", {128}, "[128]", "int32", 512, 0, {op0}, 2.0, 2.0, 4.0});
  const int op2 = advisor_fixture::append_node(
      run, {"N2", "FloorDivide", {128}, "[128]", "int32", 512, 0, {op1}, 2.0, 2.0, 4.0});
  advisor_fixture::finalize_run(run);

  AdvisorFinding chain_finding;
  chain_finding.rule_id = "tiny_kernel_fusion_chain";
  chain_finding.node_positions = {op0, op1, op2};
  EXPECT_TRUE(derive_finding_kernel_family(chain_finding, &run.gpu_timeline) ==
              "Arange->Add->FloorDivide");

  AdvisorFinding single_finding;
  single_finding.rule_id = "serial_gpu_bubble";
  single_finding.node_positions = {op1};
  EXPECT_TRUE(derive_finding_kernel_family(single_finding, &run.gpu_timeline) == "Add");
}

void should_not_render_overflow_drawer_at_exact_top_n_boundary() {
  GpuTimeline empty_timeline;
  std::vector<AdvisorFinding> exact_ten;
  for (int group_index = 0; group_index < 10; ++group_index) {
    exact_ten.push_back(make_finding(
        "rule_" + std::to_string(group_index), "Op" + std::to_string(group_index),
        "Finding " + std::to_string(group_index), {group_index}, 50.0 + group_index));
  }
  const std::string html = render_advisor_findings_section(empty_timeline, exact_ten);
  EXPECT_TRUE(html.find("advisor-overflow") == std::string::npos);
}

void should_tie_break_equal_time_savings_by_total_bytes() {
  const std::vector<AdvisorFinding> tied_findings = {
      make_finding("rule_small_bytes", "Add", "Small bytes", {0}, 0.0, 1024),
      make_finding("rule_large_bytes", "Copy", "Large bytes", {1}, 0.0, 8ULL * 1024 * 1024),
  };
  const std::vector<GroupedAdvisorFinding> groups = group_and_rank_advisor_findings(tied_findings);
  EXPECT_TRUE(groups.size() == 2);
  EXPECT_TRUE(groups[0].rule_id == "rule_large_bytes");
  EXPECT_TRUE(groups[1].rule_id == "rule_small_bytes");
}

void should_handle_empty_findings_list_cleanly() {
  const std::vector<GroupedAdvisorFinding> groups = group_and_rank_advisor_findings({});
  EXPECT_TRUE(groups.empty());
  const JsonValue advisor_json = parse_json(write_json(build_plan_advisor_record({})));
  EXPECT_TRUE(advisor_json.at("finding_count").as_number() == 0.0);
  EXPECT_TRUE(advisor_json.at("grouped_finding_count").as_number() == 0.0);
}

// --- negative ---

void should_fallback_to_graph_for_out_of_range_node_positions_and_escape_html_family() {
  GpuTimeline empty_timeline;
  AdvisorFinding bad_nodes_finding;
  bad_nodes_finding.rule_id = "test_rule";
  bad_nodes_finding.node_positions = {-1, 999};
  EXPECT_TRUE(derive_finding_kernel_family(bad_nodes_finding, &empty_timeline) == "graph");

  const std::vector<AdvisorFinding> hostile_group = {
      make_finding("rule_xss", "<script>bad</script>", "Instance 1", {0}, 30.0),
      make_finding("rule_xss", "<script>bad</script>", "Instance 2", {1}, 40.0),
  };
  const std::string html = render_advisor_findings_section(empty_timeline, hostile_group);
  EXPECT_TRUE(html.find("<script>bad</script>") == std::string::npos);
  EXPECT_TRUE(html.find("×2 (&lt;script&gt;bad&lt;/script&gt;)") != std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_group_repeated_findings_by_rule_and_kernel_and_rank_by_total_savings),
      TEST_CASE(should_keep_all_raw_findings_in_json_with_grouped_markers),
      TEST_CASE(should_collapse_groups_and_overflow_beyond_top_n_in_html),
      TEST_CASE(should_derive_kernel_family_from_timeline_nodes_for_single_and_chain_findings),
      TEST_CASE(should_not_render_overflow_drawer_at_exact_top_n_boundary),
      TEST_CASE(should_tie_break_equal_time_savings_by_total_bytes),
      TEST_CASE(should_handle_empty_findings_list_cleanly),
      TEST_CASE(should_fallback_to_graph_for_out_of_range_node_positions_and_escape_html_family),
  });
}
