// Unit and component tests for the relational / SQL EXPLAIN logical plan
// lifter, JSON record serializer, and HTML EXPLAIN ANALYZE section (#88).
// Pure: no GPU, no files.

#include "advisor_fixture.h"
#include "logical_plan.h"
#include "logical_plan_record.h"
#include "operation_totals.h"
#include "plan_advisor.h"
#include "report_logical_plan_section.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

void add_test_node(VariantMeasurement& run, const std::string& label, const std::string& op_name,
                   const std::vector<int>& shape, std::size_t output_bytes, double compute_us,
                   const std::vector<int>& inputs) {
  advisor_fixture::SyntheticNodeSpec spec;
  spec.label = label;
  spec.op_name = op_name;
  spec.shape_dimensions = shape;
  spec.output_bytes = output_bytes;
  spec.compute_us = compute_us;
  spec.serial_us = compute_us;
  spec.input_positions = inputs;
  advisor_fixture::append_node(run, spec);
}

// Populates a synthetic LLM block for prefill (row_count > 1) or decode (row_count == 1).
void populate_llm_block_run(VariantMeasurement& run, int row_count) {
  const std::vector<int> hidden_shape{1, row_count, 2048};
  const std::vector<int> attn_shape{1, 8, row_count, 64};
  const std::size_t row_bytes = static_cast<std::size_t>(row_count) * 2048 * 2;

  add_test_node(run, "norm0", "RMSNorm", hidden_shape, row_bytes, 12.0, {});
  add_test_node(run, "q_proj", "QuantizedMatmul", hidden_shape, row_bytes, 40.0, {0});
  add_test_node(run, "k_proj", "QuantizedMatmul", hidden_shape, row_bytes, 35.0, {0});
  add_test_node(run, "v_proj", "QuantizedMatmul", hidden_shape, row_bytes, 35.0, {0});
  add_test_node(run, "sdpa", "ScaledDotProductAttention", attn_shape, row_bytes, 55.0, {1, 2, 3});
  add_test_node(run, "silu", "SiLU", hidden_shape, row_bytes, 8.0, {4});
  add_test_node(run, "mul", "Multiply", hidden_shape, row_bytes, 7.0, {5});
  add_test_node(run, "last_tok", "Slice", {1, 1, 2048}, 4096, 2.0, {6});
  add_test_node(run, "sample", "ArgMax", {1, 1}, 4, 3.0, {7});
  advisor_fixture::finalize_run(run);
}

LogicalPlan lift_for_run(const VariantMeasurement& run,
                         const std::vector<AdvisorFinding>& findings) {
  const std::vector<OperationTotal> totals =
      compute_operation_totals(run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  return lift_logical_plan(context, findings);
}

bool has_kind(const LogicalPlan& plan, LogicalOperatorKind kind) {
  for (const LogicalPlanNode& node : plan.nodes) {
    if (node.kind == kind) {
      return true;
    }
  }
  return false;
}

// --- positive ---

void should_lift_prefill_llm_block_into_relational_operators_and_link_advisor_findings() {
  VariantMeasurement prefill_run;
  populate_llm_block_run(prefill_run, 128);
  AdvisorFinding filter_finding;
  filter_finding.rule_id = "projection_pushdown";
  filter_finding.severity = AdvisorSeverity::high_impact;
  filter_finding.title = "Push slice before row-wise map";
  filter_finding.node_positions = {7};

  const LogicalPlan plan = lift_for_run(prefill_run, {filter_finding});
  EXPECT_TRUE(plan.workload_phase == WorkloadPhase::batch_prefill);
  EXPECT_TRUE(plan.physical_node_count == 9);
  // 3 sibling QuantizedMatmul collapse into 1 RepeatedScan; SiLU+Multiply collapse into 1 RowMap.
  EXPECT_TRUE(plan.nodes.size() == 6);
  EXPECT_TRUE(has_kind(plan, LogicalOperatorKind::parallel_projection_scan));
  EXPECT_TRUE(has_kind(plan, LogicalOperatorKind::sequence_window_join));
  EXPECT_TRUE(has_kind(plan, LogicalOperatorKind::row_map));
  EXPECT_TRUE(has_kind(plan, LogicalOperatorKind::row_filter));
  EXPECT_TRUE(has_kind(plan, LogicalOperatorKind::streaming_reduction));

  bool verified_sibling_scan = false;
  bool verified_filter_annotation = false;
  for (const LogicalPlanNode& logical_node : plan.nodes) {
    if (logical_node.kind == LogicalOperatorKind::parallel_projection_scan) {
      EXPECT_TRUE(logical_node.node_positions.size() == 3);
      EXPECT_TRUE(logical_node.relational_label == "RepeatedScan");
      EXPECT_TRUE(logical_node.primitive_summary == "3x QuantizedMatmul");
      EXPECT_TRUE(logical_node.gpu_time_microseconds >= 109.0);
      verified_sibling_scan = true;
    }
    if (logical_node.kind == LogicalOperatorKind::row_filter) {
      EXPECT_TRUE(logical_node.rows_in == 128);
      EXPECT_TRUE(logical_node.rows_out == 1);
      EXPECT_TRUE(logical_node.relational_description.find("99.2% rows discarded") !=
                  std::string::npos);
      EXPECT_TRUE(logical_node.advisor_annotations.size() == 1);
      EXPECT_TRUE(logical_node.advisor_annotations[0].rule_id == "projection_pushdown");
      verified_filter_annotation = true;
    }
  }
  EXPECT_TRUE(verified_sibling_scan);
  EXPECT_TRUE(verified_filter_annotation);

  const std::string explain_text = format_explain_text(plan, true);
  EXPECT_TRUE(explain_text.find("batch_prefill") != std::string::npos);
  EXPECT_TRUE(explain_text.find("RepeatedScan") != std::string::npos);
  EXPECT_TRUE(explain_text.find("CausalWindowJoin") != std::string::npos);
  EXPECT_TRUE(explain_text.find("projection_pushdown") != std::string::npos);
}

void should_classify_single_row_decode_and_serialize_json_and_html_panel() {
  VariantMeasurement decode_run;
  populate_llm_block_run(decode_run, 1);
  const LogicalPlan plan = lift_for_run(decode_run, {});
  EXPECT_TRUE(plan.workload_phase == WorkloadPhase::single_row_decode);

  const JsonValue json_record = build_logical_plan_record(plan);
  EXPECT_TRUE(json_record.at("workload_phase").as_string() == "single_row_decode");
  EXPECT_TRUE(json_record.at("physical_node_count").as_number() == 9);
  EXPECT_TRUE(json_record.at("logical_node_count").as_number() ==
              static_cast<double>(plan.nodes.size()));
  EXPECT_TRUE(json_record.at("explain_text").as_string().find("CausalWindowJoin") !=
              std::string::npos);

  const std::string panel_html = render_logical_plan_panel(plan);
  EXPECT_TRUE(panel_html.find("id=\"explain-plan\"") != std::string::npos);
  EXPECT_TRUE(panel_html.find("Single-Row / Decode") != std::string::npos);
  EXPECT_TRUE(panel_html.find("data-explain-mode=\"relational\"") != std::string::npos);
  EXPECT_TRUE(panel_html.find("data-explain-mode=\"primitives\"") != std::string::npos);
  EXPECT_TRUE(panel_html.find("data-advisor-nodes=\"1,2,3\"") != std::string::npos);
  EXPECT_TRUE(panel_html.find("RepeatedScan") != std::string::npos);
  EXPECT_TRUE(panel_html.find("3x QuantizedMatmul") != std::string::npos);
}

// --- edge / boundary ---

void should_handle_empty_graph_and_generic_non_llm_workloads_honestly() {
  VariantMeasurement empty_run;
  const LogicalPlan empty_plan = lift_for_run(empty_run, {});
  EXPECT_TRUE(empty_plan.workload_phase == WorkloadPhase::generic);
  EXPECT_TRUE(empty_plan.nodes.empty());
  EXPECT_TRUE(render_logical_plan_panel(empty_plan).find("No executed operators to explain") !=
              std::string::npos);

  // Generic 1D audio/vector graph: stays `generic` and uses `view` + `row_map`.
  VariantMeasurement vector_run;
  add_test_node(vector_run, "v0", "Reshape", {1024}, 4096, 0.5, {});
  add_test_node(vector_run, "v1", "Add", {1024}, 4096, 2.0, {0});
  advisor_fixture::finalize_run(vector_run);
  const LogicalPlan vector_plan = lift_for_run(vector_run, {});
  EXPECT_TRUE(vector_plan.workload_phase == WorkloadPhase::generic);
  EXPECT_TRUE(has_kind(vector_plan, LogicalOperatorKind::view));
  EXPECT_TRUE(has_kind(vector_plan, LogicalOperatorKind::row_map));
}

void should_classify_mixed_workload_when_both_single_and_multi_row_ops_appear() {
  VariantMeasurement mixed_run;
  add_test_node(mixed_run, "prefill_norm", "RMSNorm", {1, 64, 512}, 65536, 10.0, {});
  add_test_node(mixed_run, "decode_mm", "QuantizedMatmul", {1, 1, 512}, 1024, 5.0, {0});
  advisor_fixture::finalize_run(mixed_run);
  const LogicalPlan mixed_plan = lift_for_run(mixed_run, {});
  EXPECT_TRUE(mixed_plan.workload_phase == WorkloadPhase::mixed);
}

// --- negative ---

void should_classify_custom_metal_kernels_collapse_views_and_preserve_4d_transpose_rows() {
  VariantMeasurement run;
  add_test_node(run, "norm", "RMSNorm", {1, 2048, 2048}, 8388608, 20.0, {});
  // Two consecutive views: Reshape [1, 2048, 8, 128] -> Transpose [1, 8, 2048, 128]
  add_test_node(run, "r0", "Reshape", {1, 2048, 8, 128}, 8388608, 0.0, {0});
  add_test_node(run, "t0", "Transpose", {1, 8, 2048, 128}, 8388608, 0.0, {1});

  advisor_fixture::SyntheticNodeSpec sdpa_spec;
  sdpa_spec.label = "sparse_sdpa";
  sdpa_spec.op_name = "CustomKernel";
  sdpa_spec.kernel_name =
      "custom_kernel_astro_family_qwen35_sparse_block_sdpa_bfloat16_t_8_256_4_16_bfloat16_t";
  sdpa_spec.shape_dimensions = {1, 8, 2048, 128};
  sdpa_spec.output_bytes = 8388608;
  sdpa_spec.compute_us = 150.0;
  sdpa_spec.serial_us = 150.0;
  sdpa_spec.input_positions = {2};
  advisor_fixture::append_node(run, sdpa_spec);

  advisor_fixture::SyntheticNodeSpec moe_spec;
  moe_spec.label = "moe_gate_up";
  moe_spec.op_name = "CustomKernel";
  moe_spec.kernel_name =
      "custom_kernel_astro_primitive_sorted_expert_gate_up_swiglu_4bit_512_2048_bfloat16_t";
  moe_spec.shape_dimensions = {1, 2048, 2048};
  moe_spec.output_bytes = 8388608;
  moe_spec.compute_us = 300.0;
  moe_spec.serial_us = 300.0;
  moe_spec.input_positions = {3};
  advisor_fixture::append_node(run, moe_spec);
  advisor_fixture::finalize_run(run);

  const LogicalPlan plan = lift_for_run(run, {});
  EXPECT_TRUE(plan.workload_phase == WorkloadPhase::batch_prefill);
  // Reshape + Transpose collapsed into a single View logical operator (5 -> 4).
  EXPECT_TRUE(plan.nodes.size() == 4);
  EXPECT_TRUE(plan.nodes[1].kind == LogicalOperatorKind::view);
  EXPECT_TRUE(plan.nodes[1].node_positions.size() == 2);
  EXPECT_TRUE(plan.nodes[1].rows_in == 2048);
  EXPECT_TRUE(plan.nodes[1].rows_out == 2048);

  EXPECT_TRUE(plan.nodes[2].kind == LogicalOperatorKind::sequence_window_join);
  EXPECT_TRUE(plan.nodes[2].primitive_summary == "astro_family_qwen35_sparse_block_sdpa");
  EXPECT_TRUE(plan.nodes[2].relational_label ==
              "CausalWindowJoin(astro_family_qwen35_sparse_block_sdpa)");

  EXPECT_TRUE(plan.nodes[3].kind == LogicalOperatorKind::parallel_projection_scan);
  EXPECT_TRUE(plan.nodes[3].primitive_summary ==
              "astro_primitive_sorted_expert_gate_up_swiglu_4bit");
}

void should_escape_hostile_strings_and_ignore_out_of_range_advisor_positions() {
  VariantMeasurement hostile_run;
  add_test_node(hostile_run, "bad", "<script>alert(1)</script>", {1, 4, 64}, 512, 3.0, {});
  advisor_fixture::finalize_run(hostile_run);

  AdvisorFinding bad_finding;
  bad_finding.rule_id = "<img src=x>";
  bad_finding.title = "<b>hostile</b>";
  bad_finding.node_positions = {-5, 0, 999};

  const LogicalPlan plan = lift_for_run(hostile_run, {bad_finding});
  EXPECT_TRUE(plan.nodes.size() == 1);
  EXPECT_TRUE(plan.nodes[0].advisor_annotations.size() == 1);

  const std::string panel_html = render_logical_plan_panel(plan);
  EXPECT_TRUE(panel_html.find("<script>alert(1)") == std::string::npos);
  EXPECT_TRUE(panel_html.find("<img src=x>") == std::string::npos);
  EXPECT_TRUE(panel_html.find("&lt;script&gt;alert(1)&lt;/script&gt;") != std::string::npos);
}

void should_fold_unrolled_slice_update_chain_into_serial_operator_and_preserve_tree_order() {
  VariantMeasurement run;
  add_test_node(run, "src", "RMSNorm", {8, 256}, 4096, 10.0, {});
  int prev_update = -1;
  for (int step = 0; step < 4; ++step) {
    add_test_node(run, "s" + std::to_string(step), "Slice", {1, 256}, 512, 3.0, {0});
    const int slice_pos = static_cast<int>(run.timeline_graph.nodes.size() - 1);
    const std::vector<int> update_inputs =
        prev_update >= 0 ? std::vector<int>{prev_update, slice_pos} : std::vector<int>{slice_pos};
    add_test_node(run, "u" + std::to_string(step), "SliceUpdate", {16, 256}, 8192, 12.0,
                  update_inputs);
    prev_update = static_cast<int>(run.timeline_graph.nodes.size() - 1);
  }
  add_test_node(run, "out_proj", "QuantizedMatmul", {16, 256}, 8192, 40.0, {prev_update});
  advisor_fixture::finalize_run(run);

  AdvisorFinding chain_finding;
  chain_finding.rule_id = "unrolled_slice_update_chain";
  chain_finding.severity = AdvisorSeverity::warning;
  chain_finding.title = "Unrolled chain of 4 sequential SliceUpdate ops";
  chain_finding.node_positions = {1, 2, 3, 4, 5, 6, 7, 8};

  const LogicalPlan plan = lift_for_run(run, {chain_finding});
  // 10 physical ops (1 RMSNorm + 4*(Slice+SliceUpdate) + 1 QuantizedMatmul) -> 3 logical ops.
  EXPECT_TRUE(plan.physical_node_count == 10);
  EXPECT_TRUE(plan.nodes.size() == 3);
  EXPECT_TRUE(plan.nodes[1].relational_label == "SerialSliceUpdateChain × 4");
  EXPECT_TRUE(plan.nodes[1].primitive_summary == "4x Slice + 4x SliceUpdate");
  EXPECT_TRUE(plan.nodes[1].node_positions.size() == 8);
  EXPECT_TRUE(plan.nodes[1].gpu_time_microseconds >= 59.9);
  EXPECT_TRUE(plan.nodes[1].advisor_annotations.size() == 1);
  EXPECT_TRUE(plan.nodes[1].advisor_annotations[0].rule_id == "unrolled_slice_update_chain");
  // Parent tree links: src (0) -> SerialSliceUpdateChain (1) -> out_proj (2).
  EXPECT_TRUE(plan.nodes[0].parent_logical_id == 1);
  EXPECT_TRUE(plan.nodes[1].parent_logical_id == 2);

  // Boundary negative: a 3-step SliceUpdate sequence stays unfolded.
  VariantMeasurement short_run;
  add_test_node(short_run, "u0", "SliceUpdate", {16, 256}, 8192, 10.0, {});
  add_test_node(short_run, "u1", "SliceUpdate", {16, 256}, 8192, 10.0, {0});
  add_test_node(short_run, "u2", "SliceUpdate", {16, 256}, 8192, 10.0, {1});
  advisor_fixture::finalize_run(short_run);
  const LogicalPlan short_plan = lift_for_run(short_run, {});
  EXPECT_TRUE(short_plan.nodes.size() == 3);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_lift_prefill_llm_block_into_relational_operators_and_link_advisor_findings),
      TEST_CASE(should_classify_single_row_decode_and_serialize_json_and_html_panel),
      TEST_CASE(should_handle_empty_graph_and_generic_non_llm_workloads_honestly),
      TEST_CASE(should_classify_mixed_workload_when_both_single_and_multi_row_ops_appear),
      TEST_CASE(should_classify_custom_metal_kernels_collapse_views_and_preserve_4d_transpose_rows),
      TEST_CASE(should_escape_hostile_strings_and_ignore_out_of_range_advisor_positions),
      TEST_CASE(should_fold_unrolled_slice_update_chain_into_serial_operator_and_preserve_tree_order),
  });
}
