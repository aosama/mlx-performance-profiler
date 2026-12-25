// Unit and integration tests for unrolled_slice_update_rule (#127): detecting
// serial SliceUpdate chains and wide per-row Slice -> Concatenate fan-ins.

#include "advisor_fixture.h"
#include "advisor_rules/unrolled_slice_update_rule.h"
#include "gpu_timeline.h"
#include "graph_model.h"
#include "node_work_estimate.h"
#include "operation_totals.h"
#include "plan_advisor.h"
#include "test_harness.h"

#include "mlx/mlx.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

std::vector<AdvisorFinding> run_unrolled_rule(const VariantMeasurement& run) {
  const std::vector<OperationTotal> totals =
      compute_operation_totals(run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  std::vector<AdvisorFinding> findings;
  evaluate_unrolled_slice_update_rule(context, findings);
  return findings;
}

void append_unrolled_row_copy_chain(VariantMeasurement& run,
                                    int step_count,
                                    bool contiguous_slots) {
  constexpr std::size_t DEST_BYTES = 1024ULL * 1024ULL;
  constexpr std::size_t ROW_BYTES = 4096ULL;
  const int src_pos = advisor_fixture::append_node(
      run, {"SRC", "Add", {64, 2048}, "[64, 2048]", "bfloat16", 64 * ROW_BYTES, 0, {}, 12.0});
  int prev_update_pos = -1;
  for (int step = 0; step < step_count; ++step) {
    const int target_slot = contiguous_slots ? step : step * 5;
    advisor_fixture::SyntheticNodeSpec slice_spec;
    slice_spec.label = "S" + std::to_string(step);
    slice_spec.op_name = "Slice";
    slice_spec.shape_dimensions = {1, 2048};
    slice_spec.shape_string = "[1, 2048]";
    slice_spec.output_bytes = ROW_BYTES;
    slice_spec.input_positions = {src_pos};
    slice_spec.compute_us = 4.0;
    slice_spec.serial_us = 4.0;
    slice_spec.slice_start_indices = {step, 0};
    slice_spec.slice_end_indices = {step + 1, 2048};
    slice_spec.slice_strides = {1, 1};
    const int slice_pos = advisor_fixture::append_node(run, slice_spec);

    advisor_fixture::SyntheticNodeSpec update_spec;
    update_spec.label = "U" + std::to_string(step);
    update_spec.op_name = "SliceUpdate";
    update_spec.shape_dimensions = {256, 2048};
    update_spec.shape_string = "[256, 2048]";
    update_spec.output_bytes = DEST_BYTES;
    update_spec.input_positions =
        prev_update_pos >= 0 ? std::vector<int>{prev_update_pos, slice_pos}
                             : std::vector<int>{slice_pos};
    update_spec.compute_us = 18.0;
    update_spec.serial_us = 18.0;
    update_spec.slice_start_indices = {target_slot, 0};
    update_spec.slice_end_indices = {target_slot + 1, 2048};
    update_spec.slice_strides = {1, 1};
    prev_update_pos = advisor_fixture::append_node(run, update_spec);
    GraphNode& update_node = run.timeline_graph.nodes[prev_update_pos];
    update_node.work.is_slice_update = true;
    update_node.work.slice_update_destination_bytes = DEST_BYTES;
    update_node.work.slice_update_patch_bytes = ROW_BYTES;
    update_node.work.donation_status = BufferDonationStatus::donated_in_place;
    update_node.work.bytes_read = ROW_BYTES;
    update_node.work.bytes_written = ROW_BYTES;
  }
  advisor_fixture::finalize_run(run);
}

// --- positive ---

void should_flag_contiguous_range_slice_update_chain_and_recommend_range_copy() {
  VariantMeasurement run;
  append_unrolled_row_copy_chain(run, 5, true);
  const std::vector<AdvisorFinding> findings = run_unrolled_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  const AdvisorFinding& finding = findings.front();
  EXPECT_TRUE(finding.rule_id == "unrolled_slice_update_chain");
  EXPECT_TRUE(finding.evidence.at("chain_length") == "5");
  EXPECT_TRUE(finding.evidence.at("feeder_slice_count") == "5");
  EXPECT_TRUE(finding.evidence.at("pattern_kind") == "contiguous_range_copy");
  // 5 Slice + 5 SliceUpdate = 10 nodes participating in the unrolled loop.
  EXPECT_TRUE(finding.node_positions.size() == 10);
  EXPECT_TRUE(finding.estimated_savings_microseconds > 90.0);
  EXPECT_TRUE(finding.recommendation.find("contiguous range SliceUpdate") != std::string::npos);
}

void should_flag_sparse_slot_slice_update_chain_and_recommend_batched_scatter() {
  VariantMeasurement run;
  append_unrolled_row_copy_chain(run, 4, false);
  const std::vector<AdvisorFinding> findings = run_unrolled_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  const AdvisorFinding& finding = findings.front();
  EXPECT_TRUE(finding.rule_id == "unrolled_slice_update_chain");
  EXPECT_TRUE(finding.evidence.at("pattern_kind") == "sparse_slot_scatter");
  EXPECT_TRUE(finding.recommendation.find("Take") != std::string::npos);
}

void should_flag_live_mlx_slice_update_loop_on_captured_graph() {
  namespace mx = mlx::core;
  mx::array source = mx::ones({8, 128}, mx::float32);
  mx::array destination = mx::zeros({32, 128}, mx::float32);
  mx::eval({source, destination});

  mx::array current = destination;
  for (int row = 0; row < 5; ++row) {
    mx::array row_patch = mx::slice(source, {row, 0}, {row + 1, 128});
    current = mx::slice_update(current, row_patch, {row, 0}, {row + 1, 128});
  }
  CapturedGraph graph = capture_graph({current});
  resolve_slice_update_donations(graph, nullptr);
  const auto streams = collect_streams(graph);
  const GpuTimeline timeline = capture_gpu_timeline(graph, streams);
  RunTelemetry telemetry;
  JobTotals totals;
  const std::vector<AdvisorFinding> findings = analyze_measurement_plan(
      graph, timeline, telemetry, totals, advisor_fixture::TEST_MACHINE_CEILINGS);

  const auto match = std::find_if(findings.begin(), findings.end(), [](const AdvisorFinding& f) {
    return f.rule_id == "unrolled_slice_update_chain";
  });
  EXPECT_TRUE(match != findings.end());
  EXPECT_TRUE(match->evidence.at("chain_length") == "5");
  EXPECT_TRUE(match->evidence.at("feeder_slice_count") == "5");
  EXPECT_TRUE(match->evidence.at("pattern_kind") == "contiguous_range_copy");
}

void should_flag_wide_per_row_slice_to_concatenate_fan_in() {
  VariantMeasurement run;
  const int src_pos = advisor_fixture::append_node(
      run, {"SRC", "Add", {32, 512}, "[32, 512]", "bfloat16", 32768, 0, {}, 8.0});
  std::vector<int> slice_positions;
  const int sparse_rows[4] = {0, 3, 9, 14};
  for (int idx = 0; idx < 4; ++idx) {
    advisor_fixture::SyntheticNodeSpec slice_spec;
    slice_spec.label = "RS" + std::to_string(idx);
    slice_spec.op_name = "Slice";
    slice_spec.shape_dimensions = {1, 512};
    slice_spec.shape_string = "[1, 512]";
    slice_spec.output_bytes = 1024;
    slice_spec.input_positions = {src_pos};
    slice_spec.compute_us = 4.5;
    slice_spec.serial_us = 4.5;
    slice_spec.slice_start_indices = {sparse_rows[idx], 0};
    slice_spec.slice_end_indices = {sparse_rows[idx] + 1, 512};
    slice_spec.slice_strides = {1, 1};
    slice_positions.push_back(advisor_fixture::append_node(run, slice_spec));
  }
  advisor_fixture::append_node(
      run, {"CAT", "Concatenate", {4, 512}, "[4, 512]", "bfloat16", 4096, 0, slice_positions, 9.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_unrolled_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "unrolled_per_row_slice_concat");
  EXPECT_TRUE(findings[0].evidence.at("slice_count") == "4");
  EXPECT_TRUE(findings[0].evidence.at("pattern_kind") == "indexed_row_gather");
  EXPECT_TRUE(findings[0].node_positions.size() == 5);
  EXPECT_TRUE(findings[0].recommendation.find("Take") != std::string::npos);
}

// --- edge / boundary ---

void should_accept_four_step_chain_at_minimum_threshold_and_ignore_three_step_chain() {
  VariantMeasurement three_step_run;
  append_unrolled_row_copy_chain(three_step_run, 3, true);
  EXPECT_TRUE(run_unrolled_rule(three_step_run).empty());

  VariantMeasurement four_step_run;
  append_unrolled_row_copy_chain(four_step_run, 4, true);
  const std::vector<AdvisorFinding> findings = run_unrolled_rule(four_step_run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].evidence.at("chain_length") == "4");
}

// --- negative ---

void should_not_flag_forked_slice_updates_or_multi_source_concatenate() {
  // Forked chain: U1 is also consumed by an external observer Add, breaking the
  // 4-step sequence into two 2-step linear segments (each < 4).
  VariantMeasurement forked_run;
  append_unrolled_row_copy_chain(forked_run, 4, true);
  // Node positions: 0=SRC, 1=S0, 2=U0, 3=S1, 4=U1, 5=S2, 6=U2, 7=S3, 8=U3.
  advisor_fixture::append_node(
      forked_run, {"OBS", "Add", {256, 2048}, "[256, 2048]", "bfloat16", 1024ULL * 1024ULL, 0, {4}, 5.0});
  advisor_fixture::finalize_run(forked_run);
  EXPECT_TRUE(run_unrolled_rule(forked_run).empty());

  // Concatenate over 4 Slices that read from DIFFERENT source tensors is a
  // legitimate multi-source join, not an unrolled single-source gather.
  VariantMeasurement distinct_sources_run;
  std::vector<int> slice_positions;
  for (int idx = 0; idx < 4; ++idx) {
    const int src = advisor_fixture::append_node(
        distinct_sources_run,
        {"SRC" + std::to_string(idx), "Add", {8, 512}, "[8, 512]", "bfloat16", 8192, 0, {}, 5.0});
    slice_positions.push_back(advisor_fixture::append_node(
        distinct_sources_run,
        {"S" + std::to_string(idx), "Slice", {1, 512}, "[1, 512]", "bfloat16", 1024, 0, {src}, 3.0}));
  }
  advisor_fixture::append_node(
      distinct_sources_run,
      {"CAT", "Concatenate", {4, 512}, "[4, 512]", "bfloat16", 4096, 0, slice_positions, 6.0});
  advisor_fixture::finalize_run(distinct_sources_run);
  EXPECT_TRUE(run_unrolled_rule(distinct_sources_run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_contiguous_range_slice_update_chain_and_recommend_range_copy),
      TEST_CASE(should_flag_sparse_slot_slice_update_chain_and_recommend_batched_scatter),
      TEST_CASE(should_flag_live_mlx_slice_update_loop_on_captured_graph),
      TEST_CASE(should_flag_wide_per_row_slice_to_concatenate_fan_in),
      TEST_CASE(should_accept_four_step_chain_at_minimum_threshold_and_ignore_three_step_chain),
      TEST_CASE(should_not_flag_forked_slice_updates_or_multi_source_concatenate),
  });
}
