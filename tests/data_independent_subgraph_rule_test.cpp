// Unit and integration tests for data_independent_subgraph_rule (#128):
// detecting tiny zero-activation constant/index/scalar GPU subgraphs and
// cross-layer duplicated mask/index subgraphs via structural hashing.

#include "advisor_fixture.h"
#include "advisor_rules/data_independent_subgraph_rule.h"
#include "gpu_timeline.h"
#include "graph_model.h"
#include "operation_totals.h"
#include "plan_advisor.h"
#include "test_harness.h"

#include "mlx/mlx.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

std::vector<AdvisorFinding> run_data_independent_rule(const VariantMeasurement& run) {
  const std::vector<OperationTotal> totals =
      compute_operation_totals(run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  std::vector<AdvisorFinding> findings;
  evaluate_data_independent_subgraph_rule(context, findings);
  return findings;
}

int append_causal_mask_layer(VariantMeasurement& run,
                             int layer_idx,
                             int activation_producer,
                             const std::string& arange_state = "arange:0,128,1") {
  advisor_fixture::SyntheticNodeSpec q_arange;
  q_arange.label = "QA" + std::to_string(layer_idx);
  q_arange.op_name = "Arange";
  q_arange.shape_dimensions = {8};
  q_arange.shape_string = "[8]";
  q_arange.dtype_string = "int32";
  q_arange.output_bytes = 32;
  q_arange.compute_us = 3.0;
  q_arange.serial_us = 3.0;
  q_arange.primitive_state_signature = "arange:0,8,1";
  const int qa_pos = advisor_fixture::append_node(run, q_arange);

  advisor_fixture::SyntheticNodeSpec q_exp;
  q_exp.label = "QE" + std::to_string(layer_idx);
  q_exp.op_name = "ExpandDims";
  q_exp.shape_dimensions = {8, 1};
  q_exp.shape_string = "[8, 1]";
  q_exp.dtype_string = "int32";
  q_exp.output_bytes = 32;
  q_exp.input_positions = {qa_pos};
  q_exp.compute_us = 0.0;
  q_exp.serial_us = 0.0;
  q_exp.launch_kernel = false;
  const int qe_pos = advisor_fixture::append_node(run, q_exp);

  advisor_fixture::SyntheticNodeSpec k_arange;
  k_arange.label = "KA" + std::to_string(layer_idx);
  k_arange.op_name = "Arange";
  k_arange.shape_dimensions = {128};
  k_arange.shape_string = "[128]";
  k_arange.dtype_string = "int32";
  k_arange.output_bytes = 512;
  k_arange.compute_us = 3.0;
  k_arange.serial_us = 3.0;
  k_arange.primitive_state_signature = arange_state;
  const int ka_pos = advisor_fixture::append_node(run, k_arange);

  const int le_pos = advisor_fixture::append_node(
      run, {"LE" + std::to_string(layer_idx), "GreaterEqual", {8, 128}, "[8, 128]", "bool", 1024,
            0, {qe_pos, ka_pos}, 4.0});
  const int where_pos = advisor_fixture::append_node(
      run, {"WH" + std::to_string(layer_idx), "Where", {8, 128}, "[8, 128]", "bfloat16", 2048,
            0, {le_pos}, 5.0});
  return advisor_fixture::append_node(
      run, {"SDPA" + std::to_string(layer_idx), "ScaledDotProductAttention", {1, 8, 8, 64},
            "[1, 8, 8, 64]", "bfloat16", 8192, 0, {activation_producer, where_pos}, 45.0});
}

// --- positive ---

void should_flag_tiny_zero_activation_index_subgraph_and_recommend_host_computation() {
  VariantMeasurement run;
  const int act = advisor_fixture::append_node(
      run, {"ACT", "RMSNorm", {1, 16, 2048}, "[1, 16, 2048]", "bfloat16", 65536, 0, {}, 15.0});
  const int ar = advisor_fixture::append_node(
      run, {"AR", "Arange", {16}, "[16]", "int32", 64, 0, {}, 3.0});
  const int add = advisor_fixture::append_node(
      run, {"ADD", "Add", {16}, "[16]", "int32", 64, 0, {ar}, 3.5});
  const int cast = advisor_fixture::append_node(
      run, {"CAST", "AsType", {16}, "[16]", "int32", 64, 0, {add}, 3.0});
  const int blk = advisor_fixture::append_node(
      run, {"BLK", "FloorDivide", {16}, "[16]", "int32", 64, 0, {cast}, 3.5});
  advisor_fixture::append_node(
      run, {"GATHER", "Take", {1, 16, 2048}, "[1, 16, 2048]", "bfloat16", 65536, 0, {act, blk}, 25.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_data_independent_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "tiny_data_independent_gpu_subgraph");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{ar, add, cast, blk}));
  EXPECT_TRUE(findings[0].evidence.at("gpu_launches") == "4");
  EXPECT_TRUE(findings[0].evidence.at("output_elements") == "16");
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 12.9);
  EXPECT_TRUE(findings[0].recommendation.find("host") != std::string::npos);
}

void should_flag_single_element_scalar_full_launched_on_gpu() {
  VariantMeasurement run;
  const int act = advisor_fixture::append_node(
      run, {"ACT", "RMSNorm", {1, 8, 1024}, "[1, 8, 1024]", "float32", 32768, 0, {}, 12.0});
  const int scale = advisor_fixture::append_node(
      run, {"SC", "Full", {}, "[]", "float32", 4, 0, {}, 4.0});
  advisor_fixture::append_node(
      run, {"MUL", "Multiply", {1, 8, 1024}, "[1, 8, 1024]", "float32", 32768, 0, {act, scale}, 10.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_data_independent_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "tiny_data_independent_gpu_subgraph");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{scale}));
  EXPECT_TRUE(findings[0].evidence.at("output_elements") == "1");
}

void should_group_duplicated_causal_mask_subgraphs_across_layers_by_structural_hash() {
  VariantMeasurement run;
  int hidden = advisor_fixture::append_node(
      run, {"IN", "RMSNorm", {1, 8, 512}, "[1, 8, 512]", "bfloat16", 8192, 0, {}, 10.0});
  for (int layer = 0; layer < 4; ++layer) {
    hidden = append_causal_mask_layer(run, layer, hidden);
  }
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_data_independent_rule(run);
  // All 4 identical 5-op mask subgraphs collapse into ONE duplicated finding
  // without emitting 4 redundant tiny_data_independent_gpu_subgraph findings.
  EXPECT_TRUE(findings.size() == 1);
  const AdvisorFinding& finding = findings.front();
  EXPECT_TRUE(finding.rule_id == "duplicated_mask_or_index_subgraph");
  EXPECT_TRUE(finding.evidence.at("instance_count") == "4");
  EXPECT_TRUE(finding.evidence.at("redundant_instance_count") == "3");
  EXPECT_TRUE(finding.evidence.at("ops_per_instance") == "5");
  EXPECT_TRUE(finding.node_positions.size() == 20);
  // Each instance costs 3 + 0 + 3 + 4 + 5 = 15 µs; 3 redundant instances save 45 µs.
  EXPECT_TRUE(finding.estimated_savings_microseconds >= 44.9);
  EXPECT_TRUE(finding.estimated_savings_microseconds <= 45.1);
}

void should_detect_duplicated_masks_and_distinguish_distinct_constants_on_live_mlx_graph() {
  namespace mx = mlx::core;
  mx::array hidden = mx::ones({1, 32, 32}, mx::float32);
  mx::eval({hidden});

  mx::array cur = hidden;
  for (int layer = 0; layer < 3; ++layer) {
    mx::array q_idx = mx::expand_dims(mx::arange(0, 32, 1, mx::int32), 1);
    mx::array k_idx = mx::expand_dims(mx::arange(0, 32, 1, mx::int32), 0);
    mx::array mask = mx::where(mx::greater_equal(q_idx, k_idx),
                               mx::array(0.0f), mx::array(-1e9f));
    cur = mx::add(cur, mask);
  }
  // A 4th layer uses a DIFFERENT scalar mask penalty (-5.0f) and different step,
  // which must NOT be falsely merged into the 3-layer identical group.
  mx::array different_idx = mx::arange(0, 64, 2, mx::int32);
  mx::array different_mask = mx::where(
      mx::greater_equal(mx::expand_dims(different_idx, 1), mx::expand_dims(different_idx, 0)),
      mx::array(0.0f), mx::array(-5.0f));
  cur = mx::add(cur, different_mask);

  const CapturedGraph graph = capture_graph({cur});
  const auto streams = collect_streams(graph);
  const GpuTimeline timeline = capture_gpu_timeline(graph, streams);
  RunTelemetry telemetry;
  JobTotals totals;
  const std::vector<AdvisorFinding> findings = analyze_measurement_plan(
      graph, timeline, telemetry, totals, advisor_fixture::TEST_MACHINE_CEILINGS);

  const auto dup_it = std::find_if(findings.begin(), findings.end(), [](const AdvisorFinding& f) {
    return f.rule_id == "duplicated_mask_or_index_subgraph";
  });
  EXPECT_TRUE(dup_it != findings.end());
  EXPECT_TRUE(dup_it->evidence.at("instance_count") == "3");
  EXPECT_TRUE(dup_it->evidence.at("redundant_instance_count") == "2");
}

// --- edge / boundary ---

void should_enforce_sixteen_kib_output_boundary_for_single_instance_subgraphs() {
  // Exactly 16 KiB (4096 int32s) -> flagged.
  VariantMeasurement boundary_ok;
  const int ar_ok = advisor_fixture::append_node(
      boundary_ok, {"AR", "Arange", {4096}, "[4096]", "int32", 16384, 0, {}, 4.0});
  advisor_fixture::append_node(
      boundary_ok, {"AD", "Add", {4096}, "[4096]", "int32", 16384, 0, {ar_ok}, 4.0});
  advisor_fixture::finalize_run(boundary_ok);
  const std::vector<AdvisorFinding> ok_findings = run_data_independent_rule(boundary_ok);
  EXPECT_TRUE(ok_findings.size() == 1);
  EXPECT_TRUE(ok_findings[0].rule_id == "tiny_data_independent_gpu_subgraph");

  // 16 KiB + 4 bytes (4097 int32s = 16388 B) -> not flagged as tiny.
  VariantMeasurement over_boundary;
  const int ar_big = advisor_fixture::append_node(
      over_boundary, {"AR", "Arange", {4097}, "[4097]", "int32", 16388, 0, {}, 4.0});
  advisor_fixture::append_node(
      over_boundary, {"AD", "Add", {4097}, "[4097]", "int32", 16388, 0, {ar_big}, 4.0});
  advisor_fixture::finalize_run(over_boundary);
  EXPECT_TRUE(run_data_independent_rule(over_boundary).empty());
}

// --- negative ---

void should_not_flag_activation_dependent_ops_random_generators_or_cpu_stream_indices() {
  // 1. Live MLX graph where Arange(16) is added to an evaluated 16-element
  // activation leaf tensor: Add depends on runtime data, not just constants.
  {
    namespace mx = mlx::core;
    mx::array runtime_activations = mx::ones({16}, mx::int32);
    mx::eval({runtime_activations});
    mx::array out = mx::floor_divide(mx::add(mx::arange(0, 16, 1, mx::int32), runtime_activations),
                                     mx::array(4));
    const CapturedGraph graph = capture_graph({out});
    const auto streams = collect_streams(graph);
    const GpuTimeline timeline = capture_gpu_timeline(graph, streams);
    RunTelemetry telemetry;
    JobTotals totals;
    const std::vector<OperationTotal> op_totals =
        compute_operation_totals(timeline, telemetry, advisor_fixture::TEST_MACHINE_CEILINGS);
    const PlanAdvisorContext context = build_plan_advisor_context(
        graph, timeline, telemetry, totals, advisor_fixture::TEST_MACHINE_CEILINGS, op_totals);
    std::vector<AdvisorFinding> findings;
    evaluate_data_independent_subgraph_rule(context, findings);
    EXPECT_TRUE(findings.empty());
  }

  // 2. Random generator op (RandomBits -> AsType -> Add) is stochastic, never constant.
  {
    VariantMeasurement rng_run;
    const int r0 = advisor_fixture::append_node(
        rng_run, {"RNG", "RandomBits", {16}, "[16]", "uint32", 64, 0, {}, 4.0});
    const int r1 = advisor_fixture::append_node(
        rng_run, {"CAST", "AsType", {16}, "[16]", "float32", 64, 0, {r0}, 3.0});
    advisor_fixture::append_node(
        rng_run, {"ADD", "Add", {16}, "[16]", "float32", 64, 0, {r1}, 3.0});
    advisor_fixture::finalize_run(rng_run);
    EXPECT_TRUE(run_data_independent_rule(rng_run).empty());
  }

  // 3. Index chain already placed on a CPU stream (is_gpu == false) must not be
  // flagged as GPU launch overhead.
  {
    VariantMeasurement cpu_run;
    const int ar = advisor_fixture::append_node(
        cpu_run, {"AR", "Arange", {16}, "[16]", "int32", 64, 1, {}, 2.0});
    advisor_fixture::append_node(
        cpu_run, {"FD", "FloorDivide", {16}, "[16]", "int32", 64, 1, {ar}, 2.0});
    advisor_fixture::finalize_run(cpu_run);
    cpu_run.gpu_timeline.streams[0].is_gpu = false;
    EXPECT_TRUE(run_data_independent_rule(cpu_run).empty());
  }
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_tiny_zero_activation_index_subgraph_and_recommend_host_computation),
      TEST_CASE(should_flag_single_element_scalar_full_launched_on_gpu),
      TEST_CASE(should_group_duplicated_causal_mask_subgraphs_across_layers_by_structural_hash),
      TEST_CASE(should_detect_duplicated_masks_and_distinguish_distinct_constants_on_live_mlx_graph),
      TEST_CASE(should_enforce_sixteen_kib_output_boundary_for_single_instance_subgraphs),
      TEST_CASE(should_not_flag_activation_dependent_ops_random_generators_or_cpu_stream_indices),
  });
}
