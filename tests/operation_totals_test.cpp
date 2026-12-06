// Unit and component tests for operation_totals and
// report_operation_totals_section (#69): per-kernel/per-shape grouping, GPU
// compute sum identity, aggregate roofline judgement, paired comparison
// deltas, JSON serialization, and HTML rendering. No GPU.

#include "json_value.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "operation_totals.h"
#include "report_fixture.h"
#include "report_operation_totals_section.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

const MachineCeilings ROUND_CEILINGS{true, 1e9, 1e12, "bfloat16", {}};

void add_measured_node(VariantMeasurement& run, const std::string& label,
                       const std::string& op_name, const std::string& kernel_name,
                       std::vector<int> shape_dimensions, const std::string& shape_string,
                       const std::string& dtype_string, double compute_us, double serial_us,
                       std::uint64_t bytes_read, std::uint64_t bytes_written,
                       bool has_arithmetic, double arithmetic_ops) {
  GraphNode node{.handle = mlx::core::array(0.0f)};
  node.label = label;
  node.op_name = op_name;
  node.kernel_name = kernel_name;
  node.shape_dimensions = std::move(shape_dimensions);
  node.shape_string = shape_string;
  node.dtype_string = dtype_string;
  node.has_primitive = true;
  node.work.bytes_read = bytes_read;
  node.work.bytes_written = bytes_written;
  node.work.is_arithmetic_counted = has_arithmetic;
  node.work.arithmetic_operations = arithmetic_ops;
  run.timeline_graph.nodes.push_back(std::move(node));
  run.timeline_graph.topological.push_back(run.timeline_graph.nodes.size() - 1);

  NodeTimeline timeline_node;
  timeline_node.breakdown.compute_microseconds = compute_us;
  timeline_node.breakdown.is_compute_measured = true;
  run.gpu_timeline.nodes.push_back(timeline_node);
  run.gpu_timeline.measured_gpu_compute_microseconds += compute_us;
  ++run.gpu_timeline.gpu_measured_node_count;

  KernelDispatch launch;
  launch.grid = {16, 1, 1};
  launch.threads_per_threadgroup = {256, 1, 1};
  run.serial_telemetry.attributed_nodes.push_back(
      {nullptr, serial_us, 0, 0, {launch}});
}

void bind_node_pointers(VariantMeasurement& run) {
  for (std::size_t index = 0; index < run.timeline_graph.nodes.size(); ++index) {
    run.gpu_timeline.nodes[index].node = &run.timeline_graph.nodes[index];
    run.serial_telemetry.attributed_nodes[index].node = &run.timeline_graph.nodes[index];
  }
}

VariantMeasurement build_multi_layer_run() {
  VariantMeasurement run;
  run.variant_name = "multi_layer";
  run.machine_ceilings = ROUND_CEILINGS;
  // Two identical QuantizedMatmul nodes (layer 0 & layer 1) + one RMSNorm + one custom kernel.
  add_measured_node(run, "A", "QuantizedMatmul", "", {1, 2048}, "[1, 2048]", "bfloat16",
                    40.0, 50.0, 30'000, 4'000, true, 10e6);
  add_measured_node(run, "B", "RMSNorm", "", {1, 2048}, "[1, 2048]", "bfloat16",
                    10.0, 15.0, 4'000, 4'000, false, 0.0);
  add_measured_node(run, "C", "QuantizedMatmul", "", {1, 2048}, "[1, 2048]", "bfloat16",
                    60.0, 70.0, 30'000, 4'000, true, 10e6);
  add_measured_node(run, "D", "CustomKernel", "custom_kernel_fused_proj", {1, 512},
                    "[1, 512]", "bfloat16", 20.0, 25.0, 2'000, 1'000, true, 18e6);
  bind_node_pointers(run);
  return run;
}

// --- positive ---

void should_group_by_op_kernel_shape_and_dtype_and_match_total_gpu_compute() {
  const VariantMeasurement run = build_multi_layer_run();
  const std::vector<OperationTotal> totals =
      compute_operation_totals(run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  EXPECT_TRUE(totals.size() == 3);
  // Sorted descending by GPU compute: QuantizedMatmul (100 µs), CustomKernel (20 µs), RMSNorm (10 µs).
  EXPECT_TRUE(totals[0].key.op_name == "QuantizedMatmul");
  EXPECT_TRUE(totals[0].node_count == 2);
  EXPECT_NEAR(totals[0].total_compute_microseconds, 100.0, 1e-9);
  EXPECT_NEAR(totals[0].share_of_gpu_execution, 100.0 / 130.0, 1e-9);
  EXPECT_NEAR(totals[0].total_serial_duration_microseconds, 120.0, 1e-9);
  EXPECT_TRUE(totals[0].total_work.bytes_read == 60'000);
  EXPECT_TRUE(totals[0].total_work.bytes_written == 8'000);
  EXPECT_NEAR(totals[0].total_work.arithmetic_operations, 20e6, 1e-6);
  EXPECT_TRUE(totals[0].work_judgement.limited_by == WorkLimit::data_movement);

  EXPECT_TRUE(totals[1].key.kernel_name == "custom_kernel_fused_proj");
  EXPECT_TRUE(totals[1].work_judgement.limited_by == WorkLimit::arithmetic);

  double summed_compute_us = 0.0;
  for (const OperationTotal& group_total : totals) {
    summed_compute_us += group_total.total_compute_microseconds;
  }
  EXPECT_NEAR(summed_compute_us, run.gpu_timeline.measured_gpu_compute_microseconds, 1e-9);
}

void should_serialize_operation_totals_in_the_measurement_document() {
  const VariantMeasurement run = build_multi_layer_run();
  const JsonValue document = parse_json(write_json(build_measurement_document(run)));
  const JsonValue::Array& totals_array = document.at("operation_totals").as_array();
  EXPECT_TRUE(totals_array.size() == 3);
  EXPECT_TRUE(totals_array[0].at("op_name").as_string() == "QuantizedMatmul");
  EXPECT_TRUE(totals_array[0].at("kernel_name").is_null());
  EXPECT_TRUE(totals_array[0].at("node_count").as_number() == 2);
  EXPECT_NEAR(totals_array[0].at("total_compute_us").as_number(), 100.0, 1e-9);
  EXPECT_TRUE(totals_array[0].at("limited_by").as_string() == "data_movement");
  EXPECT_TRUE(totals_array[1].at("kernel_name").as_string() == "custom_kernel_fused_proj");
  EXPECT_TRUE(totals_array[2].at("total_arithmetic_ops").is_null());
}

void should_render_sortable_single_and_paired_rollup_tables() {
  const VariantMeasurement baseline = build_multi_layer_run();
  VariantMeasurement candidate = build_multi_layer_run();
  candidate.variant_name = "optimized";
  candidate.gpu_timeline.nodes[0].breakdown.compute_microseconds = 20.0;
  candidate.gpu_timeline.nodes[2].breakdown.compute_microseconds = 30.0;
  candidate.gpu_timeline.measured_gpu_compute_microseconds = 80.0;

  const ReportInputs report_inputs{"Multi-layer", baseline.timeline_graph, baseline.gpu_timeline,
                                   baseline.serial_telemetry, baseline.job_totals,
                                   baseline.machine_ceilings};
  const std::string single_html = render_operation_totals_section(report_inputs);
  EXPECT_TRUE(single_html.find("id=\"operation-totals\"") != std::string::npos);
  EXPECT_TRUE(single_html.find("Totals by kernel and shape") != std::string::npos);
  EXPECT_TRUE(single_html.find("QuantizedMatmul") != std::string::npos);
  EXPECT_TRUE(single_html.find("custom_kernel_fused_proj") != std::string::npos);

  const std::string comparison_html =
      render_comparison_operation_totals_section(baseline, candidate);
  EXPECT_TRUE(comparison_html.find("id=\"operation-totals\"") != std::string::npos);
  EXPECT_TRUE(comparison_html.find("-50.0%") != std::string::npos);
  EXPECT_TRUE(comparison_html.find("−50.0 µs") != std::string::npos);
}

// --- edge / boundary ---

void should_null_gpu_compute_and_share_for_per_stage_runs() {
  VariantMeasurement stage_run = build_multi_layer_run();
  stage_run.gpu_timeline.granularity = TimelineGranularity::per_stage;
  const JsonValue totals_json = build_operation_totals_record(
      compute_operation_totals(stage_run.gpu_timeline, stage_run.serial_telemetry,
                               stage_run.machine_ceilings));
  EXPECT_TRUE(totals_json.as_array().size() == 3);
  EXPECT_TRUE(totals_json.as_array()[0].at("total_compute_us").is_null());
  EXPECT_TRUE(totals_json.as_array()[0].at("share_of_gpu_execution").is_null());
  EXPECT_NEAR(totals_json.as_array()[0].at("total_serial_duration_us").as_number(), 120.0, 1e-9);
}

void should_handle_empty_graphs_cleanly() {
  VariantMeasurement empty_run;
  const std::vector<OperationTotal> totals = compute_operation_totals(
      empty_run.gpu_timeline, empty_run.serial_telemetry, empty_run.machine_ceilings);
  EXPECT_TRUE(totals.empty());
  const ReportInputs report_inputs{"Empty", empty_run.timeline_graph, empty_run.gpu_timeline,
                                   empty_run.serial_telemetry, empty_run.job_totals,
                                   empty_run.machine_ceilings};
  EXPECT_TRUE(render_operation_totals_section(report_inputs).empty());
}

// --- negative ---

void should_escape_hostile_kernel_names_and_avoid_zero_division() {
  VariantMeasurement run;
  add_measured_node(run, "A", "CustomKernel", "bad_<script>", {4}, "[4]", "float32",
                    0.0, 5.0, 16, 16, false, 0.0);
  bind_node_pointers(run);
  const std::vector<OperationTotal> totals =
      compute_operation_totals(run.gpu_timeline, run.serial_telemetry, ROUND_CEILINGS);
  EXPECT_TRUE(!totals[0].has_share_of_gpu_execution);
  const ReportInputs report_inputs{"Hostile", run.timeline_graph, run.gpu_timeline,
                                   run.serial_telemetry, run.job_totals, ROUND_CEILINGS};
  const std::string html = render_operation_totals_section(report_inputs);
  EXPECT_TRUE(html.find("bad_&lt;script&gt;") != std::string::npos);
  EXPECT_TRUE(html.find("<script>") == std::string::npos);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_group_by_op_kernel_shape_and_dtype_and_match_total_gpu_compute),
      TEST_CASE(should_serialize_operation_totals_in_the_measurement_document),
      TEST_CASE(should_render_sortable_single_and_paired_rollup_tables),
      TEST_CASE(should_null_gpu_compute_and_share_for_per_stage_runs),
      TEST_CASE(should_handle_empty_graphs_cleanly),
      TEST_CASE(should_escape_hostile_kernel_names_and_avoid_zero_division),
  });
}
