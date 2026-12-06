// Unit, component, and GPU integration tests for mixed CPU+GPU stream overlap
// and critical-path stall attribution (#68).

#include "gpu_timeline.h"
#include "json_value.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "mixed_stream_overlap.h"
#include "report_gantt_section.h"
#include "test_harness.h"

#include "mlx/mlx.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace mlx_perf;
using mlx::core::array;
using mlx::core::Device;
using mlx::core::Stream;

NodeTimeline make_gpu_node(const GraphNode* graph_node, double gpu_start, double gpu_end,
                           double wait_on_dep, std::vector<int> cross_stream_producers) {
  NodeTimeline node;
  node.node = graph_node;
  node.timestamps.has_gpu_window = true;
  node.timestamps.issue_started_microseconds = gpu_start - wait_on_dep;
  node.timestamps.issue_finished_microseconds = gpu_start - wait_on_dep;
  node.timestamps.gpu_started_microseconds = gpu_start;
  node.timestamps.gpu_finished_microseconds = gpu_end;
  node.timestamps.completed_microseconds = gpu_end;
  node.breakdown.wait_on_dependency_microseconds = wait_on_dep;
  node.breakdown.compute_microseconds = gpu_end - gpu_start;
  node.breakdown.is_compute_measured = true;
  node.has_cross_stream_input = !cross_stream_producers.empty();
  node.cross_stream_producer_positions = std::move(cross_stream_producers);
  return node;
}

NodeTimeline make_cpu_node(const GraphNode* graph_node, double cpu_start, double cpu_end) {
  NodeTimeline node;
  node.node = graph_node;
  node.timestamps.has_gpu_window = false;
  node.timestamps.issue_started_microseconds = cpu_start;
  node.timestamps.issue_finished_microseconds = cpu_start;
  node.timestamps.completed_microseconds = cpu_end;
  node.breakdown.compute_microseconds = cpu_end - cpu_start;
  node.breakdown.is_compute_measured = false;
  return node;
}

struct SyntheticMixedGraph {
  VariantMeasurement run;
  void init_nodes(int cpu_stream_idx, int gpu_stream_idx) {
    run.variant_name = "mixed";
    auto add_graph_node = [&](const char* label, const char* op_name, int stream_index) {
      GraphNode g{.handle = array(0.0f)};
      g.label = label;
      g.op_name = op_name;
      g.stream_index = stream_index;
      g.shape_string = "[4]";
      g.shape_dimensions = {4};
      g.dtype_string = "float32";
      g.has_primitive = true;
      run.timeline_graph.nodes.push_back(std::move(g));
    };
    add_graph_node("A", "Matmul", gpu_stream_idx);
    add_graph_node("B", "Load", cpu_stream_idx);
    add_graph_node("C", "Add", gpu_stream_idx);
    run.gpu_timeline.streams = {
        {gpu_stream_idx, true, 2, 0, 130, 130, 40, 0},
        {cpu_stream_idx, false, 1, 10, 110, 100, 100, 0},
    };
  }
};

// --- positive ---

void should_distinguish_hidden_parallel_cpu_work_from_critical_path_gpu_stalls() {
  // Case A: CPU node runs [10, 110] completely hidden behind GPU A [10, 120],
  // then GPU C runs [120, 130] with 0 dependency wait.
  SyntheticMixedGraph parallel_graph;
  parallel_graph.init_nodes(1, 0);
  parallel_graph.run.gpu_timeline.nodes = {
      make_gpu_node(&parallel_graph.run.timeline_graph.nodes[0], 10.0, 120.0, 0.0, {}),
      make_cpu_node(&parallel_graph.run.timeline_graph.nodes[1], 10.0, 110.0),
      make_gpu_node(&parallel_graph.run.timeline_graph.nodes[2], 120.0, 130.0, 0.0, {1}),
  };
  const MixedStreamOverlap parallel_overlap =
      analyze_mixed_stream_overlap(parallel_graph.run.gpu_timeline);
  EXPECT_TRUE(parallel_overlap.is_mixed());
  EXPECT_NEAR(parallel_overlap.gpu_busy_microseconds, 120.0, 1e-9);
  EXPECT_NEAR(parallel_overlap.cpu_stream_busy_microseconds, 100.0, 1e-9);
  EXPECT_NEAR(parallel_overlap.overlapped_cpu_gpu_microseconds, 100.0, 1e-9);
  EXPECT_NEAR(parallel_overlap.gpu_stalled_on_cpu_microseconds, 0.0, 1e-9);
  EXPECT_TRUE(!parallel_overlap.node_position_to_overlap[0].is_measured);
  EXPECT_TRUE(parallel_overlap.node_position_to_overlap[1].is_measured);
  EXPECT_NEAR(parallel_overlap.node_position_to_overlap[1].overlapped_with_gpu_microseconds,
              100.0, 1e-9);
  EXPECT_NEAR(parallel_overlap.node_position_to_overlap[1].critical_path_gpu_stall_microseconds,
              0.0, 1e-9);

  // Case B: GPU A finishes at 30, CPU B runs [10, 110], GPU C waits [30, 110]
  // on CPU B (GPU idle for 80 µs) then runs [110, 130].
  SyntheticMixedGraph stalled_graph;
  stalled_graph.init_nodes(1, 0);
  stalled_graph.run.gpu_timeline.nodes = {
      make_gpu_node(&stalled_graph.run.timeline_graph.nodes[0], 10.0, 30.0, 0.0, {}),
      make_cpu_node(&stalled_graph.run.timeline_graph.nodes[1], 10.0, 110.0),
      make_gpu_node(&stalled_graph.run.timeline_graph.nodes[2], 110.0, 130.0, 80.0, {1}),
  };
  const MixedStreamOverlap stalled_overlap =
      analyze_mixed_stream_overlap(stalled_graph.run.gpu_timeline);
  EXPECT_NEAR(stalled_overlap.gpu_busy_microseconds, 40.0, 1e-9);
  EXPECT_NEAR(stalled_overlap.cpu_stream_busy_microseconds, 100.0, 1e-9);
  EXPECT_NEAR(stalled_overlap.overlapped_cpu_gpu_microseconds, 20.0, 1e-9);
  EXPECT_NEAR(stalled_overlap.gpu_stalled_on_cpu_microseconds, 80.0, 1e-9);
  EXPECT_NEAR(stalled_overlap.node_position_to_overlap[1].overlapped_with_gpu_microseconds,
              20.0, 1e-9);
  EXPECT_NEAR(stalled_overlap.node_position_to_overlap[1].critical_path_gpu_stall_microseconds,
              80.0, 1e-9);
}

void should_serialize_mixed_overlap_in_json_and_highlight_critical_cpu_nodes_in_html() {
  SyntheticMixedGraph stalled_graph;
  stalled_graph.init_nodes(1, 0);
  stalled_graph.run.gpu_timeline.timeline_wall_microseconds = 130.0;
  stalled_graph.run.gpu_timeline.nodes = {
      make_gpu_node(&stalled_graph.run.timeline_graph.nodes[0], 10.0, 30.0, 0.0, {}),
      make_cpu_node(&stalled_graph.run.timeline_graph.nodes[1], 10.0, 110.0),
      make_gpu_node(&stalled_graph.run.timeline_graph.nodes[2], 110.0, 130.0, 80.0, {1}),
  };
  const JsonValue doc = parse_json(write_json(build_measurement_document(stalled_graph.run)));
  const JsonValue& job_overlap = doc.at("job").at("mixed_stream_overlap");
  EXPECT_TRUE(!job_overlap.is_null());
  EXPECT_NEAR(job_overlap.at("overlapped_cpu_gpu_us").as_number(), 20.0, 1e-9);
  EXPECT_NEAR(job_overlap.at("gpu_stalled_on_cpu_us").as_number(), 80.0, 1e-9);

  const auto& nodes = doc.at("nodes").as_array();
  EXPECT_TRUE(nodes[0].at("overlapped_with_gpu_us").is_null());
  EXPECT_TRUE(nodes[0].at("critical_path_gpu_stall_us").is_null());
  EXPECT_NEAR(nodes[1].at("overlapped_with_gpu_us").as_number(), 20.0, 1e-9);
  EXPECT_NEAR(nodes[1].at("critical_path_gpu_stall_us").as_number(), 80.0, 1e-9);

  const ReportInputs report_inputs{"Mixed", stalled_graph.run.timeline_graph,
                                   stalled_graph.run.gpu_timeline,
                                   stalled_graph.run.serial_telemetry,
                                   stalled_graph.run.job_totals, {}};
  const std::string html = render_gantt_section(report_inputs);
  EXPECT_TRUE(html.find("mixed-overlap-cards") != std::string::npos);
  EXPECT_TRUE(html.find("GPU stalled on CPU") != std::string::npos);
  EXPECT_TRUE(html.find("critical-path-cpu") != std::string::npos);
}

void should_measure_a_real_mixed_cpu_and_gpu_mlx_graph() {
  const Stream cpu_stream = mlx::core::new_stream(Device::cpu);
  const Stream gpu_stream = mlx::core::new_stream(Device::gpu);
  array cpu_input = mlx::core::ones({256, 256}, mlx::core::float32, cpu_stream);
  array gpu_input = mlx::core::ones({256, 256}, mlx::core::float32, gpu_stream);
  mlx::core::eval({cpu_input, gpu_input});

  const array cpu_branch = mlx::core::matmul(cpu_input, cpu_input, cpu_stream);
  const array gpu_branch = mlx::core::matmul(gpu_input, gpu_input, gpu_stream);
  const array joined = mlx::core::add(cpu_branch, gpu_branch, gpu_stream);

  const CapturedGraph graph = capture_graph({joined});
  const GpuTimeline timeline =
      capture_gpu_timeline(graph, {{cpu_stream.index, cpu_stream}, {gpu_stream.index, gpu_stream}});
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(timeline);
  EXPECT_TRUE(overlap.is_mixed());
  EXPECT_TRUE(overlap.gpu_busy_microseconds > 0.0);
  EXPECT_TRUE(overlap.cpu_stream_busy_microseconds > 0.0);
}

// --- edge / boundary ---

void should_not_count_stall_while_another_gpu_stream_keeps_the_gpu_busy() {
  SyntheticMixedGraph multi_gpu;
  multi_gpu.init_nodes(2, 0);
  // Add a second GPU stream (stream 1) busy during [30, 70].
  GraphNode g3{.handle = array(0.0f)};
  g3.label = "D";
  g3.op_name = "Matmul";
  g3.stream_index = 1;
  g3.shape_string = "[4]";
  g3.shape_dimensions = {4};
  g3.dtype_string = "float32";
  g3.has_primitive = true;
  multi_gpu.run.timeline_graph.nodes.push_back(std::move(g3));
  multi_gpu.run.gpu_timeline.streams.push_back({1, true, 1, 30, 70, 40, 40, 0});
  multi_gpu.run.gpu_timeline.nodes = {
      make_gpu_node(&multi_gpu.run.timeline_graph.nodes[0], 10.0, 30.0, 0.0, {}),
      make_cpu_node(&multi_gpu.run.timeline_graph.nodes[1], 10.0, 110.0),
      make_gpu_node(&multi_gpu.run.timeline_graph.nodes[2], 110.0, 130.0, 80.0, {1}),
      make_gpu_node(&multi_gpu.run.timeline_graph.nodes[3], 30.0, 70.0, 0.0, {}),
  };
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(multi_gpu.run.gpu_timeline);
  // GPU busy [10,70] U [110,130] = 80 µs; CPU [10,110] overlaps [10,70] = 60 µs;
  // GPU idle while waiting on CPU is only [70,110] = 40 µs.
  EXPECT_NEAR(overlap.gpu_busy_microseconds, 80.0, 1e-9);
  EXPECT_NEAR(overlap.overlapped_cpu_gpu_microseconds, 60.0, 1e-9);
  EXPECT_NEAR(overlap.gpu_stalled_on_cpu_microseconds, 40.0, 1e-9);
  EXPECT_NEAR(overlap.node_position_to_overlap[1].critical_path_gpu_stall_microseconds, 40.0, 1e-9);
}

void should_compute_job_level_cpu_stall_in_per_stage_granularity() {
  GpuTimeline stage_timeline;
  stage_timeline.granularity = TimelineGranularity::per_stage;
  stage_timeline.streams = {
      {0, true, 1, 0.0, 130.0, 130.0, 20.0, 80.0},
      {1, false, 1, 10.0, 110.0, 100.0, 100.0, 0.0},
  };
  StageTimeline cpu_stage;
  cpu_stage.stage_name = "stage_0";
  cpu_stage.stream_index = 1;
  cpu_stage.timestamps.issue_started_microseconds = 10.0;
  cpu_stage.timestamps.completed_microseconds = 110.0;
  cpu_stage.breakdown.compute_microseconds = 100.0;

  StageTimeline gpu_stage;
  gpu_stage.stage_name = "stage_1";
  gpu_stage.stream_index = 0;
  gpu_stage.timestamps.has_gpu_window = true;
  gpu_stage.timestamps.issue_started_microseconds = 30.0;
  gpu_stage.timestamps.gpu_started_microseconds = 110.0;
  gpu_stage.timestamps.gpu_finished_microseconds = 130.0;
  gpu_stage.timestamps.completed_microseconds = 130.0;
  gpu_stage.breakdown.wait_on_dependency_microseconds = 80.0;
  gpu_stage.breakdown.compute_microseconds = 20.0;
  gpu_stage.cross_stream_producer_stage_positions = {0, -1, 99};

  stage_timeline.stages = {cpu_stage, gpu_stage};
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(stage_timeline);
  EXPECT_TRUE(overlap.is_mixed());
  EXPECT_NEAR(overlap.gpu_busy_microseconds, 20.0, 1e-9);
  EXPECT_NEAR(overlap.cpu_stream_busy_microseconds, 100.0, 1e-9);
  EXPECT_NEAR(overlap.overlapped_cpu_gpu_microseconds, 0.0, 1e-9);
  EXPECT_NEAR(overlap.gpu_stalled_on_cpu_microseconds, 80.0, 1e-9);
}

void should_ignore_out_of_range_producer_positions_and_null_nodes() {
  SyntheticMixedGraph graph;
  graph.init_nodes(1, 0);
  NodeTimeline null_node;
  graph.run.gpu_timeline.nodes = {
      make_gpu_node(&graph.run.timeline_graph.nodes[0], 10.0, 30.0, 0.0, {}),
      make_cpu_node(&graph.run.timeline_graph.nodes[1], 10.0, 110.0),
      make_gpu_node(&graph.run.timeline_graph.nodes[2], 110.0, 130.0, 80.0, {-1, 42, 1}),
      null_node,
  };
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(graph.run.gpu_timeline);
  EXPECT_NEAR(overlap.gpu_stalled_on_cpu_microseconds, 80.0, 1e-9);
  EXPECT_TRUE(!overlap.node_position_to_overlap[3].is_measured);
}

// --- negative ---

void should_emit_null_mixed_overlap_for_pure_gpu_graphs() {
  VariantMeasurement gpu_only;
  gpu_only.variant_name = "gpu_only";
  gpu_only.gpu_timeline.streams = {{0, true, 1, 0, 10, 10, 10, 0}};
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(gpu_only.gpu_timeline);
  EXPECT_TRUE(!overlap.is_mixed());
  EXPECT_TRUE(build_mixed_stream_overlap_record(overlap).is_null());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_distinguish_hidden_parallel_cpu_work_from_critical_path_gpu_stalls),
      TEST_CASE(should_serialize_mixed_overlap_in_json_and_highlight_critical_cpu_nodes_in_html),
      TEST_CASE(should_measure_a_real_mixed_cpu_and_gpu_mlx_graph),
      TEST_CASE(should_not_count_stall_while_another_gpu_stream_keeps_the_gpu_busy),
      TEST_CASE(should_compute_job_level_cpu_stall_in_per_stage_granularity),
      TEST_CASE(should_ignore_out_of_range_producer_positions_and_null_nodes),
      TEST_CASE(should_emit_null_mixed_overlap_for_pure_gpu_graphs),
  });
}
