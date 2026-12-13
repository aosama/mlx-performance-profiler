// Performance-measurement test for #100: measures single-file HTML report size
// against large-model node counts (250, 1,000, and 4,000 nodes across repeated
// transformer/MoE layers) and enforces the size budget for lazy-embedded and
// compact archival reports. No GPU required.

#include "embedded_graph_document.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "report_fixture.h"
#include "report_writer.h"
#include "test_harness.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

double populate_large_model_layers(VariantMeasurement& variant, std::size_t layer_count,
                                   std::size_t nodes_per_layer) {
  static const char* const LAYER_OPS[] = {
      "RMSNorm", "QuantizedMatmul", "QuantizedMatmul", "QuantizedMatmul",
      "RoPE",    "ScaledDotProductAttention", "QuantizedMatmul", "Add",
      "RMSNorm", "GatherQMM", "SiLU", "Multiply", "GatherQMM", "Add",
  };
  constexpr std::size_t OP_COUNT = sizeof(LAYER_OPS) / sizeof(LAYER_OPS[0]);
  double cursor_microseconds = 0.0;
  for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
    StageTimeline stage;
    stage.stage_index = static_cast<int>(layer_index);
    stage.stage_name = "layer " + std::to_string(layer_index);
    stage.stream_index = 0;
    stage.timestamps = report_fixture::make_gpu_timestamps(
        cursor_microseconds, cursor_microseconds + 4.0, cursor_microseconds, 0.0,
        cursor_microseconds + 6.0, cursor_microseconds + 42.0, cursor_microseconds + 45.0);
    stage.breakdown = decompose_node_latency(stage.timestamps);
    for (std::size_t offset = 0; offset < nodes_per_layer; ++offset) {
      const std::size_t position = layer_index * nodes_per_layer + offset;
      GraphNode graph_node = report_fixture::make_graph_node(
          "n" + std::to_string(position), LAYER_OPS[offset % OP_COUNT], 0);
      graph_node.shape_dimensions = {1, 4096};
      graph_node.shape_string = "(1,4096)";
      graph_node.dtype_string = "float16";
      graph_node.output_bytes = 8192;
      variant.timeline_graph.nodes.push_back(std::move(graph_node));
      variant.timeline_graph.topological.push_back(static_cast<int>(position));
      stage.node_positions.push_back(static_cast<int>(position));
    }
    variant.gpu_timeline.stages.push_back(std::move(stage));
    cursor_microseconds += 46.0;
  }
  return cursor_microseconds;
}

void populate_large_model_timelines(VariantMeasurement& variant, std::size_t layer_count,
                                    std::size_t nodes_per_layer, double cursor_microseconds) {
  static const char* const KERNEL_NAMES[] = {
      "rms_norm_f16_v2",
      "affine_qmv_fast_n4_k64_f16_t32",
      "rope_traditional_f16",
      "sdpa_vector_128_f16",
      "binary_add_contiguous_f16",
      "gather_qmv_fast_n4_k64_f16_moe",
      "unary_silu_contiguous_f16",
      "binary_mul_contiguous_f16",
  };
  constexpr std::size_t KERNEL_COUNT = sizeof(KERNEL_NAMES) / sizeof(KERNEL_NAMES[0]);
  const std::size_t total_nodes = layer_count * nodes_per_layer;
  for (std::size_t position = 0; position < total_nodes; ++position) {
    const GraphNode* node_pointer = &variant.timeline_graph.nodes[position];
    NodeTimeline node_timeline;
    node_timeline.node = node_pointer;
    node_timeline.stage_position = static_cast<int>(position / nodes_per_layer);
    if (position > 0) {
      node_timeline.input_positions.push_back(static_cast<int>(position - 1));
      node_timeline.previous_on_stream_position = static_cast<int>(position - 1);
    }
    variant.gpu_timeline.nodes.push_back(std::move(node_timeline));
    KernelDispatch kernel_dispatch;
    kernel_dispatch.kernel_function_name = KERNEL_NAMES[position % KERNEL_COUNT];
    kernel_dispatch.grid_unit = DispatchGridUnit::threads;
    kernel_dispatch.grid = {4096, 1, 1};
    kernel_dispatch.threads_per_threadgroup = {128, 1, 1};
    variant.serial_telemetry.attributed_nodes.push_back(
        {node_pointer, 1.8, 0, 8192, {kernel_dispatch}});
  }
  variant.gpu_timeline.timeline_wall_microseconds = cursor_microseconds;
  variant.gpu_timeline.measured_gpu_compute_microseconds = static_cast<double>(layer_count) * 36.0;
  variant.gpu_timeline.gpu_measured_node_count = static_cast<int>(layer_count);
  variant.gpu_timeline.streams = {{0, true, static_cast<int>(total_nodes), 0.0, cursor_microseconds,
                                   cursor_microseconds, static_cast<double>(layer_count) * 36.0, 0.0}};
  variant.job_totals.job_wall_microseconds = cursor_microseconds * 0.9;
  variant.job_totals.job_wall_min_microseconds = cursor_microseconds * 0.88;
  variant.job_totals.job_wall_max_microseconds = cursor_microseconds * 0.93;
  variant.job_totals.sum_of_stages_microseconds = static_cast<double>(total_nodes) * 1.8;
}

void populate_large_model_variant(VariantMeasurement& variant, std::size_t layer_count,
                                  std::size_t nodes_per_layer) {
  const std::size_t total_nodes = layer_count * nodes_per_layer;
  variant.variant_name = "large_moe_decode";
  variant.gpu_timeline.granularity = TimelineGranularity::per_stage;
  variant.serial_telemetry.gpu_device_facts = {"Apple GPU", 32};
  variant.timeline_graph.stream_count = 1;
  variant.timeline_graph.nodes.reserve(total_nodes);
  variant.gpu_timeline.nodes.reserve(total_nodes);
  variant.serial_telemetry.attributed_nodes.reserve(total_nodes);
  variant.gpu_timeline.stages.reserve(layer_count);
  const double cursor_microseconds =
      populate_large_model_layers(variant, layer_count, nodes_per_layer);
  populate_large_model_timelines(variant, layer_count, nodes_per_layer, cursor_microseconds);
}

void should_measure_and_enforce_single_file_report_size_budget_at_large_model_scale() {
  struct ScaleCase {
    std::size_t layers;
    std::size_t nodes_per_layer;
  };
  const std::vector<ScaleCase> scale_cases = {
      {10, 25},   // 250 nodes
      {40, 25},   // 1,000 nodes
      {80, 50},   // 4,000 nodes (large dense / MoE decode scale)
  };

  for (const ScaleCase& scale_case : scale_cases) {
    const std::size_t node_count = scale_case.layers * scale_case.nodes_per_layer;
    VariantMeasurement variant;
    populate_large_model_variant(variant, scale_case.layers, scale_case.nodes_per_layer);
    const ReportInputs report_inputs{
        "Large MoE decode (" + std::to_string(node_count) + " nodes)",
        variant.timeline_graph,
        variant.gpu_timeline,
        variant.serial_telemetry,
        variant.job_totals,
        {},
    };

    const JsonValue measurement_document = build_measurement_document(variant);
    const std::string raw_pretty_json = write_json(measurement_document);
    const std::string embedded_lazy_json =
        write_embedded_graph_document(measurement_document, {false});
    const std::string embedded_compact_json =
        write_embedded_graph_document(measurement_document, {true});

    const std::string legacy_html = build_report_document(report_inputs, raw_pretty_json);
    const std::string lazy_html = build_report_document(report_inputs, embedded_lazy_json);
    const std::string compact_html =
        build_report_document(report_inputs, embedded_compact_json);

    std::printf(
        "  [size] %4zu nodes: raw_json=%6.1f KiB  legacy_html=%6.1f KiB  "
        "lazy_html=%6.1f KiB (%.1fx smaller)  compact_html=%6.1f KiB\n",
        node_count,
        static_cast<double>(raw_pretty_json.size()) / 1024.0,
        static_cast<double>(legacy_html.size()) / 1024.0,
        static_cast<double>(lazy_html.size()) / 1024.0,
        static_cast<double>(legacy_html.size()) / static_cast<double>(lazy_html.size()),
        static_cast<double>(compact_html.size()) / 1024.0);

    // Embedded store strictly shrinks as scale grows; compact drops even more.
    EXPECT_TRUE(embedded_lazy_json.size() < raw_pretty_json.size() / 4);
    EXPECT_TRUE(embedded_compact_json.size() < embedded_lazy_json.size());
    EXPECT_TRUE(compact_html.size() < lazy_html.size());
    EXPECT_TRUE(lazy_html.size() < legacy_html.size());

    // Single-file offline promise: zero external script or stylesheet links.
    EXPECT_TRUE(lazy_html.find("<script src=") == std::string::npos);
    EXPECT_TRUE(lazy_html.find("<link rel=\"stylesheet\"") == std::string::npos);
    EXPECT_TRUE(compact_html.find("id=\"timeline\"") != std::string::npos);
    EXPECT_TRUE(compact_html.find("id=\"tasks\"") != std::string::npos);
    EXPECT_TRUE(compact_html.find("id=\"plan-advisor\"") != std::string::npos);

    // Hard budget at 4,000-node large-model scale: stay well under 2.5 MiB.
    if (node_count >= 4000) {
      constexpr std::size_t MAX_SINGLE_FILE_BYTES_AT_4000_NODES = 2560 * 1024;
      EXPECT_TRUE(lazy_html.size() < MAX_SINGLE_FILE_BYTES_AT_4000_NODES);
      EXPECT_TRUE(compact_html.size() < MAX_SINGLE_FILE_BYTES_AT_4000_NODES);
      EXPECT_TRUE(lazy_html.size() * 4 < legacy_html.size());
    }
  }
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_measure_and_enforce_single_file_report_size_budget_at_large_model_scale),
  });
}
