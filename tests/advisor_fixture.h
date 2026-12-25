#pragma once

// Shared synthetic VariantMeasurement builder for pure GPU-free Plan Advisor
// unit and component tests (#75).

#include "measurement_session.h"

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace advisor_fixture {

using namespace mlx_perf;

inline const MachineCeilings TEST_MACHINE_CEILINGS{true, 400e9, 20e12, "bfloat16", {}};

struct SyntheticNodeSpec {
  std::string label;
  std::string op_name;
  std::vector<int> shape_dimensions;
  std::string shape_string;
  std::string dtype_string = "bfloat16";
  std::size_t output_bytes = 0;
  int stream_index = 0;
  std::vector<int> input_positions;
  double compute_us = 10.0;
  double scheduler_delay_us = 2.0;
  double serial_us = 12.0;
  std::uint64_t bytes_read = 0;
  std::uint64_t bytes_written = 0;
  bool is_arithmetic_counted = false;
  double arithmetic_ops = 0.0;
  std::uint64_t threadgroups = 64;
  bool launch_kernel = true;
  std::string kernel_name = "";
  bool is_row_contiguous = true;
  bool has_non_contiguous_input = false;
  std::uintptr_t array_id = 0;
  std::uintptr_t primary_input_array_id = 0;
  std::size_t primary_input_bytes = 0;
  double wait_on_gpu_us = 0.0;
  std::uint64_t max_threads_per_threadgroup = 0;
  bool has_gpu_window = false;
  double gpu_started_us = 0.0;
  double gpu_finished_us = 0.0;
  int previous_on_stream_position = -1;
  std::vector<int> slice_start_indices = {};
  std::vector<int> slice_end_indices = {};
  std::vector<int> slice_strides = {};
  std::string primitive_state_signature = {};
};

inline int append_node(VariantMeasurement& run, const SyntheticNodeSpec& spec) {
  GraphNode node{.handle = mlx::core::array(0.0f)};
  node.label = spec.label;
  node.op_name = spec.op_name;
  node.shape_dimensions = spec.shape_dimensions;
  node.shape_string = spec.shape_string;
  node.dtype_string = spec.dtype_string;
  node.output_bytes = spec.output_bytes;
  node.stream_index = spec.stream_index;
  node.has_primitive = true;
  node.kernel_name = spec.kernel_name;
  node.is_row_contiguous = spec.is_row_contiguous;
  node.has_non_contiguous_input = spec.has_non_contiguous_input;
  node.array_id = spec.array_id;
  node.primary_input_array_id = spec.primary_input_array_id;
  node.primary_input_bytes = spec.primary_input_bytes;
  node.slice_start_indices = spec.slice_start_indices;
  node.slice_end_indices = spec.slice_end_indices;
  node.slice_strides = spec.slice_strides;
  node.primitive_state_signature = spec.primitive_state_signature;
  node.work.bytes_read = spec.bytes_read > 0 ? spec.bytes_read : spec.output_bytes;
  node.work.bytes_written = spec.bytes_written > 0 ? spec.bytes_written : spec.output_bytes;
  node.work.is_arithmetic_counted = spec.is_arithmetic_counted;
  node.work.arithmetic_operations = spec.arithmetic_ops;
  run.timeline_graph.nodes.push_back(std::move(node));
  const int node_position = static_cast<int>(run.timeline_graph.nodes.size() - 1);
  run.timeline_graph.topological.push_back(static_cast<std::size_t>(node_position));

  NodeTimeline timeline_node;
  timeline_node.input_positions = spec.input_positions;
  timeline_node.previous_on_stream_position = spec.previous_on_stream_position;
  timeline_node.timestamps.has_gpu_window = spec.has_gpu_window;
  timeline_node.timestamps.gpu_started_microseconds = spec.gpu_started_us;
  timeline_node.timestamps.gpu_finished_microseconds = spec.gpu_finished_us;
  timeline_node.breakdown.compute_microseconds = spec.compute_us;
  timeline_node.breakdown.scheduler_delay_microseconds = spec.scheduler_delay_us;
  timeline_node.breakdown.wait_on_gpu_microseconds = spec.wait_on_gpu_us;
  timeline_node.breakdown.is_compute_measured = true;
  run.gpu_timeline.nodes.push_back(std::move(timeline_node));
  run.gpu_timeline.measured_gpu_compute_microseconds += spec.compute_us;
  ++run.gpu_timeline.gpu_measured_node_count;

  std::vector<KernelDispatch> launches;
  if (spec.launch_kernel) {
    KernelDispatch dispatch;
    dispatch.grid = {spec.threadgroups, 1, 1};
    dispatch.threads_per_threadgroup = {256, 1, 1};
    dispatch.max_threads_per_threadgroup = spec.max_threads_per_threadgroup;
    launches.push_back(dispatch);
  }
  run.serial_telemetry.attributed_nodes.push_back(
      {nullptr, spec.serial_us, 0, spec.output_bytes, std::move(launches)});
  return node_position;
}

inline void finalize_run(VariantMeasurement& run, int gpu_core_count = 32) {
  run.machine_ceilings = TEST_MACHINE_CEILINGS;
  run.serial_telemetry.gpu_device_facts = {"Synthetic GPU", gpu_core_count};
  std::set<int> stream_indices;
  for (std::size_t node_index = 0; node_index < run.timeline_graph.nodes.size(); ++node_index) {
    run.gpu_timeline.nodes[node_index].node = &run.timeline_graph.nodes[node_index];
    run.serial_telemetry.attributed_nodes[node_index].node = &run.timeline_graph.nodes[node_index];
    stream_indices.insert(run.timeline_graph.nodes[node_index].stream_index);
  }
  run.gpu_timeline.streams.clear();
  for (const int stream_index : stream_indices) {
    StreamTimeline stream_timeline;
    stream_timeline.stream_index = stream_index;
    stream_timeline.is_gpu = true;
    run.gpu_timeline.streams.push_back(stream_timeline);
  }
}

} // namespace advisor_fixture
