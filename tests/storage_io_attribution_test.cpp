// Unit and live MLX CPU+GPU integration tests for storage_io_attribution (#131):
// binary GiB/s & KiB/op storage bandwidth calculation, 3-slice CPU stall
// decomposition (gpu_to_cpu_signal_us, cpu_bookkeeping_us, storage_io_us), and
// live cross-thread capture during capture_gpu_timeline.

#include "advisor_fixture.h"
#include "gpu_timeline.h"
#include "graph_model.h"
#include "mixed_stream_overlap.h"
#include "mlx_perf/mlx_perf_c_api.h"
#include "storage_io_attribution.h"
#include "test_harness.h"

#include "mlx/mlx.h"

#include <cmath>
#include <vector>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_compute_binary_gib_per_second_mean_transfer_size_and_iops() {
  // 64 MiB (67,108,864 B) read + 0 written across 16 ops over two overlapping
  // spans covering [1000, 17384] = 16,384 µs (0.016384 s).
  // Binary GiB = 64 / 1024 = 0.0625 GiB -> 0.0625 / 0.016384 = 3.814697 GiB/s.
  const std::vector<HostSpan> spans = {
      HostSpan{"io_part_a", 1000.0, 10000.0, 0, 32ULL << 20, 0, 8, true},
      HostSpan{"io_part_b", 8000.0, 17384.0, 0, 32ULL << 20, 0, 8, true},
      HostSpan{"pure_cpu_plan", 500.0, 950.0, 0, 0, 0, 0, true},
  };
  const StorageIoSummary summary = summarize_storage_io_spans(spans);
  EXPECT_TRUE(summary.io_span_count == 2);
  EXPECT_TRUE(summary.total_bytes_read == (64ULL << 20));
  EXPECT_TRUE(summary.total_io_operations == 16);
  EXPECT_NEAR(summary.storage_io_microseconds, 16384.0, 1e-6);
  EXPECT_NEAR(summary.mean_transfer_bytes_per_op, static_cast<double>(4ULL << 20), 1e-3);
  EXPECT_NEAR(summary.effective_bandwidth_gib_per_second, 0.0625 / 0.016384, 1e-3);
  EXPECT_TRUE(summary.effective_iops > 900.0);
}

void should_correlate_worker_spans_to_cpu_node_and_decompose_three_causal_slices() {
  VariantMeasurement run;
  // Node 0 on GPU stream 0 finishes at 1000 µs.
  const int gpu_pre = advisor_fixture::append_node(
      run, {"G0", "Matmul", {64, 64}, "[64, 64]", "float32", 16384, 0, {}, 1000.0});
  // Node 1 on CPU stream 1 waits for G0 (ready @ 1000 µs), executes [1050, 5050] (4000 µs).
  const int cpu_node = advisor_fixture::append_node(
      run, {"C1", "Load", {64, 64}, "[64, 64]", "float32", 16384, 1, {gpu_pre}, 4000.0, 0.0,
            4000.0, 0, 0, false, 0.0, 0, false});
  // Node 2 on GPU stream 0 consumes C1.
  const int gpu_post = advisor_fixture::append_node(
      run, {"G2", "Matmul", {64, 64}, "[64, 64]", "float32", 16384, 0, {cpu_node}, 1000.0});
  advisor_fixture::finalize_run(run, 16);
  run.gpu_timeline.streams[1].is_gpu = false;

  NodeTimeline& cpu_tl = run.gpu_timeline.nodes[cpu_node];
  cpu_tl.timestamps.issue_started_microseconds = 100.0;
  cpu_tl.timestamps.cross_stream_inputs_ready_microseconds = 1000.0;
  cpu_tl.timestamps.completed_microseconds = 5050.0;
  cpu_tl.breakdown = {};
  cpu_tl.breakdown.wait_on_dependency_microseconds = 900.0;
  cpu_tl.breakdown.scheduler_delay_microseconds = 50.0;
  cpu_tl.breakdown.compute_microseconds = 4000.0;

  NodeTimeline& post_tl = run.gpu_timeline.nodes[gpu_post];
  post_tl.cross_stream_producer_positions = {cpu_node};
  post_tl.timestamps.issue_started_microseconds = 150.0;
  post_tl.timestamps.has_gpu_window = true;
  post_tl.timestamps.gpu_started_microseconds = 5100.0;
  post_tl.timestamps.gpu_finished_microseconds = 6100.0;
  post_tl.breakdown.wait_on_dependency_microseconds = 4900.0;

  // Worker callback enters at 1120 µs (signal latency = 1120 - 1000 = 120 µs,
  // 70 µs after active window start 1050), runs 3000 µs of storage I/O [1400, 4400],
  // leaving 4000 - 70 - 3000 = 930 µs of CPU bookkeeping!
  run.gpu_timeline.execution_host_spans = {
      HostSpan{"slot_lookup", 1120.0, 1400.0, 0, 0, 0, 0, true},
      HostSpan{"ssd_pread", 1400.0, 4400.0, 0, 12ULL << 20, 0, 3, true},
  };

  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(run.gpu_timeline);
  EXPECT_TRUE(overlap.is_mixed());
  EXPECT_TRUE(overlap.stall_decomposition.correlated_spans.size() == 2);
  EXPECT_TRUE(overlap.stall_decomposition.correlated_spans[0].matched_node_position == cpu_node);
  EXPECT_TRUE(overlap.stall_decomposition.correlated_spans[1].matched_node_position == cpu_node);

  const CpuNodeOverlap& node_ov = overlap.node_position_to_overlap[cpu_node];
  EXPECT_TRUE(node_ov.is_measured);
  EXPECT_NEAR(node_ov.gpu_to_cpu_signal_microseconds, 120.0, 1e-6);
  EXPECT_NEAR(node_ov.storage_io_microseconds, 3000.0, 1e-6);
  EXPECT_NEAR(node_ov.cpu_bookkeeping_microseconds, 930.0, 1e-6);
}

void should_capture_mixed_cpu_and_gpu_stream_timeline_cleanly_with_zero_spans() {
  namespace mx = mlx::core;
  const mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);
  const mx::Stream gpu_stream = mx::default_stream(mx::Device::gpu);
  mx::array cpu_part = mx::add(mx::ones({64, 64}, mx::float32, cpu_stream),
                               mx::ones({64, 64}, mx::float32, cpu_stream), cpu_stream);
  mx::array gpu_part = mx::matmul(cpu_part, mx::ones({64, 64}, mx::float32, gpu_stream), gpu_stream);

  const CapturedGraph graph = capture_graph({gpu_part});
  const auto streams = collect_streams(graph);
  const GpuTimeline timeline = capture_gpu_timeline(graph, streams);
  const MixedStreamOverlap overlap = analyze_mixed_stream_overlap(timeline);
  EXPECT_TRUE(overlap.is_mixed());
  EXPECT_TRUE(overlap.stall_decomposition.storage_io.io_span_count == 0);
}

// --- edge / boundary & negative ---

void should_handle_empty_and_zero_duration_io_spans_without_division_by_zero() {
  const StorageIoSummary empty_summary = summarize_storage_io_spans({});
  EXPECT_TRUE(empty_summary.io_span_count == 0);
  EXPECT_TRUE(empty_summary.effective_bandwidth_gib_per_second == 0.0);
  EXPECT_TRUE(empty_summary.mean_transfer_bytes_per_op == 0.0);

  // Instantaneous span (start == end) reports bytes & mean bytes/op with 0.0 GiB/s (never NaN/Inf).
  const StorageIoSummary instant_summary = summarize_storage_io_spans(
      {HostSpan{"instant_io", 50.0, 50.0, 0, 8192, 0, 2, false}});
  EXPECT_TRUE(instant_summary.io_span_count == 1);
  EXPECT_NEAR(instant_summary.mean_transfer_bytes_per_op, 4096.0, 1e-6);
  EXPECT_TRUE(std::isfinite(instant_summary.effective_bandwidth_gib_per_second));
  EXPECT_TRUE(instant_summary.effective_bandwidth_gib_per_second == 0.0);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_compute_binary_gib_per_second_mean_transfer_size_and_iops),
      TEST_CASE(should_correlate_worker_spans_to_cpu_node_and_decompose_three_causal_slices),
      TEST_CASE(should_capture_mixed_cpu_and_gpu_stream_timeline_cleanly_with_zero_spans),
      TEST_CASE(should_handle_empty_and_zero_duration_io_spans_without_division_by_zero),
  });
}
