#pragma once

// Storage I/O bandwidth & cross-thread CPU-stream span correlation (#131):
// summarizes annotated storage read/write spans (binary GiB/s, mean transfer
// bytes/op, IOPS) and correlates worker-thread spans onto CPU-stream DAG nodes
// to decompose cross-stream CPU stalls into GPU->CPU signal, CPU bookkeeping,
// and blocking storage I/O. Pure: no GPU, no hooks.

#include "gpu_timeline.h"
#include "host_span_recorder.h"
#include "json_value.h"

#include <cstdint>
#include <vector>

namespace mlx_perf {

struct StorageIoSummary {
  int io_span_count = 0;
  std::uint64_t total_bytes_read = 0;
  std::uint64_t total_bytes_written = 0;
  std::uint64_t total_io_operations = 0;
  double storage_io_microseconds = 0.0;
  // Binary GiB/s (bytes / 1,073,741,824 / seconds).
  double effective_bandwidth_gib_per_second = 0.0;
  double mean_transfer_bytes_per_op = 0.0;
  double effective_iops = 0.0;

  std::uint64_t total_bytes() const { return total_bytes_read + total_bytes_written; }
};

struct CorrelatedHostSpan {
  // Position in GpuTimeline::nodes of the enclosing CPU-stream node, or -1.
  int matched_node_position = -1;
  HostSpan span;
};

struct CpuNodeSpanSlices {
  double gpu_to_cpu_signal_microseconds = 0.0;
  double cpu_bookkeeping_microseconds = 0.0;
  double storage_io_microseconds = 0.0;
};

struct CpuStallDecomposition {
  double gpu_to_cpu_signal_microseconds = 0.0;
  double cpu_bookkeeping_microseconds = 0.0;
  double storage_io_microseconds = 0.0;
  StorageIoSummary storage_io;
  std::vector<CpuNodeSpanSlices> node_position_to_slices;
  std::vector<CorrelatedHostSpan> correlated_spans;
};

StorageIoSummary summarize_storage_io_spans(const std::vector<HostSpan>& spans);

CpuStallDecomposition correlate_cpu_stream_spans(const GpuTimeline& gpu_timeline);

JsonValue build_storage_io_summary_record(const StorageIoSummary& summary,
                                          const std::vector<HostSpan>& spans);

} // namespace mlx_perf
