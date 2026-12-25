#pragma once

// Mixed-stream overlap: one concern only — from an already-captured
// GpuTimeline, compute how much CPU-stream work overlapped with GPU execution
// versus sat on the critical path leaving the GPU idle waiting on a
// cross-stream signal (#68). Pure interval analysis: no GPU, no hooks.

#include "gpu_timeline.h"
#include "json_value.h"
#include "storage_io_attribution.h"

#include <vector>

namespace mlx_perf {

struct CpuNodeOverlap {
  bool is_measured = false;
  double overlapped_with_gpu_microseconds = 0.0;
  double critical_path_gpu_stall_microseconds = 0.0;
  double gpu_to_cpu_signal_microseconds = 0.0;
  double cpu_bookkeeping_microseconds = 0.0;
  double storage_io_microseconds = 0.0;
};

struct MixedStreamOverlap {
  bool has_cpu_stream = false;
  bool has_gpu_stream = false;
  double gpu_busy_microseconds = 0.0;
  double cpu_stream_busy_microseconds = 0.0;
  double overlapped_cpu_gpu_microseconds = 0.0;
  double gpu_stalled_on_cpu_microseconds = 0.0;
  CpuStallDecomposition stall_decomposition;
  // Indexed by node position (matches GpuTimeline::nodes). Only timed
  // CPU-stream nodes in mixed CPU+GPU runs have is_measured == true.
  std::vector<CpuNodeOverlap> node_position_to_overlap;

  bool is_mixed() const { return has_cpu_stream && has_gpu_stream; }
};

MixedStreamOverlap analyze_mixed_stream_overlap(const GpuTimeline& gpu_timeline);

// JSON object for `job.mixed_stream_overlap`; null when not a mixed CPU+GPU run.
JsonValue build_mixed_stream_overlap_record(const MixedStreamOverlap& overlap);

} // namespace mlx_perf
