#include "storage_io_attribution.h"

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <utility>

namespace mlx_perf {
namespace {

constexpr double BYTES_PER_BINARY_GIB = 1073741824.0;

struct SpanInterval {
  double start_us = 0.0;
  double end_us = 0.0;
};

double union_interval_duration(std::vector<SpanInterval> intervals) {
  intervals.erase(
      std::remove_if(intervals.begin(), intervals.end(),
                     [](const SpanInterval& iv) { return iv.end_us <= iv.start_us; }),
      intervals.end());
  if (intervals.empty()) {
    return 0.0;
  }
  std::sort(intervals.begin(), intervals.end(),
            [](const SpanInterval& a, const SpanInterval& b) { return a.start_us < b.start_us; });
  double total_us = 0.0;
  SpanInterval cur = intervals.front();
  for (std::size_t idx = 1; idx < intervals.size(); ++idx) {
    if (intervals[idx].start_us <= cur.end_us) {
      cur.end_us = std::max(cur.end_us, intervals[idx].end_us);
    } else {
      total_us += cur.end_us - cur.start_us;
      cur = intervals[idx];
    }
  }
  total_us += cur.end_us - cur.start_us;
  return total_us;
}

SpanInterval cpu_node_window(const NodeTimeline& node_timeline) {
  const double start_us = node_timeline.timestamps.issue_started_microseconds +
                          node_timeline.breakdown.wait_on_cpu_microseconds +
                          node_timeline.breakdown.wait_on_gpu_microseconds +
                          node_timeline.breakdown.wait_on_dependency_microseconds +
                          node_timeline.breakdown.scheduler_delay_microseconds;
  return {start_us, start_us + node_timeline.breakdown.compute_microseconds};
}

} // namespace

StorageIoSummary summarize_storage_io_spans(const std::vector<HostSpan>& spans) {
  StorageIoSummary summary;
  std::vector<SpanInterval> io_intervals;
  for (const HostSpan& span : spans) {
    if (!span.has_storage_io()) {
      continue;
    }
    ++summary.io_span_count;
    summary.total_bytes_read += span.bytes_read;
    summary.total_bytes_written += span.bytes_written;
    summary.total_io_operations +=
        span.io_operation_count > 0 ? span.io_operation_count : 1ULL;
    if (span.end_microseconds > span.start_microseconds) {
      io_intervals.push_back({span.start_microseconds, span.end_microseconds});
    }
  }
  summary.storage_io_microseconds = union_interval_duration(std::move(io_intervals));
  const std::uint64_t moved_bytes = summary.total_bytes();
  if (summary.total_io_operations > 0) {
    summary.mean_transfer_bytes_per_op =
        static_cast<double>(moved_bytes) / static_cast<double>(summary.total_io_operations);
  }
  if (summary.storage_io_microseconds > 0.0) {
    const double seconds = summary.storage_io_microseconds * 1e-6;
    summary.effective_bandwidth_gib_per_second =
        (static_cast<double>(moved_bytes) / BYTES_PER_BINARY_GIB) / seconds;
    summary.effective_iops = static_cast<double>(summary.total_io_operations) / seconds;
  }
  return summary;
}

CpuStallDecomposition correlate_cpu_stream_spans(const GpuTimeline& gpu_timeline) {
  CpuStallDecomposition decomposition;
  decomposition.node_position_to_slices.resize(gpu_timeline.nodes.size());
  decomposition.storage_io = summarize_storage_io_spans(gpu_timeline.execution_host_spans);

  std::unordered_map<int, bool> stream_to_is_gpu;
  for (const StreamTimeline& stream : gpu_timeline.streams) {
    stream_to_is_gpu[stream.stream_index] = stream.is_gpu;
  }

  std::vector<int> cpu_positions;
  std::vector<SpanInterval> cpu_windows(gpu_timeline.nodes.size());
  for (std::size_t pos = 0; pos < gpu_timeline.nodes.size(); ++pos) {
    const NodeTimeline& tl = gpu_timeline.nodes[pos];
    if (tl.node == nullptr) {
      continue;
    }
    const auto stream_it = stream_to_is_gpu.find(tl.node->stream_index);
    if (stream_it != stream_to_is_gpu.end() && !stream_it->second) {
      cpu_positions.push_back(static_cast<int>(pos));
      cpu_windows[pos] = cpu_node_window(tl);
    }
  }

  std::vector<std::vector<const HostSpan*>> node_to_spans(gpu_timeline.nodes.size());
  for (const HostSpan& span : gpu_timeline.execution_host_spans) {
    int best_pos = -1;
    double best_overlap = 0.0;
    for (const int cpu_pos : cpu_positions) {
      const SpanInterval& win = cpu_windows[cpu_pos];
      // Allow a small tolerance (50 µs) around host-polled completion stamps.
      const double ov_start = std::max(span.start_microseconds, win.start_us - 50.0);
      const double ov_end = std::min(span.end_microseconds, win.end_us + 50.0);
      const double overlap = ov_end > ov_start ? (ov_end - ov_start) : 0.0;
      if (overlap > best_overlap ||
          (best_pos < 0 && span.start_microseconds >= win.start_us - 50.0 &&
           span.start_microseconds <= win.end_us + 50.0)) {
        best_overlap = overlap;
        best_pos = cpu_pos;
      }
    }
    if (best_pos >= 0) {
      node_to_spans[best_pos].push_back(&span);
    }
    decomposition.correlated_spans.push_back(CorrelatedHostSpan{best_pos, span});
  }

  for (const int cpu_pos : cpu_positions) {
    const NodeTimeline& tl = gpu_timeline.nodes[cpu_pos];
    const SpanInterval& win = cpu_windows[cpu_pos];
    const double active_us = std::max(0.0, win.end_us - win.start_us);
    CpuNodeSpanSlices& slices = decomposition.node_position_to_slices[cpu_pos];

    double earliest_span_start = std::numeric_limits<double>::infinity();
    std::vector<SpanInterval> node_io_intervals;
    for (const HostSpan* span : node_to_spans[cpu_pos]) {
      earliest_span_start = std::min(earliest_span_start, span->start_microseconds);
      if (span->has_storage_io() && span->end_microseconds > span->start_microseconds) {
        node_io_intervals.push_back(
            {std::max(win.start_us, span->start_microseconds),
             std::min(win.end_us + 50.0, span->end_microseconds)});
      }
    }
    const double ready_baseline = std::max(
        tl.timestamps.issue_started_microseconds,
        tl.timestamps.cross_stream_inputs_ready_microseconds);
    if (tl.timestamps.cross_stream_inputs_ready_microseconds > 0.0) {
      const double callback_entry = std::isfinite(earliest_span_start)
          ? std::max(ready_baseline, earliest_span_start)
          : win.start_us;
      slices.gpu_to_cpu_signal_microseconds = std::max(0.0, callback_entry - ready_baseline);
    }
    const double signal_inside_active = std::isfinite(earliest_span_start) &&
            earliest_span_start > win.start_us
        ? std::min(active_us, earliest_span_start - win.start_us)
        : 0.0;
    slices.storage_io_microseconds =
        std::min(active_us - signal_inside_active,
                 union_interval_duration(std::move(node_io_intervals)));
    slices.cpu_bookkeeping_microseconds =
        std::max(0.0, active_us - signal_inside_active - slices.storage_io_microseconds);

    decomposition.gpu_to_cpu_signal_microseconds += slices.gpu_to_cpu_signal_microseconds;
    decomposition.storage_io_microseconds += slices.storage_io_microseconds;
    decomposition.cpu_bookkeeping_microseconds += slices.cpu_bookkeeping_microseconds;
  }
  if (cpu_positions.empty() && decomposition.storage_io.storage_io_microseconds > 0.0) {
    decomposition.storage_io_microseconds = decomposition.storage_io.storage_io_microseconds;
  }
  return decomposition;
}

JsonValue build_storage_io_summary_record(const StorageIoSummary& summary,
                                          const std::vector<HostSpan>& spans) {
  using Object = JsonValue::Object;
  using Array = JsonValue::Array;
  Array span_records;
  for (const HostSpan& span : spans) {
    span_records.push_back(JsonValue(Object{
        {"name", json_text(span.name)},
        {"start_us", json_number(span.start_microseconds)},
        {"end_us", json_number(span.end_microseconds)},
        {"duration_us", json_number(span.duration_microseconds())},
        {"depth", json_number(span.depth)},
        {"bytes_read", json_number(static_cast<double>(span.bytes_read))},
        {"bytes_written", json_number(static_cast<double>(span.bytes_written))},
        {"io_operation_count", json_number(span.io_operation_count)},
        {"is_worker_thread", JsonValue(span.is_worker_thread)}}));
  }
  return JsonValue(Object{
      {"io_span_count", json_number(summary.io_span_count)},
      {"storage_io_us", json_number(summary.storage_io_microseconds)},
      {"bytes_read", json_number(static_cast<double>(summary.total_bytes_read))},
      {"bytes_written", json_number(static_cast<double>(summary.total_bytes_written))},
      {"io_operation_count", json_number(static_cast<double>(summary.total_io_operations))},
      {"effective_bandwidth_gib_per_s",
       json_number(summary.effective_bandwidth_gib_per_second)},
      {"mean_transfer_bytes_per_op", json_number(summary.mean_transfer_bytes_per_op)},
      {"effective_iops", json_number(summary.effective_iops)},
      {"spans", JsonValue(std::move(span_records))}});
}

} // namespace mlx_perf
