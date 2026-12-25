#include "mixed_stream_overlap.h"

#include "timed_units.h"

#include <algorithm>
#include <unordered_map>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;

struct TimeInterval {
  double started_us = 0.0;
  double finished_us = 0.0;
};

struct BusyIntervals {
  std::vector<TimeInterval> gpu_busy;
  std::vector<TimeInterval> cpu_busy;
};

std::vector<TimeInterval> merge_intervals(std::vector<TimeInterval> intervals) {
  intervals.erase(
      std::remove_if(intervals.begin(), intervals.end(),
                     [](const TimeInterval& interval) {
                       return interval.finished_us <= interval.started_us;
                     }),
      intervals.end());
  if (intervals.empty()) {
    return intervals;
  }
  std::sort(intervals.begin(), intervals.end(),
            [](const TimeInterval& left, const TimeInterval& right) {
              return left.started_us < right.started_us;
            });
  std::vector<TimeInterval> merged_intervals;
  merged_intervals.push_back(intervals.front());
  for (std::size_t interval_index = 1; interval_index < intervals.size(); ++interval_index) {
    if (intervals[interval_index].started_us <= merged_intervals.back().finished_us) {
      merged_intervals.back().finished_us =
          std::max(merged_intervals.back().finished_us, intervals[interval_index].finished_us);
    } else {
      merged_intervals.push_back(intervals[interval_index]);
    }
  }
  return merged_intervals;
}

double total_duration(const std::vector<TimeInterval>& disjoint_intervals) {
  double total_us = 0.0;
  for (const TimeInterval& interval : disjoint_intervals) {
    total_us += interval.finished_us - interval.started_us;
  }
  return total_us;
}

double intersection_duration(const std::vector<TimeInterval>& left_disjoint,
                             const std::vector<TimeInterval>& right_disjoint) {
  double overlap_us = 0.0;
  std::size_t left_index = 0;
  std::size_t right_index = 0;
  while (left_index < left_disjoint.size() && right_index < right_disjoint.size()) {
    const double start_us =
        std::max(left_disjoint[left_index].started_us, right_disjoint[right_index].started_us);
    const double end_us =
        std::min(left_disjoint[left_index].finished_us, right_disjoint[right_index].finished_us);
    if (end_us > start_us) {
      overlap_us += end_us - start_us;
    }
    if (left_disjoint[left_index].finished_us < right_disjoint[right_index].finished_us) {
      ++left_index;
    } else {
      ++right_index;
    }
  }
  return overlap_us;
}

// Returns the sub-intervals of `window` during which none of `busy_disjoint` is active.
std::vector<TimeInterval> subtract_busy(const TimeInterval& window,
                                        const std::vector<TimeInterval>& busy_disjoint) {
  std::vector<TimeInterval> idle_pieces;
  if (window.finished_us <= window.started_us) {
    return idle_pieces;
  }
  double idle_start_us = window.started_us;
  for (const TimeInterval& busy_interval : busy_disjoint) {
    if (busy_interval.finished_us <= idle_start_us) {
      continue;
    }
    if (busy_interval.started_us >= window.finished_us) {
      break;
    }
    if (busy_interval.started_us > idle_start_us) {
      idle_pieces.push_back({idle_start_us, busy_interval.started_us});
    }
    idle_start_us = std::max(idle_start_us, busy_interval.finished_us);
    if (idle_start_us >= window.finished_us) {
      break;
    }
  }
  if (idle_start_us < window.finished_us) {
    idle_pieces.push_back({idle_start_us, window.finished_us});
  }
  return idle_pieces;
}

TimeInterval compute_active_window(const NodeTimestamps& timestamps,
                                   const LatencyBreakdown& breakdown,
                                   bool is_gpu) {
  if (is_gpu && timestamps.has_gpu_window &&
      timestamps.gpu_finished_microseconds > timestamps.gpu_started_microseconds) {
    return {timestamps.gpu_started_microseconds, timestamps.gpu_finished_microseconds};
  }
  const double started_us = timestamps.issue_started_microseconds +
                            breakdown.wait_on_cpu_microseconds +
                            breakdown.wait_on_gpu_microseconds +
                            breakdown.wait_on_dependency_microseconds +
                            breakdown.scheduler_delay_microseconds;
  return {started_us, started_us + breakdown.compute_microseconds};
}

TimeInterval dependency_wait_window(const NodeTimestamps& timestamps,
                                    const LatencyBreakdown& breakdown) {
  const double started_us = timestamps.issue_started_microseconds +
                            breakdown.wait_on_cpu_microseconds +
                            breakdown.wait_on_gpu_microseconds;
  return {started_us, started_us + breakdown.wait_on_dependency_microseconds};
}

bool is_gpu_stream(const std::unordered_map<int, bool>& stream_index_to_is_gpu,
                   int stream_index) {
  const auto stream_entry = stream_index_to_is_gpu.find(stream_index);
  return stream_entry != stream_index_to_is_gpu.end() && stream_entry->second;
}

bool is_cpu_stream(const std::unordered_map<int, bool>& stream_index_to_is_gpu,
                   int stream_index) {
  const auto stream_entry = stream_index_to_is_gpu.find(stream_index);
  return stream_entry != stream_index_to_is_gpu.end() && !stream_entry->second;
}

std::unordered_map<int, bool> build_stream_device_map(const GpuTimeline& gpu_timeline,
                                                      MixedStreamOverlap& overlap) {
  std::unordered_map<int, bool> stream_index_to_is_gpu;
  for (const StreamTimeline& stream_timeline : gpu_timeline.streams) {
    stream_index_to_is_gpu[stream_timeline.stream_index] = stream_timeline.is_gpu;
    overlap.has_gpu_stream = overlap.has_gpu_stream || stream_timeline.is_gpu;
    overlap.has_cpu_stream = overlap.has_cpu_stream || !stream_timeline.is_gpu;
  }
  return stream_index_to_is_gpu;
}

BusyIntervals collect_busy_intervals(
    const GpuTimeline& gpu_timeline,
    const std::unordered_map<int, bool>& stream_index_to_is_gpu) {
  std::vector<TimeInterval> gpu_intervals;
  std::vector<TimeInterval> cpu_intervals;
  for (const TimedUnit& timed_unit : collect_timed_units(gpu_timeline)) {
    const bool on_gpu = is_gpu_stream(stream_index_to_is_gpu, timed_unit.stream_index);
    const TimeInterval active_window =
        compute_active_window(*timed_unit.timestamps, *timed_unit.breakdown, on_gpu);
    if (active_window.finished_us > active_window.started_us) {
      (on_gpu ? gpu_intervals : cpu_intervals).push_back(active_window);
    }
  }
  return {merge_intervals(std::move(gpu_intervals)),
          merge_intervals(std::move(cpu_intervals))};
}

double compute_stage_gpu_stall_on_cpu(
    const GpuTimeline& gpu_timeline,
    const std::unordered_map<int, bool>& stream_index_to_is_gpu,
    const std::vector<TimeInterval>& gpu_busy) {
  std::vector<TimeInterval> job_stall_intervals;
  for (const StageTimeline& consumer : gpu_timeline.stages) {
    if (!is_gpu_stream(stream_index_to_is_gpu, consumer.stream_index) ||
        consumer.breakdown.wait_on_dependency_microseconds <= 0.0) {
      continue;
    }
    const TimeInterval wait_window =
        dependency_wait_window(consumer.timestamps, consumer.breakdown);
    for (const int producer_position : consumer.cross_stream_producer_stage_positions) {
      if (producer_position < 0 ||
          static_cast<std::size_t>(producer_position) >= gpu_timeline.stages.size()) {
        continue;
      }
      const StageTimeline& producer =
          gpu_timeline.stages[static_cast<std::size_t>(producer_position)];
      if (!is_cpu_stream(stream_index_to_is_gpu, producer.stream_index)) {
        continue;
      }
      const TimeInterval producer_window =
          compute_active_window(producer.timestamps, producer.breakdown, false);
      const TimeInterval stall_slice{
          wait_window.started_us, std::min(wait_window.finished_us, producer_window.finished_us)};
      for (const TimeInterval& idle_piece : subtract_busy(stall_slice, gpu_busy)) {
        job_stall_intervals.push_back(idle_piece);
      }
    }
  }
  return total_duration(merge_intervals(std::move(job_stall_intervals)));
}

std::vector<TimeInterval> measure_node_windows_and_overlap(
    const GpuTimeline& gpu_timeline,
    const std::unordered_map<int, bool>& stream_index_to_is_gpu,
    const std::vector<TimeInterval>& gpu_busy,
    MixedStreamOverlap& overlap) {
  std::vector<TimeInterval> node_active_windows(gpu_timeline.nodes.size());
  for (std::size_t node_position = 0; node_position < gpu_timeline.nodes.size(); ++node_position) {
    const NodeTimeline& node_timeline = gpu_timeline.nodes[node_position];
    if (node_timeline.node == nullptr) {
      continue;
    }
    const bool on_gpu = is_gpu_stream(stream_index_to_is_gpu, node_timeline.node->stream_index);
    node_active_windows[node_position] =
        compute_active_window(node_timeline.timestamps, node_timeline.breakdown, on_gpu);
    if (!on_gpu) {
      overlap.node_position_to_overlap[node_position].is_measured = true;
      overlap.node_position_to_overlap[node_position].overlapped_with_gpu_microseconds =
          intersection_duration(gpu_busy, {node_active_windows[node_position]});
    }
  }
  return node_active_windows;
}

void attribute_node_cpu_stalls(
    const GpuTimeline& gpu_timeline,
    const std::unordered_map<int, bool>& stream_index_to_is_gpu,
    const std::vector<TimeInterval>& gpu_busy,
    const std::vector<TimeInterval>& node_active_windows,
    MixedStreamOverlap& overlap) {
  std::vector<std::vector<TimeInterval>> cpu_node_stall_intervals(gpu_timeline.nodes.size());
  std::vector<TimeInterval> job_stall_intervals;
  for (const NodeTimeline& consumer : gpu_timeline.nodes) {
    if (consumer.node == nullptr ||
        !is_gpu_stream(stream_index_to_is_gpu, consumer.node->stream_index) ||
        consumer.breakdown.wait_on_dependency_microseconds <= 0.0) {
      continue;
    }
    const TimeInterval wait_window =
        dependency_wait_window(consumer.timestamps, consumer.breakdown);
    for (const int producer_position : consumer.cross_stream_producer_positions) {
      if (producer_position < 0 ||
          static_cast<std::size_t>(producer_position) >= gpu_timeline.nodes.size()) {
        continue;
      }
      const auto producer_index = static_cast<std::size_t>(producer_position);
      if (!overlap.node_position_to_overlap[producer_index].is_measured) {
        continue;
      }
      const TimeInterval& cpu_window = node_active_windows[producer_index];
      const TimeInterval job_slice{wait_window.started_us,
                                   std::min(wait_window.finished_us, cpu_window.finished_us)};
      for (const TimeInterval& idle_piece : subtract_busy(job_slice, gpu_busy)) {
        job_stall_intervals.push_back(idle_piece);
      }
      const TimeInterval node_slice{std::max(wait_window.started_us, cpu_window.started_us),
                                    std::min(wait_window.finished_us, cpu_window.finished_us)};
      for (const TimeInterval& idle_piece : subtract_busy(node_slice, gpu_busy)) {
        cpu_node_stall_intervals[producer_index].push_back(idle_piece);
      }
    }
  }
  overlap.gpu_stalled_on_cpu_microseconds =
      total_duration(merge_intervals(std::move(job_stall_intervals)));
  for (std::size_t node_position = 0; node_position < gpu_timeline.nodes.size(); ++node_position) {
    if (overlap.node_position_to_overlap[node_position].is_measured) {
      overlap.node_position_to_overlap[node_position].critical_path_gpu_stall_microseconds =
          total_duration(merge_intervals(std::move(cpu_node_stall_intervals[node_position])));
    }
  }
}

} // namespace

MixedStreamOverlap analyze_mixed_stream_overlap(const GpuTimeline& gpu_timeline) {
  MixedStreamOverlap overlap;
  overlap.node_position_to_overlap.resize(gpu_timeline.nodes.size());
  overlap.stall_decomposition = correlate_cpu_stream_spans(gpu_timeline);
  const auto stream_index_to_is_gpu = build_stream_device_map(gpu_timeline, overlap);
  if (!overlap.is_mixed()) {
    return overlap;
  }
  const BusyIntervals busy_intervals =
      collect_busy_intervals(gpu_timeline, stream_index_to_is_gpu);
  overlap.gpu_busy_microseconds = total_duration(busy_intervals.gpu_busy);
  overlap.cpu_stream_busy_microseconds = total_duration(busy_intervals.cpu_busy);
  overlap.overlapped_cpu_gpu_microseconds =
      intersection_duration(busy_intervals.gpu_busy, busy_intervals.cpu_busy);
  if (gpu_timeline.granularity != TimelineGranularity::per_node) {
    overlap.gpu_stalled_on_cpu_microseconds = compute_stage_gpu_stall_on_cpu(
        gpu_timeline, stream_index_to_is_gpu, busy_intervals.gpu_busy);
    return overlap;
  }
  const std::vector<TimeInterval> node_active_windows = measure_node_windows_and_overlap(
      gpu_timeline, stream_index_to_is_gpu, busy_intervals.gpu_busy, overlap);
  attribute_node_cpu_stalls(gpu_timeline, stream_index_to_is_gpu, busy_intervals.gpu_busy,
                            node_active_windows, overlap);
  for (std::size_t pos = 0; pos < overlap.node_position_to_overlap.size(); ++pos) {
    if (overlap.node_position_to_overlap[pos].is_measured &&
        pos < overlap.stall_decomposition.node_position_to_slices.size()) {
      const CpuNodeSpanSlices& slices = overlap.stall_decomposition.node_position_to_slices[pos];
      overlap.node_position_to_overlap[pos].gpu_to_cpu_signal_microseconds =
          slices.gpu_to_cpu_signal_microseconds;
      overlap.node_position_to_overlap[pos].cpu_bookkeeping_microseconds =
          slices.cpu_bookkeeping_microseconds;
      overlap.node_position_to_overlap[pos].storage_io_microseconds =
          slices.storage_io_microseconds;
    }
  }
  return overlap;
}

JsonValue build_mixed_stream_overlap_record(const MixedStreamOverlap& overlap) {
  if (!overlap.is_mixed()) {
    return JsonValue();
  }
  JsonValue::Array correlated_records;
  for (const CorrelatedHostSpan& item : overlap.stall_decomposition.correlated_spans) {
    correlated_records.push_back(JsonValue(Object{
        {"node_position",
         item.matched_node_position >= 0 ? json_number(item.matched_node_position) : JsonValue()},
        {"name", json_text(item.span.name)},
        {"start_us", json_number(item.span.start_microseconds)},
        {"end_us", json_number(item.span.end_microseconds)},
        {"duration_us", json_number(item.span.duration_microseconds())},
        {"depth", json_number(item.span.depth)},
        {"bytes_read", json_number(static_cast<double>(item.span.bytes_read))},
        {"bytes_written", json_number(static_cast<double>(item.span.bytes_written))},
        {"io_operation_count", json_number(item.span.io_operation_count)},
        {"is_worker_thread", JsonValue(item.span.is_worker_thread)}}));
  }
  const StorageIoSummary& io = overlap.stall_decomposition.storage_io;
  return JsonValue(Object{
      {"gpu_busy_us", json_number(overlap.gpu_busy_microseconds)},
      {"cpu_stream_busy_us", json_number(overlap.cpu_stream_busy_microseconds)},
      {"overlapped_cpu_gpu_us", json_number(overlap.overlapped_cpu_gpu_microseconds)},
      {"gpu_stalled_on_cpu_us", json_number(overlap.gpu_stalled_on_cpu_microseconds)},
      {"gpu_to_cpu_signal_us",
       json_number(overlap.stall_decomposition.gpu_to_cpu_signal_microseconds)},
      {"cpu_bookkeeping_us",
       json_number(overlap.stall_decomposition.cpu_bookkeeping_microseconds)},
      {"storage_io_us", json_number(overlap.stall_decomposition.storage_io_microseconds)},
      {"storage_bytes_read", json_number(static_cast<double>(io.total_bytes_read))},
      {"storage_bytes_written", json_number(static_cast<double>(io.total_bytes_written))},
      {"storage_io_operations", json_number(static_cast<double>(io.total_io_operations))},
      {"effective_storage_gib_per_s", json_number(io.effective_bandwidth_gib_per_second)},
      {"mean_io_bytes_per_op", json_number(io.mean_transfer_bytes_per_op)},
      {"correlated_host_spans", JsonValue(std::move(correlated_records))}});
}

} // namespace mlx_perf
