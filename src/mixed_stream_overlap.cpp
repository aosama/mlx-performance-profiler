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
  std::vector<TimeInterval> merged;
  merged.push_back(intervals.front());
  for (std::size_t index = 1; index < intervals.size(); ++index) {
    if (intervals[index].started_us <= merged.back().finished_us) {
      merged.back().finished_us = std::max(merged.back().finished_us, intervals[index].finished_us);
    } else {
      merged.push_back(intervals[index]);
    }
  }
  return merged;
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
  double cursor = window.started_us;
  for (const TimeInterval& busy : busy_disjoint) {
    if (busy.finished_us <= cursor) {
      continue;
    }
    if (busy.started_us >= window.finished_us) {
      break;
    }
    if (busy.started_us > cursor) {
      idle_pieces.push_back({cursor, busy.started_us});
    }
    cursor = std::max(cursor, busy.finished_us);
    if (cursor >= window.finished_us) {
      break;
    }
  }
  if (cursor < window.finished_us) {
    idle_pieces.push_back({cursor, window.finished_us});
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

} // namespace

MixedStreamOverlap analyze_mixed_stream_overlap(const GpuTimeline& gpu_timeline) {
  MixedStreamOverlap overlap;
  overlap.node_position_to_overlap.resize(gpu_timeline.nodes.size());

  std::unordered_map<int, bool> stream_index_to_is_gpu;
  for (const StreamTimeline& stream : gpu_timeline.streams) {
    stream_index_to_is_gpu[stream.stream_index] = stream.is_gpu;
    overlap.has_gpu_stream = overlap.has_gpu_stream || stream.is_gpu;
    overlap.has_cpu_stream = overlap.has_cpu_stream || !stream.is_gpu;
  }
  if (!overlap.is_mixed()) {
    return overlap;
  }

  std::vector<TimeInterval> gpu_intervals;
  std::vector<TimeInterval> cpu_intervals;
  const std::vector<TimedUnit> timed_units = collect_timed_units(gpu_timeline);
  for (const TimedUnit& timed_unit : timed_units) {
    const auto stream_entry = stream_index_to_is_gpu.find(timed_unit.stream_index);
    const bool is_gpu = stream_entry != stream_index_to_is_gpu.end() && stream_entry->second;
    const TimeInterval active =
        compute_active_window(*timed_unit.timestamps, *timed_unit.breakdown, is_gpu);
    if (active.finished_us > active.started_us) {
      (is_gpu ? gpu_intervals : cpu_intervals).push_back(active);
    }
  }
  const std::vector<TimeInterval> gpu_busy = merge_intervals(std::move(gpu_intervals));
  const std::vector<TimeInterval> cpu_busy = merge_intervals(std::move(cpu_intervals));
  overlap.gpu_busy_microseconds = total_duration(gpu_busy);
  overlap.cpu_stream_busy_microseconds = total_duration(cpu_busy);
  overlap.overlapped_cpu_gpu_microseconds = intersection_duration(gpu_busy, cpu_busy);

  if (gpu_timeline.granularity != TimelineGranularity::per_node) {
    // Per-stage mode: compute job-level GPU stall on CPU-stream stages.
    std::vector<TimeInterval> job_stall_intervals;
    for (const StageTimeline& consumer : gpu_timeline.stages) {
      const auto stream_entry = stream_index_to_is_gpu.find(consumer.stream_index);
      if (stream_entry == stream_index_to_is_gpu.end() || !stream_entry->second ||
          consumer.breakdown.wait_on_dependency_microseconds <= 0.0) {
        continue;
      }
      const TimeInterval wait_window =
          dependency_wait_window(consumer.timestamps, consumer.breakdown);
      for (const int producer_pos : consumer.cross_stream_producer_stage_positions) {
        const StageTimeline& producer = gpu_timeline.stages[static_cast<std::size_t>(producer_pos)];
        const auto prod_stream = stream_index_to_is_gpu.find(producer.stream_index);
        if (prod_stream != stream_index_to_is_gpu.end() && !prod_stream->second) {
          const TimeInterval prod_window =
              compute_active_window(producer.timestamps, producer.breakdown, false);
          const TimeInterval stall_slice{wait_window.started_us,
                                         std::min(wait_window.finished_us, prod_window.finished_us)};
          for (const TimeInterval& idle_piece : subtract_busy(stall_slice, gpu_busy)) {
            job_stall_intervals.push_back(idle_piece);
          }
        }
      }
    }
    overlap.gpu_stalled_on_cpu_microseconds =
        total_duration(merge_intervals(std::move(job_stall_intervals)));
    return overlap;
  }

  std::vector<TimeInterval> node_active_windows(gpu_timeline.nodes.size());
  for (std::size_t position = 0; position < gpu_timeline.nodes.size(); ++position) {
    const NodeTimeline& node_timeline = gpu_timeline.nodes[position];
    const auto stream_entry = stream_index_to_is_gpu.find(node_timeline.node->stream_index);
    const bool is_gpu = stream_entry != stream_index_to_is_gpu.end() && stream_entry->second;
    node_active_windows[position] =
        compute_active_window(node_timeline.timestamps, node_timeline.breakdown, is_gpu);
    if (!is_gpu) {
      overlap.node_position_to_overlap[position].is_measured = true;
      overlap.node_position_to_overlap[position].overlapped_with_gpu_microseconds =
          intersection_duration(gpu_busy, {node_active_windows[position]});
    }
  }

  std::vector<std::vector<TimeInterval>> cpu_node_stall_intervals(gpu_timeline.nodes.size());
  std::vector<TimeInterval> job_stall_intervals;
  for (const NodeTimeline& consumer : gpu_timeline.nodes) {
    const auto consumer_stream = stream_index_to_is_gpu.find(consumer.node->stream_index);
    if (consumer_stream == stream_index_to_is_gpu.end() || !consumer_stream->second ||
        consumer.breakdown.wait_on_dependency_microseconds <= 0.0) {
      continue;
    }
    const TimeInterval wait_window =
        dependency_wait_window(consumer.timestamps, consumer.breakdown);
    for (const int producer_pos : consumer.cross_stream_producer_positions) {
      const auto producer_index = static_cast<std::size_t>(producer_pos);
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
  for (std::size_t position = 0; position < gpu_timeline.nodes.size(); ++position) {
    if (overlap.node_position_to_overlap[position].is_measured) {
      overlap.node_position_to_overlap[position].critical_path_gpu_stall_microseconds =
          total_duration(merge_intervals(std::move(cpu_node_stall_intervals[position])));
    }
  }
  return overlap;
}

JsonValue build_mixed_stream_overlap_record(const MixedStreamOverlap& overlap) {
  if (!overlap.is_mixed()) {
    return JsonValue();
  }
  return JsonValue(Object{
      {"gpu_busy_us", json_number(overlap.gpu_busy_microseconds)},
      {"cpu_stream_busy_us", json_number(overlap.cpu_stream_busy_microseconds)},
      {"overlapped_cpu_gpu_us", json_number(overlap.overlapped_cpu_gpu_microseconds)},
      {"gpu_stalled_on_cpu_us", json_number(overlap.gpu_stalled_on_cpu_microseconds)}});
}

} // namespace mlx_perf
