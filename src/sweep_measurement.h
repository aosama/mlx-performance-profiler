#pragma once

// Sweep measurement: one concern only — measure N named jobs in one
// interleaved session where each round visits all N points in a rotated order
// (spreading thermal drift evenly across every point) and output shapes/dtypes
// may differ freely across points (#67).

#include "machine_ceilings.h"
#include "measurement_session.h"
#include "node_work.h"
#include "sample_statistics.h"
#include "work_limits.h"

#include "mlx/stream.h"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_perf {

inline constexpr int DEFAULT_SWEEP_ROUND_COUNT = 12;

struct SweepPointJob {
  std::string point_name;
  const GraphFactory& graph_factory;
};

struct SweepOptions {
  int round_count = DEFAULT_SWEEP_ROUND_COUNT;
  TimelineOptions timeline_options = {};
};

struct SweepPointMeasurement {
  std::string point_name;
  VariantMeasurement variant_measurement;
  std::vector<double> job_wall_microseconds;
  std::vector<double> host_submission_microseconds;
  std::vector<double> gpu_span_microseconds;
  SampleSummary job_wall_summary;
  SampleSummary gpu_span_summary;
  SampleSummary host_submission_summary;
  NodeWork aggregate_work;
  WorkJudgement aggregate_work_judgement;

  SweepPointMeasurement() = default;
  SweepPointMeasurement(SweepPointMeasurement&&) = default;
  SweepPointMeasurement& operator=(SweepPointMeasurement&&) = default;
  SweepPointMeasurement(const SweepPointMeasurement&) = delete;
  SweepPointMeasurement& operator=(const SweepPointMeasurement&) = delete;
};

struct SweepMeasurement {
  int round_count = 0;
  MachineCeilings machine_ceilings;
  std::vector<SweepPointMeasurement> points;

  SweepMeasurement() = default;
  SweepMeasurement(SweepMeasurement&&) = default;
  SweepMeasurement& operator=(SweepMeasurement&&) = default;
  SweepMeasurement(const SweepMeasurement&) = delete;
  SweepMeasurement& operator=(const SweepMeasurement&) = delete;
};

// Rotated visit order for round `round_index`: [(round_index + offset) % N].
std::vector<std::size_t> sweep_visit_order_for_round(int round_index, std::size_t point_count);

// Measures every point in `sweep_points` with one shared before/after ceiling
// bracket, one warm-up per point, `round_count` rotated interleaved rounds for
// job wall and GPU span, and one illustrative timeline + serial pass per point.
// Throws std::invalid_argument on empty points, invalid/duplicate names, or
// non-positive round_count.
SweepMeasurement measure_sweep(
    const std::vector<SweepPointJob>& sweep_points,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    const SweepOptions& sweep_options = {},
    MeasurementObserver* measurement_observer = nullptr);

} // namespace mlx_perf
