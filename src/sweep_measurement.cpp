#include "sweep_measurement.h"

#include "cold_memory_sweep.h"
#include "console_output.h"
#include "progress_reporter.h"
#include "text_format.h"
#include "timed_unit_work.h"

#include <stdexcept>
#include <string>

namespace mlx_perf {
namespace {

struct SweepSide {
  SweepSide(const SweepPointJob& point_job, SweepPointMeasurement& point_measurement)
      : timed_factory(point_job.graph_factory),
        point_measurement(point_measurement) {
    point_measurement.point_name = point_job.point_name;
    point_measurement.variant_measurement.variant_name = point_job.point_name;
  }
  TimedGraphFactory timed_factory;
  SweepPointMeasurement& point_measurement;
};

void validate_sweep_request(const std::vector<SweepPointJob>& sweep_points,
                            const SweepOptions& sweep_options) {
  if (sweep_points.empty()) {
    throw std::invalid_argument("measure_sweep: at least one sweep point is required");
  }
  if (sweep_options.round_count <= 0) {
    throw std::invalid_argument("measure_sweep: round_count must be positive");
  }
  for (std::size_t index = 0; index < sweep_points.size(); ++index) {
    const std::string& name = sweep_points[index].point_name;
    if (name.empty() || name.find('/') != std::string::npos) {
      throw std::invalid_argument("sweep point name \"" + name +
                                  "\" must be non-empty without '/'");
    }
    for (std::size_t earlier = 0; earlier < index; ++earlier) {
      if (are_equal_ignoring_case(sweep_points[earlier].point_name, name)) {
        throw std::invalid_argument("duplicate sweep point name \"" + name +
                                    "\" (ignoring case)");
      }
    }
  }
}

void begin_pass_on_all(std::vector<SweepSide>& sides,
                       MeasurementObserver* measurement_observer,
                       const char* pass_name,
                       const char* phase_description) {
  print_progress_line("[sweep] %s...\n", phase_description);
  if (measurement_observer != nullptr) {
    measurement_observer->on_pass_started("sweep", phase_description);
  }
  for (SweepSide& side : sides) {
    side.timed_factory.begin_pass(pass_name);
  }
}

NodeWork sum_point_work(const VariantMeasurement& variant_measurement) {
  NodeWork total_work;
  const GpuTimeline& gpu_timeline = variant_measurement.gpu_timeline;
  for (std::size_t position = 0; position < gpu_timeline.nodes.size(); ++position) {
    add_node_work(total_work,
                  work_of_node(gpu_timeline, position, variant_measurement.serial_telemetry));
  }
  return total_work;
}

void finalize_point_summaries(SweepPointMeasurement& point,
                              const MachineCeilings& shared_ceilings) {
  point.variant_measurement.machine_ceilings = shared_ceilings;
  point.job_wall_summary = summarize_samples(point.job_wall_microseconds);
  point.host_submission_summary = summarize_samples(point.host_submission_microseconds);
  point.gpu_span_summary = summarize_samples(point.gpu_span_microseconds);
  record_job_wall_samples(point.job_wall_microseconds, point.variant_measurement.job_totals);
  point.aggregate_work = sum_point_work(point.variant_measurement);
  const double reference_gpu_us = point.gpu_span_summary.median > 0.0
      ? point.gpu_span_summary.median
      : point.variant_measurement.gpu_timeline.measured_gpu_compute_microseconds;
  point.aggregate_work_judgement =
      judge_work(point.aggregate_work, shared_ceilings, reference_gpu_us, reference_gpu_us > 0.0);
}

} // namespace

std::vector<std::size_t> sweep_visit_order_for_round(int round_index, std::size_t point_count) {
  std::vector<std::size_t> visit_order;
  if (point_count == 0) {
    return visit_order;
  }
  visit_order.reserve(point_count);
  const std::size_t start_index = static_cast<std::size_t>(round_index) % point_count;
  for (std::size_t offset = 0; offset < point_count; ++offset) {
    visit_order.push_back((start_index + offset) % point_count);
  }
  return visit_order;
}

SweepMeasurement measure_sweep(
    const std::vector<SweepPointJob>& sweep_points,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    const SweepOptions& sweep_options,
    MeasurementObserver* measurement_observer) {
  validate_sweep_request(sweep_points, sweep_options);
  const std::size_t point_count = sweep_points.size();
  SweepMeasurement sweep_measurement;
  sweep_measurement.round_count = sweep_options.round_count;
  sweep_measurement.points.resize(point_count);

  std::vector<SweepSide> sides;
  sides.reserve(point_count);
  for (std::size_t index = 0; index < point_count; ++index) {
    sides.emplace_back(sweep_points[index], sweep_measurement.points[index]);
  }

  const int total_steps =
      static_cast<int>(point_count) * (1 + 2 * sweep_options.round_count + 2);
  ProgressReporter progress("sweep passes", total_steps);
  int completed_steps = 0;

  const MachineCeilings before_ceilings = measure_machine_ceilings("before passes");
  begin_pass_on_all(sides, measurement_observer, "warm_up",
                    "warm-up, all sweep points (compile/JIT; discarded)");
  for (SweepSide& side : sides) {
    run_warm_up(side.timed_factory);
    progress.update(++completed_steps);
  }

  ColdMemorySweeper cold_memory_sweeper(sweep_options.timeline_options.cold_memory);
  begin_pass_on_all(sides, measurement_observer, "job_wall",
                    "uninstrumented rounds: job wall and host submission, rotated");
  for (int round_index = 0; round_index < sweep_options.round_count; ++round_index) {
    for (const std::size_t point_index : sweep_visit_order_for_round(round_index, point_count)) {
      SweepSide& side = sides[point_index];
      cold_memory_sweeper.sweep();
      const PipelinePassTiming timing =
          sample_job_wall_once_for_round(side.timed_factory, round_index);
      side.point_measurement.job_wall_microseconds.push_back(timing.job_wall_microseconds);
      side.point_measurement.host_submission_microseconds.push_back(
          timing.host_submission_microseconds);
      progress.update(++completed_steps);
    }
  }

  begin_pass_on_all(sides, measurement_observer, "gpu_span",
                    "GPU-span rounds: whole job as one timed unit, rotated");
  for (int round_index = 0; round_index < sweep_options.round_count; ++round_index) {
    for (const std::size_t point_index : sweep_visit_order_for_round(round_index, point_count)) {
      SweepSide& side = sides[point_index];
      cold_memory_sweeper.sweep();
      side.point_measurement.gpu_span_microseconds.push_back(
          measure_gpu_span_once_for_round(side.timed_factory, stream_index_to_stream, round_index));
      progress.update(++completed_steps);
    }
  }

  begin_pass_on_all(sides, measurement_observer, "timeline",
                    "illustrative timeline per sweep point");
  for (SweepSide& side : sides) {
    cold_memory_sweeper.sweep();
    TimelineCapture capture =
        capture_timeline(side.timed_factory, stream_index_to_stream, sweep_options.timeline_options);
    side.point_measurement.variant_measurement.timeline_graph = std::move(capture.timeline_graph);
    side.point_measurement.variant_measurement.gpu_timeline = std::move(capture.gpu_timeline);
    progress.update(++completed_steps);
  }
  cold_memory_sweeper.release();

  begin_pass_on_all(sides, measurement_observer, "serial", "serial pass per sweep point");
  for (SweepSide& side : sides) {
    run_serial_pass(side.timed_factory, stream_index_to_stream, side.point_measurement.variant_measurement);
    side.point_measurement.variant_measurement.graph_build_passes = side.timed_factory.build_passes();
    progress.update(++completed_steps);
  }

  sweep_measurement.machine_ceilings =
      merge_faster_of_two(before_ceilings, measure_machine_ceilings("after passes"));
  for (SweepPointMeasurement& point : sweep_measurement.points) {
    finalize_point_summaries(point, sweep_measurement.machine_ceilings);
  }
  progress.finish(completed_steps);
  return sweep_measurement;
}

} // namespace mlx_perf
