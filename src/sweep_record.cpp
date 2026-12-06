#include "sweep_record.h"

#include "measurement_document.h"
#include "work_record.h"

#include <string>
#include <vector>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;

JsonValue number_or_null(bool is_known, double value) {
  return is_known ? json_number(value) : JsonValue();
}

JsonValue build_sample_summary_record(const SampleSummary& summary,
                                      const std::vector<double>& samples) {
  Array sample_array;
  for (const double sample_value : samples) {
    sample_array.push_back(json_number(sample_value));
  }
  return JsonValue(Object{
      {"median", json_number(summary.median)},
      {"min", json_number(summary.minimum)},
      {"max", json_number(summary.maximum)},
      {"lower_quartile", json_number(summary.lower_quartile)},
      {"upper_quartile", json_number(summary.upper_quartile)},
      {"samples", JsonValue(std::move(sample_array))}});
}

JsonValue build_relative_delta_record(const SweepPointMeasurement& current_point,
                                      const SweepPointMeasurement& reference_point) {
  const double delta_wall =
      current_point.job_wall_summary.median - reference_point.job_wall_summary.median;
  const double delta_gpu =
      current_point.gpu_span_summary.median - reference_point.gpu_span_summary.median;
  const bool has_wall_ratio = reference_point.job_wall_summary.median > 0.0;
  const bool has_gpu_ratio = reference_point.gpu_span_summary.median > 0.0;
  return JsonValue(Object{
      {"delta_job_wall_us", json_number(delta_wall)},
      {"ratio_job_wall", number_or_null(has_wall_ratio,
                                        has_wall_ratio
                                            ? current_point.job_wall_summary.median /
                                                  reference_point.job_wall_summary.median
                                            : 0.0)},
      {"delta_gpu_span_us", json_number(delta_gpu)},
      {"ratio_gpu_span", number_or_null(has_gpu_ratio,
                                        has_gpu_ratio
                                            ? current_point.gpu_span_summary.median /
                                                  reference_point.gpu_span_summary.median
                                            : 0.0)}});
}

JsonValue build_point_record(const SweepMeasurement& sweep_measurement,
                             std::size_t point_index) {
  const SweepPointMeasurement& point = sweep_measurement.points[point_index];
  const SweepPointMeasurement& baseline = sweep_measurement.points.front();
  const NodeWork& work = point.aggregate_work;
  const WorkJudgement& judgement = point.aggregate_work_judgement;
  const std::string limit_name(work_limit_name(judgement.limited_by));
  return JsonValue(Object{
      {"point_name", json_text(point.point_name)},
      {"job_wall_us",
       build_sample_summary_record(point.job_wall_summary, point.job_wall_microseconds)},
      {"gpu_span_us",
       build_sample_summary_record(point.gpu_span_summary, point.gpu_span_microseconds)},
      {"host_submission_us",
       build_sample_summary_record(point.host_submission_summary,
                                   point.host_submission_microseconds)},
      {"executed_node_count",
       json_number(static_cast<double>(point.variant_measurement.gpu_timeline.nodes.size()))},
      {"total_bytes_read", json_number(static_cast<double>(work.bytes_read))},
      {"total_bytes_written", json_number(static_cast<double>(work.bytes_written))},
      {"total_arithmetic_ops",
       number_or_null(work.is_arithmetic_counted, work.arithmetic_operations)},
      {"data_movement_share",
       number_or_null(judgement.has_shares, judgement.data_movement_share)},
      {"arithmetic_share",
       number_or_null(judgement.has_shares && judgement.has_arithmetic_time,
                      judgement.arithmetic_share)},
      {"limited_by", limit_name.empty() ? JsonValue() : json_text(limit_name)},
      {"vs_baseline", build_relative_delta_record(point, baseline)},
      {"vs_previous",
       point_index == 0 ? JsonValue()
                        : build_relative_delta_record(
                              point, sweep_measurement.points[point_index - 1])}});
}

} // namespace

JsonValue build_sweep_record(const SweepMeasurement& sweep_measurement) {
  Array point_records;
  for (std::size_t point_index = 0; point_index < sweep_measurement.points.size();
       ++point_index) {
    point_records.push_back(build_point_record(sweep_measurement, point_index));
  }
  return JsonValue(Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("sweep")},
      {"round_count", json_number(static_cast<double>(sweep_measurement.round_count))},
      {"machine_ceilings", build_machine_ceilings_record(sweep_measurement.machine_ceilings)},
      {"points", JsonValue(std::move(point_records))}});
}

} // namespace mlx_perf
