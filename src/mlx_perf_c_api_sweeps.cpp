#include "mlx_perf/mlx_perf_c_api.h"

#include "c_api_graph_bridge.h"
#include "c_api_support.h"
#include "graph_model.h"
#include "report_sweep_page.h"
#include "sweep_measurement.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace mlx_perf;

constexpr const char* SWEEP_ENTRY_POINT_NAME = "mlx_perf_measure_sweep_to_report";

struct SweepJobSet {
  std::vector<std::unique_ptr<CallbackGraphFactory>> factories;
  std::vector<SweepPointJob> jobs;
  std::unordered_map<int, mlx::core::Stream> stream_index_to_stream;
};

SweepOptions parse_sweep_options(const mlx_perf_sweep_options* options,
                                 CKernelWorkCallbackBridge& callback_bridge) {
  const mlx_perf_sweep_options parsed_options = read_c_options(options, SWEEP_ENTRY_POINT_NAME);
  if (parsed_options.round_count < 0) {
    throw std::invalid_argument(std::string(SWEEP_ENTRY_POINT_NAME) +
                                ": round_count must not be negative");
  }
  SweepOptions sweep_options;
  sweep_options.round_count =
      parsed_options.round_count == 0 ? DEFAULT_SWEEP_ROUND_COUNT : parsed_options.round_count;
  sweep_options.timeline_options.cold_memory = parsed_options.cold_memory != 0;
  sweep_options.timeline_options.custom_kernel_work = build_custom_kernel_work_table(
      parsed_options.kernel_work_declarations, parsed_options.kernel_work_declaration_count,
      parsed_options.kernel_work_callback, parsed_options.kernel_work_callback_payload,
      callback_bridge, SWEEP_ENTRY_POINT_NAME);
  return sweep_options;
}

SweepJobSet build_sweep_job_set(const mlx_perf_variant* points, std::size_t point_count) {
  if (point_count == 0 || points == nullptr) {
    throw std::invalid_argument(std::string(SWEEP_ENTRY_POINT_NAME) + ": null or empty points");
  }
  SweepJobSet job_set;
  job_set.factories.reserve(point_count);
  job_set.jobs.reserve(point_count);
  for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
    require_strings({points[point_index].variant_name}, SWEEP_ENTRY_POINT_NAME);
    require_graph_builder(points[point_index].build_graph, nullptr, SWEEP_ENTRY_POINT_NAME);
    job_set.factories.push_back(std::make_unique<CallbackGraphFactory>(
        points[point_index].build_graph, points[point_index].builder_payload));
    job_set.jobs.push_back({points[point_index].variant_name, *job_set.factories.back()});
    for (const auto& [stream_index, stream] :
         collect_streams(capture_graph(job_set.factories.back()->build_fresh_graph()))) {
      job_set.stream_index_to_stream.emplace(stream_index, stream);
    }
  }
  return job_set;
}

void fill_sweep_summaries(const SweepMeasurement& sweep_measurement,
                          mlx_perf_sweep_point_summary* summaries) {
  if (sweep_measurement.points.empty()) {
    return;
  }
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  const double baseline_median = sweep_measurement.points.front().job_wall_summary.median;
  for (std::size_t point_index = 0; point_index < sweep_measurement.points.size(); ++point_index) {
    const SweepPointMeasurement& point = sweep_measurement.points[point_index];
    const WorkJudgement& judgement = point.aggregate_work_judgement;
    mlx_perf_sweep_point_summary& point_summary = summaries[point_index];
    point_summary.job_wall_median_us = point.job_wall_summary.median;
    point_summary.job_wall_min_us = point.job_wall_summary.minimum;
    point_summary.job_wall_max_us = point.job_wall_summary.maximum;
    point_summary.gpu_span_median_us = point.gpu_span_summary.median;
    point_summary.host_submission_median_us = point.host_submission_summary.median;
    point_summary.data_movement_share =
        judgement.has_shares ? judgement.data_movement_share : quiet_nan;
    point_summary.arithmetic_share =
        (judgement.has_shares && judgement.has_arithmetic_time) ? judgement.arithmetic_share
                                                                : quiet_nan;
    point_summary.ratio_vs_baseline =
        baseline_median > 0.0 ? point.job_wall_summary.median / baseline_median : quiet_nan;
    point_summary.delta_vs_previous_us = point_index == 0
        ? quiet_nan
        : point.job_wall_summary.median -
              sweep_measurement.points[point_index - 1].job_wall_summary.median;
  }
}

void measure_sweep_to_report_impl(const mlx_perf_variant* points,
                                  std::size_t point_count,
                                  const char* report_title,
                                  const char* output_directory,
                                  const char* report_file_base,
                                  const mlx_perf_sweep_options* options,
                                  mlx_perf_sweep_point_summary* point_summaries) {
  require_strings({report_title, output_directory, report_file_base}, SWEEP_ENTRY_POINT_NAME);
  CKernelWorkCallbackBridge callback_bridge;
  const SweepOptions sweep_options = parse_sweep_options(options, callback_bridge);
  const SweepJobSet job_set = build_sweep_job_set(points, point_count);
  const SweepMeasurement sweep_measurement =
      measure_sweep(job_set.jobs, job_set.stream_index_to_stream, sweep_options);
  if (!write_sweep_report_files(report_title, sweep_measurement, output_directory,
                                report_file_base)) {
    throw std::runtime_error("cannot write the sweep report into " + std::string(output_directory));
  }
  if (point_summaries != nullptr) {
    fill_sweep_summaries(sweep_measurement, point_summaries);
  }
}

} // namespace

extern "C" int mlx_perf_measure_sweep_to_report(
    const mlx_perf_variant* points, size_t point_count, const char* report_title,
    const char* output_directory, const char* report_file_base,
    const mlx_perf_sweep_options* options, mlx_perf_sweep_point_summary* point_summaries) {
  clear_last_c_api_error();
  try {
    measure_sweep_to_report_impl(points, point_count, report_title, output_directory,
                                 report_file_base, options, point_summaries);
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}
