#include "mlx_perf/mlx_perf_c_api.h"

#include "c_api_support.h"
#include "custom_kernel_work.h"
#include "graph_build_timer.h"
#include "graph_factory.h"
#include "graph_model.h"
#include "mlx_c_interop.h"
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

class SweepCallbackFactory final : public GraphFactory {
 public:
  SweepCallbackFactory(mlx_perf_build_graph_fn build_graph, void* builder_payload)
      : build_graph_(build_graph), builder_payload_(builder_payload) {}

  std::vector<mlx::core::array> build_fresh_graph() const override {
    mlx_vector_array fresh_outputs = mlx_vector_array_new();
    const int status = build_graph_(fresh_outputs, builder_payload_);
    if (status != 0) {
      mlx_vector_array_free(fresh_outputs);
      throw std::runtime_error("build_graph callback returned " + std::to_string(status));
    }
    std::vector<mlx::core::array> outputs;
    try {
      outputs = read_mlx_c_vector(fresh_outputs);
    } catch (...) {
      mlx_vector_array_free(fresh_outputs);
      throw;
    }
    mlx_vector_array_free(fresh_outputs);
    if (outputs.empty()) {
      throw std::runtime_error("build_graph callback produced no outputs");
    }
    return outputs;
  }

 private:
  mlx_perf_build_graph_fn build_graph_;
  void* builder_payload_;
};

struct SweepWorkCallbackBridge {
  mlx_perf_kernel_work_fn callback = nullptr;
  void* payload = nullptr;
};

KernelWorkDeclaration convert_declaration(const mlx_perf_kernel_work_declaration& c_decl,
                                          bool requires_name,
                                          const char* entry_point_name) {
  KernelWorkDeclaration declaration;
  if (c_decl.kernel_name != nullptr) {
    declaration.kernel_name = c_decl.kernel_name;
  }
  if (requires_name && declaration.kernel_name.empty()) {
    throw std::invalid_argument(std::string(entry_point_name) +
                                ": empty kernel_name in work declaration");
  }
  declaration.has_bytes_read = c_decl.has_bytes_read != 0;
  declaration.bytes_read = c_decl.bytes_read;
  declaration.has_bytes_written = c_decl.has_bytes_written != 0;
  declaration.bytes_written = c_decl.bytes_written;
  declaration.has_arithmetic_operations = c_decl.has_arithmetic_operations != 0;
  declaration.arithmetic_operations = c_decl.arithmetic_operations;
  validate_kernel_work_declaration(declaration);
  return declaration;
}

bool invoke_sweep_work_callback(const GraphNode& graph_node,
                                KernelWorkDeclaration& declaration_out,
                                void* bridge_payload) {
  const auto* bridge = static_cast<const SweepWorkCallbackBridge*>(bridge_payload);
  mlx_perf_kernel_work_declaration c_decl{};
  const int* shape_data =
      graph_node.shape_dimensions.empty() ? nullptr : graph_node.shape_dimensions.data();
  if (bridge->callback(graph_node.kernel_name.c_str(), shape_data,
                       graph_node.shape_dimensions.size(), &c_decl, bridge->payload) == 0) {
    return false;
  }
  declaration_out = convert_declaration(c_decl, false, "kernel_work_callback");
  return true;
}

void fill_sweep_summaries(const SweepMeasurement& sweep_measurement,
                          mlx_perf_sweep_point_summary* summaries) {
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  const double baseline_median = sweep_measurement.points.front().job_wall_summary.median;
  for (std::size_t index = 0; index < sweep_measurement.points.size(); ++index) {
    const SweepPointMeasurement& point = sweep_measurement.points[index];
    const WorkJudgement& judgement = point.aggregate_work_judgement;
    mlx_perf_sweep_point_summary& out = summaries[index];
    out.job_wall_median_us = point.job_wall_summary.median;
    out.job_wall_min_us = point.job_wall_summary.minimum;
    out.job_wall_max_us = point.job_wall_summary.maximum;
    out.gpu_span_median_us = point.gpu_span_summary.median;
    out.host_submission_median_us = point.host_submission_summary.median;
    out.data_movement_share = judgement.has_shares ? judgement.data_movement_share : quiet_nan;
    out.arithmetic_share =
        (judgement.has_shares && judgement.has_arithmetic_time) ? judgement.arithmetic_share
                                                                : quiet_nan;
    out.ratio_vs_baseline =
        baseline_median > 0.0 ? point.job_wall_summary.median / baseline_median : quiet_nan;
    out.delta_vs_previous_us = index == 0
        ? quiet_nan
        : point.job_wall_summary.median -
              sweep_measurement.points[index - 1].job_wall_summary.median;
  }
}

void measure_sweep_to_report_impl(const mlx_perf_variant* points,
                                  std::size_t point_count,
                                  const char* report_title,
                                  const char* output_directory,
                                  const char* report_file_base,
                                  const mlx_perf_sweep_options* options,
                                  mlx_perf_sweep_point_summary* point_summaries) {
  constexpr const char* ENTRY_NAME = "mlx_perf_measure_sweep_to_report";
  require_strings({report_title, output_directory, report_file_base}, ENTRY_NAME);
  if (point_count == 0 || points == nullptr) {
    throw std::invalid_argument(std::string(ENTRY_NAME) + ": null or empty points");
  }
  const mlx_perf_sweep_options parsed_options = read_c_options(options, ENTRY_NAME);
  if (parsed_options.round_count < 0) {
    throw std::invalid_argument(std::string(ENTRY_NAME) + ": round_count must not be negative");
  }
  SweepOptions sweep_options;
  sweep_options.round_count =
      parsed_options.round_count == 0 ? DEFAULT_SWEEP_ROUND_COUNT : parsed_options.round_count;
  sweep_options.timeline_options.cold_memory = parsed_options.cold_memory != 0;

  if (parsed_options.kernel_work_declaration_count > 0 &&
      parsed_options.kernel_work_declarations == nullptr) {
    throw std::invalid_argument(std::string(ENTRY_NAME) + ": null kernel_work_declarations");
  }
  for (std::size_t index = 0; index < parsed_options.kernel_work_declaration_count; ++index) {
    sweep_options.timeline_options.custom_kernel_work.declarations.push_back(
        convert_declaration(parsed_options.kernel_work_declarations[index], true, ENTRY_NAME));
  }
  SweepWorkCallbackBridge callback_bridge;
  if (parsed_options.kernel_work_callback != nullptr) {
    callback_bridge = {parsed_options.kernel_work_callback,
                       parsed_options.kernel_work_callback_payload};
    sweep_options.timeline_options.custom_kernel_work.lookup_callback = invoke_sweep_work_callback;
    sweep_options.timeline_options.custom_kernel_work.callback_payload = &callback_bridge;
  }

  std::vector<std::unique_ptr<SweepCallbackFactory>> factories;
  std::vector<SweepPointJob> jobs;
  std::unordered_map<int, mlx::core::Stream> stream_index_to_stream;
  factories.reserve(point_count);
  jobs.reserve(point_count);
  for (std::size_t index = 0; index < point_count; ++index) {
    if (points[index].variant_name == nullptr || points[index].build_graph == nullptr) {
      throw std::invalid_argument(std::string(ENTRY_NAME) + ": null argument");
    }
    factories.push_back(std::make_unique<SweepCallbackFactory>(points[index].build_graph,
                                                               points[index].builder_payload));
    jobs.push_back({points[index].variant_name, *factories.back()});
    for (const auto& [stream_index, stream] :
         collect_streams(capture_graph(factories.back()->build_fresh_graph()))) {
      stream_index_to_stream.emplace(stream_index, stream);
    }
  }

  const SweepMeasurement sweep_measurement =
      measure_sweep(jobs, stream_index_to_stream, sweep_options);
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
