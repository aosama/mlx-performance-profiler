#include "mlx_perf/mlx_perf_c_api.h"

#include "c_api_support.h"
#include "graph_factory.h"
#include "console_output.h"
#include "graph_build_timer.h"
#include "graph_model.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_file.h"
#include "paired_measurement.h"
#include "report_bundle.h"
#include "text_format.h"
#include "measurement_session.h"
#include "mlx_c_interop.h"
#include "report_writer.h"
#include "dispatch_recorder.h"

#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {

using namespace mlx_perf;

// Adapts the C callback to the GraphFactory seam the measurement uses: a new
// MLX-C vector per call, filled by the caller, read, then freed here.
class CallbackGraphFactory final : public GraphFactory {
 public:
  CallbackGraphFactory(mlx_perf_build_graph_fn build_graph, void* builder_payload,
                       mlx_perf_build_graph_for_round_fn build_graph_for_round = nullptr)
      : build_graph_(build_graph),
        build_graph_for_round_(build_graph_for_round),
        builder_payload_(builder_payload) {}

  std::vector<mlx::core::array> build_fresh_graph() const override {
    return build_with_round_index(-1);
  }

  std::vector<mlx::core::array> build_fresh_graph_for_round(int round_index) const override {
    return build_with_round_index(round_index);
  }

 private:
  std::vector<mlx::core::array> build_with_round_index(int round_index) const {
    mlx_vector_array fresh_outputs = mlx_vector_array_new();
    const int callback_status = build_graph_for_round_ != nullptr
        ? build_graph_for_round_(fresh_outputs, round_index, builder_payload_)
        : build_graph_(fresh_outputs, builder_payload_);
    if (callback_status != 0) {
      mlx_vector_array_free(fresh_outputs);
      throw std::runtime_error("build_graph callback returned " +
                               std::to_string(callback_status));
    }
    std::vector<mlx::core::array> output_nodes;
    try {
      output_nodes = read_mlx_c_vector(fresh_outputs);
    } catch (...) {
      mlx_vector_array_free(fresh_outputs);
      throw;
    }
    mlx_vector_array_free(fresh_outputs);
    if (output_nodes.empty()) {
      throw std::runtime_error("build_graph callback produced no outputs");
    }
    return output_nodes;
  }

  mlx_perf_build_graph_fn build_graph_;
  mlx_perf_build_graph_for_round_fn build_graph_for_round_;
  void* builder_payload_;
};

void fill_summary(const VariantMeasurement& variant_measurement,
                  mlx_perf_job_summary& summary) {
  const JobTotals& job_totals = variant_measurement.job_totals;
  const GpuTimeline& gpu_timeline = variant_measurement.gpu_timeline;
  summary.job_wall_median_us = job_totals.job_wall_microseconds;
  summary.job_wall_min_us = job_totals.job_wall_min_microseconds;
  summary.job_wall_max_us = job_totals.job_wall_max_microseconds;
  summary.timeline_wall_us = gpu_timeline.timeline_wall_microseconds;
  summary.sum_of_stages_us = job_totals.sum_of_stages_microseconds;
  summary.measured_gpu_execution_us = gpu_timeline.measured_gpu_compute_microseconds;
  summary.cross_stream_stall_us = gpu_timeline.cross_stream_stall_microseconds;
  summary.executed_node_count = static_cast<int>(gpu_timeline.nodes.size());
  summary.gpu_measured_node_count = gpu_timeline.gpu_measured_node_count;
  summary.stream_count = static_cast<int>(gpu_timeline.streams.size());
}

// The callback and the strings of a single-job entry point.
void require_arguments(mlx_perf_build_graph_fn build_graph,
                       std::initializer_list<const char*> required_strings,
                       const char* entry_point_name) {
  if (build_graph == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) + ": null argument");
  }
  require_strings(required_strings, entry_point_name);
}

struct CKernelWorkCallbackBridge {
  mlx_perf_kernel_work_fn callback = nullptr;
  void* payload = nullptr;
};

KernelWorkDeclaration convert_c_work_declaration(
    const mlx_perf_kernel_work_declaration& c_declaration,
    bool requires_name,
    const char* entry_point_name) {
  KernelWorkDeclaration declaration;
  if (c_declaration.kernel_name != nullptr) {
    declaration.kernel_name = c_declaration.kernel_name;
  }
  if (requires_name && declaration.kernel_name.empty()) {
    throw std::invalid_argument(std::string(entry_point_name) +
                                ": empty kernel_name in work declaration");
  }
  declaration.has_bytes_read = c_declaration.has_bytes_read != 0;
  declaration.bytes_read = c_declaration.bytes_read;
  declaration.has_bytes_written = c_declaration.has_bytes_written != 0;
  declaration.bytes_written = c_declaration.bytes_written;
  declaration.has_arithmetic_operations = c_declaration.has_arithmetic_operations != 0;
  declaration.arithmetic_operations = c_declaration.arithmetic_operations;
  validate_kernel_work_declaration(declaration);
  return declaration;
}

bool invoke_c_kernel_work_callback(const GraphNode& graph_node,
                                   KernelWorkDeclaration& declaration_out,
                                   void* bridge_payload) {
  const auto* bridge = static_cast<const CKernelWorkCallbackBridge*>(bridge_payload);
  mlx_perf_kernel_work_declaration c_declaration{};
  const int* shape_data =
      graph_node.shape_dimensions.empty() ? nullptr : graph_node.shape_dimensions.data();
  const int provided = bridge->callback(graph_node.kernel_name.c_str(), shape_data,
                                        graph_node.shape_dimensions.size(),
                                        &c_declaration, bridge->payload);
  if (provided == 0) {
    return false;
  }
  declaration_out = convert_c_work_declaration(c_declaration, false, "kernel_work_callback");
  return true;
}

CustomKernelWorkTable build_custom_kernel_work_table(
    const mlx_perf_kernel_work_declaration* declarations,
    std::size_t declaration_count,
    mlx_perf_kernel_work_fn callback,
    void* callback_payload,
    CKernelWorkCallbackBridge& callback_bridge,
    const char* entry_point_name) {
  CustomKernelWorkTable work_table;
  if (declaration_count > 0 && declarations == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) +
                                ": null kernel_work_declarations");
  }
  for (std::size_t declaration_index = 0; declaration_index < declaration_count;
       ++declaration_index) {
    work_table.declarations.push_back(
        convert_c_work_declaration(declarations[declaration_index], true, entry_point_name));
  }
  if (callback != nullptr) {
    callback_bridge = {callback, callback_payload};
    work_table.lookup_callback = invoke_c_kernel_work_callback;
    work_table.callback_payload = &callback_bridge;
  }
  return work_table;
}

// Both entry points measure the same way. The stream-discovery build is
// timed like every other build and reported first, so a caller sees all
// eleven calls into its callback.
VariantMeasurement measure_callback_job(
    mlx_perf_build_graph_fn build_graph, void* builder_payload, const char* variant_name,
    const TimelineOptions& timeline_options,
    mlx_perf_build_graph_for_round_fn build_graph_for_round = nullptr) {
  const CallbackGraphFactory graph_factory(build_graph, builder_payload, build_graph_for_round);
  TimedGraphFactory discovery_factory(graph_factory);
  discovery_factory.begin_pass("stream_discovery");
  // Streams are read from the job's own primitives on a throwaway graph.
  const auto stream_index_to_stream =
      collect_streams(capture_graph(discovery_factory.build_fresh_graph()));
  VariantMeasurement variant_measurement =
      measure_variant(variant_name, graph_factory, stream_index_to_stream, nullptr,
                      timeline_options);
  variant_measurement.graph_build_passes.insert(
      variant_measurement.graph_build_passes.begin(),
      discovery_factory.build_passes().begin(), discovery_factory.build_passes().end());
  return variant_measurement;
}

void write_measurements_or_throw(const VariantMeasurement& variant_measurement,
                                 const char* output_directory, const char* file_base) {
  if (write_measurement_file(variant_measurement, output_directory, file_base).empty()) {
    throw std::runtime_error("cannot write the measurements into " +
                             std::string(output_directory));
  }
}

void profile_to_report(mlx_perf_build_graph_fn build_graph, void* builder_payload,
                       const char* variant_name, const char* report_title,
                       const char* output_directory, const char* report_file_base,
                       const mlx_perf_profile_options* options,
                       mlx_perf_job_summary* summary, const char* entry_point_name) {
  require_arguments(build_graph,
                    {variant_name, report_title, output_directory, report_file_base},
                    entry_point_name);
  const mlx_perf_profile_options parsed_options = read_c_options(options, entry_point_name);
  CKernelWorkCallbackBridge callback_bridge;
  TimelineOptions timeline_options;
  timeline_options.cold_memory = parsed_options.cold_memory != 0;
  timeline_options.custom_kernel_work = build_custom_kernel_work_table(
      parsed_options.kernel_work_declarations, parsed_options.kernel_work_declaration_count,
      parsed_options.kernel_work_callback, parsed_options.kernel_work_callback_payload,
      callback_bridge, entry_point_name);
  const VariantMeasurement variant_measurement = measure_callback_job(
      build_graph, builder_payload, variant_name, timeline_options,
      parsed_options.build_graph_for_round);
  const ReportInputs report_inputs{
      report_title, variant_measurement.timeline_graph,
      variant_measurement.gpu_timeline, variant_measurement.serial_telemetry,
      variant_measurement.job_totals, variant_measurement.machine_ceilings};
  const ReportPaths report_paths =
      write_report(report_inputs, write_json(build_measurement_document(variant_measurement)),
                   output_directory, report_file_base);
  if (!report_paths.is_written) {
    throw std::runtime_error("cannot write the report into " +
                             std::string(output_directory));
  }
  write_measurements_or_throw(variant_measurement, output_directory, report_file_base);
  if (summary != nullptr) {
    fill_summary(variant_measurement, *summary);
  }
}

void profile_to_measurements(mlx_perf_build_graph_fn build_graph, void* builder_payload,
                             const char* variant_name, const char* output_directory,
                             const char* measurements_file_base,
                             const mlx_perf_profile_options* options,
                             mlx_perf_job_summary* summary, const char* entry_point_name) {
  require_arguments(build_graph, {variant_name, output_directory, measurements_file_base},
                    entry_point_name);
  const mlx_perf_profile_options parsed_options = read_c_options(options, entry_point_name);
  CKernelWorkCallbackBridge callback_bridge;
  TimelineOptions timeline_options;
  timeline_options.cold_memory = parsed_options.cold_memory != 0;
  timeline_options.custom_kernel_work = build_custom_kernel_work_table(
      parsed_options.kernel_work_declarations, parsed_options.kernel_work_declaration_count,
      parsed_options.kernel_work_callback, parsed_options.kernel_work_callback_payload,
      callback_bridge, entry_point_name);
  const VariantMeasurement variant_measurement = measure_callback_job(
      build_graph, builder_payload, variant_name, timeline_options,
      parsed_options.build_graph_for_round);
  write_measurements_or_throw(variant_measurement, output_directory, measurements_file_base);
  if (summary != nullptr) {
    fill_summary(variant_measurement, *summary);
  }
}

// Variant names become file names (<base>_<name>.html), so an empty name, a
// '/', or two equal names would write files that collide or go astray.
void require_comparable_variants(const mlx_perf_variant* baseline,
                                 const mlx_perf_variant* candidate,
                                 const char* entry_point_name) {
  if (baseline == nullptr || candidate == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) + ": null variant");
  }
  for (const mlx_perf_variant* compared_variant : {baseline, candidate}) {
    require_arguments(compared_variant->build_graph, {compared_variant->variant_name},
                      entry_point_name);
    const std::string variant_name = compared_variant->variant_name;
    if (variant_name.empty() || variant_name.find('/') != std::string::npos) {
      throw std::invalid_argument(std::string(entry_point_name) + ": variant name \"" +
                                  variant_name + "\" must be non-empty without '/'");
    }
  }
  // Case-insensitive: on macOS's default file system "Stock" and "stock" name
  // the same files, and one variant's report would overwrite the other's.
  if (are_equal_ignoring_case(baseline->variant_name, candidate->variant_name)) {
    throw std::invalid_argument(std::string(entry_point_name) + ": both variants are named \"" +
                                std::string(baseline->variant_name) + "\" (ignoring case)");
  }
}

// Each variant's streams are discovered on its own throwaway graph (timed
// like every other build); the pair is measured on their union.
void discover_streams(TimedGraphFactory& discovery_factory,
                      std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream) {
  discovery_factory.begin_pass("stream_discovery");
  for (const auto& [stream_index, stream] :
       collect_streams(capture_graph(discovery_factory.build_fresh_graph()))) {
    stream_index_to_stream.emplace(stream_index, stream);
  }
}

void prepend_build_passes(const TimedGraphFactory& discovery_factory,
                          VariantMeasurement& variant_measurement) {
  variant_measurement.graph_build_passes.insert(
      variant_measurement.graph_build_passes.begin(),
      discovery_factory.build_passes().begin(), discovery_factory.build_passes().end());
}

void fill_comparison_summary(const PairedMeasurement& paired_measurement,
                             mlx_perf_comparison_summary& comparison_summary) {
  fill_summary(paired_measurement.baseline, comparison_summary.baseline);
  fill_summary(paired_measurement.candidate, comparison_summary.candidate);
  const PairComparisons pair_comparisons = compare_pair(paired_measurement);
  fill_metric_comparison(pair_comparisons.job_wall, comparison_summary.job_wall);
  fill_metric_comparison(pair_comparisons.gpu_span, comparison_summary.gpu_span);
  fill_metric_comparison(pair_comparisons.host_submission, comparison_summary.host_submission);
  comparison_summary.max_absolute_output_difference =
      paired_measurement.output_agreement.max_absolute_difference;
}

void compare_to_report(const mlx_perf_variant* baseline, const mlx_perf_variant* candidate,
                       const char* report_title, const char* output_directory,
                       const char* report_file_base, const mlx_perf_compare_options* options,
                       mlx_perf_comparison_summary* summary, const char* entry_point_name) {
  require_comparable_variants(baseline, candidate, entry_point_name);
  require_strings({report_title, output_directory, report_file_base}, entry_point_name);
  const mlx_perf_compare_options parsed_options = read_c_options(options, entry_point_name);
  CKernelWorkCallbackBridge callback_bridge;
  PairOptions pair_options;
  pair_options.comparison_kind = parsed_options.allow_different_outputs != 0
      ? ComparisonKind::different_work
      : ComparisonKind::same_work;
  pair_options.timeline_options.cold_memory = parsed_options.cold_memory != 0;
  pair_options.timeline_options.custom_kernel_work = build_custom_kernel_work_table(
      parsed_options.kernel_work_declarations, parsed_options.kernel_work_declaration_count,
      parsed_options.kernel_work_callback, parsed_options.kernel_work_callback_payload,
      callback_bridge, entry_point_name);
  const CallbackGraphFactory baseline_factory(
      baseline->build_graph, baseline->builder_payload,
      parsed_options.baseline_build_graph_for_round);
  const CallbackGraphFactory candidate_factory(
      candidate->build_graph, candidate->builder_payload,
      parsed_options.candidate_build_graph_for_round);
  TimedGraphFactory baseline_discovery(baseline_factory);
  TimedGraphFactory candidate_discovery(candidate_factory);
  std::unordered_map<int, mlx::core::Stream> stream_index_to_stream;
  discover_streams(baseline_discovery, stream_index_to_stream);
  discover_streams(candidate_discovery, stream_index_to_stream);
  PairedMeasurement paired_measurement =
      measure_pair({baseline->variant_name, baseline_factory},
                   {candidate->variant_name, candidate_factory}, stream_index_to_stream,
                   pair_options);
  prepend_build_passes(baseline_discovery, paired_measurement.baseline);
  prepend_build_passes(candidate_discovery, paired_measurement.candidate);
  if (!write_report_bundle({report_title, output_directory, report_file_base},
                           paired_measurement)) {
    throw std::runtime_error("cannot write the comparison into " +
                             std::string(output_directory));
  }
  if (summary != nullptr) {
    fill_comparison_summary(paired_measurement, *summary);
  }
}

} // namespace

extern "C" int mlx_perf_profile_to_report(
    mlx_perf_build_graph_fn build_graph, void* builder_payload, const char* variant_name,
    const char* report_title, const char* output_directory, const char* report_file_base,
    mlx_perf_job_summary* summary) {
  clear_last_c_api_error();
  try {
    profile_to_report(build_graph, builder_payload, variant_name, report_title,
                      output_directory, report_file_base, nullptr, summary,
                      "mlx_perf_profile_to_report");
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_profile_to_report_with_options(
    mlx_perf_build_graph_fn build_graph, void* builder_payload, const char* variant_name,
    const char* report_title, const char* output_directory, const char* report_file_base,
    const mlx_perf_profile_options* options, mlx_perf_job_summary* summary) {
  clear_last_c_api_error();
  try {
    profile_to_report(build_graph, builder_payload, variant_name, report_title,
                      output_directory, report_file_base, options, summary,
                      "mlx_perf_profile_to_report_with_options");
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_profile_to_measurements(
    mlx_perf_build_graph_fn build_graph, void* builder_payload, const char* variant_name,
    const char* output_directory, const char* measurements_file_base,
    mlx_perf_job_summary* summary) {
  clear_last_c_api_error();
  try {
    profile_to_measurements(build_graph, builder_payload, variant_name, output_directory,
                            measurements_file_base, nullptr, summary,
                            "mlx_perf_profile_to_measurements");
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_profile_to_measurements_with_options(
    mlx_perf_build_graph_fn build_graph, void* builder_payload, const char* variant_name,
    const char* output_directory, const char* measurements_file_base,
    const mlx_perf_profile_options* options, mlx_perf_job_summary* summary) {
  clear_last_c_api_error();
  try {
    profile_to_measurements(build_graph, builder_payload, variant_name, output_directory,
                            measurements_file_base, options, summary,
                            "mlx_perf_profile_to_measurements_with_options");
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_compare_to_report(
    const mlx_perf_variant* baseline, const mlx_perf_variant* candidate,
    const char* report_title, const char* output_directory, const char* report_file_base,
    mlx_perf_comparison_summary* summary) {
  clear_last_c_api_error();
  try {
    compare_to_report(baseline, candidate, report_title, output_directory, report_file_base,
                      nullptr, summary, "mlx_perf_compare_to_report");
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_compare_to_report_with_options(
    const mlx_perf_variant* baseline, const mlx_perf_variant* candidate,
    const char* report_title, const char* output_directory, const char* report_file_base,
    const mlx_perf_compare_options* options, mlx_perf_comparison_summary* summary) {
  clear_last_c_api_error();
  try {
    compare_to_report(baseline, candidate, report_title, output_directory, report_file_base,
                      options, summary, "mlx_perf_compare_to_report_with_options");
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" void mlx_perf_set_console_output(int is_enabled) {
  set_console_output_enabled(is_enabled != 0);
}

extern "C" int mlx_perf_install_launch_recorder(void) {
  return install_dispatch_recorder() ? 1 : 0;
}

extern "C" const char* mlx_perf_version(void) { return MLX_PERF_VERSION_STRING; }

extern "C" const char* mlx_perf_last_error(void) { return last_c_api_error(); }
