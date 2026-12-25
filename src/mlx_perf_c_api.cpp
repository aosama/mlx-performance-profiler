#include "mlx_perf/mlx_perf_c_api.h"

#include "c_api_advisor.h"
#include "c_api_graph_bridge.h"
#include "c_api_support.h"
#include "console_output.h"
#include "dispatch_recorder.h"
#include "embedded_graph_document.h"
#include "exported_function_job.h"
#include "graph_build_timer.h"
#include "graph_model.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_file.h"
#include "measurement_session.h"
#include "mlx_prefix_doctor.h"
#include "paired_measurement.h"
#include "plan_advisor.h"
#include "report_bundle.h"
#include "report_writer.h"
#include "text_format.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {

using namespace mlx_perf;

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

TimelineOptions build_profile_timeline_options(const mlx_perf_profile_options& parsed_options,
                                               CKernelWorkCallbackBridge& callback_bridge,
                                               const char* entry_point_name) {
  TimelineOptions timeline_options;
  timeline_options.cold_memory = parsed_options.cold_memory != 0;
  timeline_options.custom_kernel_work = build_custom_kernel_work_table(
      parsed_options.kernel_work_declarations, parsed_options.kernel_work_declaration_count,
      parsed_options.kernel_work_callback, parsed_options.kernel_work_callback_payload,
      callback_bridge, entry_point_name);
  return timeline_options;
}

void verify_no_mid_build_evaluation(const std::vector<GraphBuildPass>& build_passes,
                                    const char* entry_point_name) {
  int total_waits = 0;
  int total_command_buffers = 0;
  std::string first_caller_symbol;
  for (const GraphBuildPass& pass : build_passes) {
    total_waits += pass.mid_build_blocking_wait_count;
    total_command_buffers += pass.mid_build_command_buffer_count;
    for (const BlockingWaitEvent& wait_event : pass.mid_build_wait_events) {
      if (first_caller_symbol.empty() && !wait_event.caller_symbol.empty()) {
        first_caller_symbol = wait_event.caller_symbol;
      }
    }
  }
  if (total_waits == 0 && total_command_buffers == 0) {
    return;
  }
  std::string detail = std::to_string(total_waits) + " blocking wait(s), " +
                       std::to_string(total_command_buffers) + " command buffer(s)";
  if (!first_caller_symbol.empty()) {
    detail += " at " + first_caller_symbol;
  }
  throw std::runtime_error(std::string(entry_point_name) +
                           ": build_graph triggered mid-build GPU evaluation (" + detail + ")");
}

// Both entry points measure the same way. The stream-discovery build is
// timed like every other build and reported first, so a caller sees all
// eleven calls into its callback.
VariantMeasurement measure_callback_job(
    mlx_perf_build_graph_fn build_graph, void* builder_payload, const char* variant_name,
    const TimelineOptions& timeline_options,
    mlx_perf_build_graph_for_round_fn build_graph_for_round,
    bool forbid_mid_build_eval,
    const char* entry_point_name) {
  const CallbackGraphFactory graph_factory(build_graph, builder_payload, build_graph_for_round);
  TimedGraphFactory discovery_factory(graph_factory);
  discovery_factory.begin_pass("stream_discovery");
  // Streams are read from the job's own primitives on a throwaway graph.
  const auto stream_index_to_stream =
      collect_streams(capture_graph(discovery_factory.build_fresh_graph()));
  if (forbid_mid_build_eval) {
    verify_no_mid_build_evaluation(discovery_factory.build_passes(), entry_point_name);
  }
  VariantMeasurement variant_measurement =
      measure_variant(variant_name, graph_factory, stream_index_to_stream, nullptr,
                      timeline_options);
  variant_measurement.graph_build_passes.insert(
      variant_measurement.graph_build_passes.begin(),
      discovery_factory.build_passes().begin(), discovery_factory.build_passes().end());
  if (forbid_mid_build_eval) {
    verify_no_mid_build_evaluation(variant_measurement.graph_build_passes, entry_point_name);
  }
  return variant_measurement;
}

void write_measurements_or_throw(const VariantMeasurement& variant_measurement,
                                 const char* output_directory, const char* file_base) {
  if (write_measurement_file(variant_measurement, output_directory, file_base).empty()) {
    throw std::runtime_error("cannot write the measurements into " +
                             std::string(output_directory));
  }
}

void publish_profile_advisor_results(const VariantMeasurement& variant_measurement,
                                     const mlx_perf_profile_options& parsed_options) {
  const std::vector<AdvisorFinding> advisor_findings = analyze_measurement_plan(
      variant_measurement.timeline_graph, variant_measurement.gpu_timeline,
      variant_measurement.serial_telemetry, variant_measurement.job_totals,
      variant_measurement.machine_ceilings, variant_measurement.graph_build_passes,
      variant_measurement.unsplit_submission_record);
  publish_last_advisor_findings(
      advisor_findings, &variant_measurement.gpu_timeline, parsed_options.advisor_summary_out,
      parsed_options.advisor_finding_callback, parsed_options.advisor_finding_callback_payload);
}

void profile_to_report(mlx_perf_build_graph_fn build_graph, void* builder_payload,
                       const char* variant_name, const char* report_title,
                       const char* output_directory, const char* report_file_base,
                       const mlx_perf_profile_options* options,
                       mlx_perf_job_summary* summary, const char* entry_point_name) {
  clear_last_advisor_findings();
  require_strings({variant_name, report_title, output_directory, report_file_base},
                  entry_point_name);
  const mlx_perf_profile_options parsed_options = read_c_options(options, entry_point_name);
  require_graph_builder(build_graph, parsed_options.build_graph_for_round, entry_point_name);
  CKernelWorkCallbackBridge callback_bridge;
  const TimelineOptions timeline_options =
      build_profile_timeline_options(parsed_options, callback_bridge, entry_point_name);
  const VariantMeasurement variant_measurement = measure_callback_job(
      build_graph, builder_payload, variant_name, timeline_options,
      parsed_options.build_graph_for_round, parsed_options.forbid_mid_build_eval != 0,
      entry_point_name);
  const ReportInputs report_inputs{
      report_title, variant_measurement.timeline_graph,
      variant_measurement.gpu_timeline, variant_measurement.serial_telemetry,
      variant_measurement.job_totals, variant_measurement.machine_ceilings,
      variant_measurement.graph_build_passes, variant_measurement.unsplit_submission_record};
  const JsonValue measurement_document = build_measurement_document(variant_measurement);
  const std::string embedded_graph_json =
      write_embedded_graph_document(measurement_document, {parsed_options.compact_report != 0});
  const ReportPaths report_paths =
      write_report(report_inputs, embedded_graph_json, output_directory, report_file_base);
  if (!report_paths.is_written) {
    throw std::runtime_error("cannot write the report into " +
                             std::string(output_directory));
  }
  if (write_json_file(measurement_document, output_directory, report_file_base).empty()) {
    throw std::runtime_error("cannot write the measurements into " +
                             std::string(output_directory));
  }
  publish_profile_advisor_results(variant_measurement, parsed_options);
  if (summary != nullptr) {
    fill_summary(variant_measurement, *summary);
  }
}

void profile_to_measurements(mlx_perf_build_graph_fn build_graph, void* builder_payload,
                             const char* variant_name, const char* output_directory,
                             const char* measurements_file_base,
                             const mlx_perf_profile_options* options,
                             mlx_perf_job_summary* summary, const char* entry_point_name) {
  clear_last_advisor_findings();
  require_strings({variant_name, output_directory, measurements_file_base}, entry_point_name);
  const mlx_perf_profile_options parsed_options = read_c_options(options, entry_point_name);
  require_graph_builder(build_graph, parsed_options.build_graph_for_round, entry_point_name);
  CKernelWorkCallbackBridge callback_bridge;
  const TimelineOptions timeline_options =
      build_profile_timeline_options(parsed_options, callback_bridge, entry_point_name);
  const VariantMeasurement variant_measurement = measure_callback_job(
      build_graph, builder_payload, variant_name, timeline_options,
      parsed_options.build_graph_for_round, parsed_options.forbid_mid_build_eval != 0,
      entry_point_name);
  write_measurements_or_throw(variant_measurement, output_directory, measurements_file_base);
  publish_profile_advisor_results(variant_measurement, parsed_options);
  if (summary != nullptr) {
    fill_summary(variant_measurement, *summary);
  }
}

// Variant names become file names (<base>_<name>.html), so an empty name, a
// '/', or two equal names would write files that collide or go astray.
void require_comparable_variants(
    const mlx_perf_variant* baseline, const mlx_perf_variant* candidate,
    mlx_perf_build_graph_for_round_fn baseline_build_for_round,
    mlx_perf_build_graph_for_round_fn candidate_build_for_round,
    const char* entry_point_name) {
  if (baseline == nullptr || candidate == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) + ": null variant");
  }
  const std::pair<const mlx_perf_variant*, mlx_perf_build_graph_for_round_fn> variants[] = {
      {baseline, baseline_build_for_round}, {candidate, candidate_build_for_round}};
  for (const auto& [compared_variant, build_for_round] : variants) {
    require_strings({compared_variant->variant_name}, entry_point_name);
    require_graph_builder(compared_variant->build_graph, build_for_round, entry_point_name);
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
  if (baseline == nullptr || candidate == nullptr) {
    throw std::invalid_argument(std::string(entry_point_name) + ": null variant");
  }
  require_strings({report_title, output_directory, report_file_base}, entry_point_name);
  const mlx_perf_compare_options parsed_options = read_c_options(options, entry_point_name);
  require_comparable_variants(baseline, candidate, parsed_options.baseline_build_graph_for_round,
                              parsed_options.candidate_build_graph_for_round, entry_point_name);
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
  if (parsed_options.forbid_mid_build_eval != 0) {
    verify_no_mid_build_evaluation(baseline_discovery.build_passes(), entry_point_name);
    verify_no_mid_build_evaluation(candidate_discovery.build_passes(), entry_point_name);
  }
  PairedMeasurement paired_measurement =
      measure_pair({baseline->variant_name, baseline_factory},
                   {candidate->variant_name, candidate_factory}, stream_index_to_stream,
                   pair_options);
  prepend_build_passes(baseline_discovery, paired_measurement.baseline);
  prepend_build_passes(candidate_discovery, paired_measurement.candidate);
  if (parsed_options.forbid_mid_build_eval != 0) {
    verify_no_mid_build_evaluation(paired_measurement.baseline.graph_build_passes,
                                   entry_point_name);
    verify_no_mid_build_evaluation(paired_measurement.candidate.graph_build_passes,
                                   entry_point_name);
  }
  if (!write_report_bundle({report_title, output_directory, report_file_base,
                            parsed_options.compact_report != 0},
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

extern "C" int mlx_perf_last_advisor_summary(mlx_perf_advisor_summary* summary_out) {
  clear_last_c_api_error();
  try {
    if (summary_out == nullptr) {
      throw std::invalid_argument("mlx_perf_last_advisor_summary: null summary_out");
    }
    fill_last_advisor_summary(*summary_out);
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_last_advisor_finding(size_t finding_index,
                                             mlx_perf_advisor_finding* finding_out) {
  clear_last_c_api_error();
  try {
    if (finding_out == nullptr) {
      throw std::invalid_argument("mlx_perf_last_advisor_finding: null finding_out");
    }
    fill_last_advisor_finding(finding_index, *finding_out);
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

extern "C" int mlx_perf_doctor(const char* extra_search_path,
                               mlx_perf_doctor_summary* summary_out,
                               char* report_buffer,
                               size_t report_buffer_size) {
  clear_last_c_api_error();
  try {
    std::vector<std::string> search_paths = default_mlx_prefix_search_paths();
    if (extra_search_path != nullptr && extra_search_path[0] != '\0') {
      search_paths.emplace_back(extra_search_path);
    }
    const DoctorReport doctor_report =
        run_mlx_prefix_doctor(search_paths, default_tested_mlx_versions());
    if (summary_out != nullptr) {
      mlx_perf_doctor_summary summary{};
      summary.candidate_count = static_cast<int>(doctor_report.candidates.size());
      for (const MlxPrefixCandidate& candidate : doctor_report.candidates) {
        if (candidate.is_ready()) {
          ++summary.ready_candidate_count;
          if (candidate.is_tested_release) {
            ++summary.tested_candidate_count;
          }
        }
      }
      summary.has_recommended_prefix = doctor_report.recommended_prefix.empty() ? 0 : 1;
      *summary_out = summary;
    }
    const std::string formatted = format_doctor_report(doctor_report);
    if (report_buffer != nullptr && report_buffer_size > 0) {
      const std::size_t copy_length = std::min(formatted.size(), report_buffer_size - 1);
      std::memcpy(report_buffer, formatted.data(), copy_length);
      report_buffer[copy_length] = '\0';
    } else if (report_buffer == nullptr) {
      print_progress_line("%s", formatted.c_str());
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_profile_exported_function_to_report(
    const char* mlxfn_path,
    const char* inputs_safetensors_path,
    const char* variant_name,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    int compact_report,
    mlx_perf_job_summary* summary) {
  clear_last_c_api_error();
  try {
    clear_last_advisor_findings();
    require_strings({mlxfn_path, variant_name, report_title, output_directory, report_file_base},
                    "mlx_perf_profile_exported_function_to_report");
    const std::string inputs_path =
        inputs_safetensors_path != nullptr ? std::string(inputs_safetensors_path) : std::string();
    const VariantMeasurement variant_measurement = profile_exported_function_to_report(
        mlxfn_path, inputs_path, variant_name, report_title, output_directory, report_file_base,
        compact_report != 0);
    publish_profile_advisor_results(variant_measurement, mlx_perf_profile_options{});
    if (summary != nullptr) {
      fill_summary(variant_measurement, *summary);
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" int mlx_perf_compare_exported_functions_to_report(
    const char* baseline_name,
    const char* baseline_mlxfn_path,
    const char* baseline_inputs_safetensors_path,
    const char* candidate_name,
    const char* candidate_mlxfn_path,
    const char* candidate_inputs_safetensors_path,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    int allow_different_outputs,
    int compact_report,
    mlx_perf_comparison_summary* summary) {
  clear_last_c_api_error();
  try {
    require_strings({baseline_name, baseline_mlxfn_path, candidate_name, candidate_mlxfn_path,
                     report_title, output_directory, report_file_base},
                    "mlx_perf_compare_exported_functions_to_report");
    const std::string baseline_inputs =
        baseline_inputs_safetensors_path != nullptr
            ? std::string(baseline_inputs_safetensors_path)
            : std::string();
    const std::string candidate_inputs =
        candidate_inputs_safetensors_path != nullptr
            ? std::string(candidate_inputs_safetensors_path)
            : std::string();
    const PairedMeasurement paired_measurement = compare_exported_functions_to_report(
        baseline_name, baseline_mlxfn_path, baseline_inputs, candidate_name, candidate_mlxfn_path,
        candidate_inputs, report_title, output_directory, report_file_base,
        allow_different_outputs != 0, compact_report != 0);
    if (summary != nullptr) {
      fill_comparison_summary(paired_measurement, *summary);
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

extern "C" const char* mlx_perf_version(void) { return MLX_PERF_VERSION_STRING; }

extern "C" const char* mlx_perf_last_error(void) { return last_c_api_error(); }
