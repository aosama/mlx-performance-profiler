#include "exported_function_job.h"

#include "embedded_graph_document.h"
#include "graph_build_timer.h"
#include "graph_model.h"
#include "measurement_document.h"
#include "measurement_file.h"
#include "report_bundle.h"
#include "report_writer.h"
#include "text_format.h"

#include "mlx/io.h"
#include "mlx/transforms.h"

#include <charconv>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_perf {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view POSITIONAL_ARG_PREFIX = "arg_";
constexpr std::string_view KEYWORD_ARG_PREFIX = "kw_";

bool parse_non_negative_index(std::string_view text, std::size_t& parsed_index) {
  if (text.empty()) {
    return false;
  }
  std::size_t value = 0;
  const auto conversion = std::from_chars(text.data(), text.data() + text.size(), value);
  if (conversion.ec != std::errc{} || conversion.ptr != text.data() + text.size()) {
    return false;
  }
  parsed_index = value;
  return true;
}

void materialize_inputs(ExportedFunctionInputs& function_inputs) {
  std::vector<mlx::core::array> arrays_to_eval;
  arrays_to_eval.reserve(function_inputs.positional_args.size() +
                         function_inputs.keyword_args.size());
  for (const mlx::core::array& positional_array : function_inputs.positional_args) {
    arrays_to_eval.push_back(positional_array);
  }
  for (const auto& [keyword_name, keyword_array] : function_inputs.keyword_args) {
    arrays_to_eval.push_back(keyword_array);
  }
  if (!arrays_to_eval.empty()) {
    mlx::core::eval(arrays_to_eval);
  }
}

void discover_factory_streams(
    TimedGraphFactory& discovery_factory,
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

} // namespace

ExportedFunctionInputs load_exported_function_inputs(const std::string& safetensors_path) {
  ExportedFunctionInputs loaded_inputs;
  if (safetensors_path.empty()) {
    return loaded_inputs;
  }
  if (!fs::exists(safetensors_path)) {
    throw std::runtime_error("exported function inputs file does not exist: " + safetensors_path);
  }
  auto [tensor_map, metadata] = mlx::core::load_safetensors(safetensors_path);
  std::map<std::size_t, mlx::core::array> indexed_positional_args;
  for (const auto& [tensor_key, tensor_value] : tensor_map) {
    if (tensor_key.rfind(POSITIONAL_ARG_PREFIX, 0) == 0) {
      std::size_t arg_index = 0;
      if (!parse_non_negative_index(
              std::string_view(tensor_key).substr(POSITIONAL_ARG_PREFIX.size()), arg_index)) {
        throw std::invalid_argument("invalid positional input key in safetensors: " + tensor_key);
      }
      indexed_positional_args.emplace(arg_index, tensor_value);
    } else if (tensor_key.rfind(KEYWORD_ARG_PREFIX, 0) == 0 &&
               tensor_key.size() > KEYWORD_ARG_PREFIX.size()) {
      loaded_inputs.keyword_args.emplace(tensor_key.substr(KEYWORD_ARG_PREFIX.size()),
                                         tensor_value);
    } else {
      throw std::invalid_argument(
          "unrecognized input key in safetensors (expected arg_<index> or kw_<name>): " +
          tensor_key);
    }
  }
  loaded_inputs.positional_args.reserve(indexed_positional_args.size());
  for (std::size_t expected_index = 0; expected_index < indexed_positional_args.size();
       ++expected_index) {
    const auto found = indexed_positional_args.find(expected_index);
    if (found == indexed_positional_args.end()) {
      throw std::invalid_argument("missing positional input key arg_" +
                                  std::to_string(expected_index) + " in " + safetensors_path);
    }
    loaded_inputs.positional_args.push_back(found->second);
  }
  materialize_inputs(loaded_inputs);
  return loaded_inputs;
}

ExportedFunctionGraphFactory::ExportedFunctionGraphFactory(
    const std::string& mlxfn_path, const std::string& inputs_safetensors_path)
    : imported_function_(fs::exists(mlxfn_path)
                             ? mlx::core::import_function(mlxfn_path)
                             : throw std::runtime_error("exported function file does not exist: " +
                                                        mlxfn_path)),
      stored_inputs_(load_exported_function_inputs(inputs_safetensors_path)) {}

std::vector<mlx::core::array> ExportedFunctionGraphFactory::build_fresh_graph() const {
  if (stored_inputs_.keyword_args.empty()) {
    return imported_function_(stored_inputs_.positional_args);
  }
  return imported_function_(stored_inputs_.positional_args, stored_inputs_.keyword_args);
}

VariantMeasurement profile_exported_function_to_report(
    const std::string& mlxfn_path, const std::string& inputs_safetensors_path,
    const std::string& variant_name, const std::string& report_title,
    const std::string& output_directory, const std::string& report_file_base,
    bool is_compact_report) {
  const ExportedFunctionGraphFactory function_factory(mlxfn_path, inputs_safetensors_path);
  TimedGraphFactory discovery_factory(function_factory);
  std::unordered_map<int, mlx::core::Stream> stream_index_to_stream;
  discover_factory_streams(discovery_factory, stream_index_to_stream);

  VariantMeasurement variant_measurement =
      measure_variant(variant_name, function_factory, stream_index_to_stream);
  prepend_build_passes(discovery_factory, variant_measurement);

  const ReportInputs report_inputs{
      report_title, variant_measurement.timeline_graph, variant_measurement.gpu_timeline,
      variant_measurement.serial_telemetry, variant_measurement.job_totals,
      variant_measurement.machine_ceilings, variant_measurement.graph_build_passes,
      variant_measurement.unsplit_submission_record};
  const JsonValue measurement_document = build_measurement_document(variant_measurement);
  const std::string embedded_graph_json =
      write_embedded_graph_document(measurement_document, {is_compact_report});
  const ReportPaths report_paths =
      write_report(report_inputs, embedded_graph_json, output_directory, report_file_base);
  if (!report_paths.is_written) {
    throw std::runtime_error("cannot write the report into " + output_directory);
  }
  if (write_json_file(measurement_document, output_directory, report_file_base).empty()) {
    throw std::runtime_error("cannot write the measurements into " + output_directory);
  }
  return variant_measurement;
}

PairedMeasurement compare_exported_functions_to_report(
    const std::string& baseline_name, const std::string& baseline_mlxfn_path,
    const std::string& baseline_inputs_path, const std::string& candidate_name,
    const std::string& candidate_mlxfn_path, const std::string& candidate_inputs_path,
    const std::string& report_title, const std::string& output_directory,
    const std::string& report_file_base, bool allow_different_outputs, bool is_compact_report) {
  if (baseline_name.empty() || baseline_name.find('/') != std::string::npos ||
      candidate_name.empty() || candidate_name.find('/') != std::string::npos) {
    throw std::invalid_argument("variant names must be non-empty without '/'");
  }
  if (are_equal_ignoring_case(baseline_name, candidate_name)) {
    throw std::invalid_argument("both variants are named \"" + baseline_name +
                                "\" (ignoring case)");
  }
  const ExportedFunctionGraphFactory baseline_factory(baseline_mlxfn_path, baseline_inputs_path);
  const ExportedFunctionGraphFactory candidate_factory(candidate_mlxfn_path, candidate_inputs_path);
  TimedGraphFactory baseline_discovery(baseline_factory);
  TimedGraphFactory candidate_discovery(candidate_factory);
  std::unordered_map<int, mlx::core::Stream> stream_index_to_stream;
  discover_factory_streams(baseline_discovery, stream_index_to_stream);
  discover_factory_streams(candidate_discovery, stream_index_to_stream);

  PairOptions pair_options;
  pair_options.comparison_kind =
      allow_different_outputs ? ComparisonKind::different_work : ComparisonKind::same_work;
  PairedMeasurement paired_measurement = measure_pair(
      ComparedJob{baseline_name, baseline_factory}, ComparedJob{candidate_name, candidate_factory},
      stream_index_to_stream, pair_options);
  prepend_build_passes(baseline_discovery, paired_measurement.baseline);
  prepend_build_passes(candidate_discovery, paired_measurement.candidate);
  if (!write_report_bundle({report_title, output_directory, report_file_base, is_compact_report},
                           paired_measurement)) {
    throw std::runtime_error("cannot write the comparison into " + output_directory);
  }
  return paired_measurement;
}

} // namespace mlx_perf
