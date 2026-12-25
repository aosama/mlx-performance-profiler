// C API entry points for Wave 4 analyzers: profile diff (#74), multi-row
// scaling audit (#79), speculative decoding plan simulator (#77), automated
// crossover finder (#84), and interleaved kernel variant sweeper (#87).

#include "mlx_perf/mlx_perf_c_api.h"

#include "c_api_graph_bridge.h"
#include "c_api_support.h"
#include "crossover_finder.h"
#include "graph_model.h"
#include "json_writer.h"
#include "kernel_variant_sweep.h"
#include "mlx_c_interop.h"
#include "multi_row_scaling_audit.h"
#include "paired_measurement.h"
#include "profile_diff.h"
#include "profile_diff_record.h"
#include "regime_map_2d.h"
#include "report_multi_row_audit_section.h"
#include "report_profile_diff_page.h"
#include "report_regime_map_page.h"
#include "report_speculative_plan_section.h"
#include "report_writer.h"
#include "speculative_plan_record.h"
#include "speculative_plan_simulator.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace mlx_perf;

class ParameterizedCallbackFactory final : public GraphFactory {
 public:
  ParameterizedCallbackFactory(mlx_perf_build_graph_for_param_fn builder,
                               double parameter_value,
                               void* payload)
      : builder_(builder), parameter_value_(parameter_value), payload_(payload) {}

  std::vector<mlx::core::array> build_fresh_graph() const override {
    mlx_vector_array handle = mlx_vector_array_new();
    const int status = builder_(handle, parameter_value_, payload_);
    if (status != 0) {
      mlx_vector_array_free(handle);
      throw std::runtime_error("parameterized graph builder returned non-zero status");
    }
    std::vector<mlx::core::array> arrays = read_mlx_c_vector(handle);
    mlx_vector_array_free(handle);
    return arrays;
  }

 private:
  mlx_perf_build_graph_for_param_fn builder_;
  double parameter_value_;
  void* payload_;
};

int map_diff_verdict(ProfileDiffVerdict verdict) {
  switch (verdict) {
    case ProfileDiffVerdict::faster: return -1;
    case ProfileDiffVerdict::regressed: return 1;
    case ProfileDiffVerdict::unchanged: break;
  }
  return 0;
}

int map_crossover_status(CrossoverStatus status) {
  switch (status) {
    case CrossoverStatus::found: return 0;
    case CrossoverStatus::candidate_always_faster: return 1;
    case CrossoverStatus::candidate_always_slower: return 2;
    case CrossoverStatus::inconclusive_endpoints: break;
  }
  return 3;
}

} // namespace

extern "C" {

int mlx_perf_diff_measurement_files(const char* baseline_json_path,
                                    const char* candidate_json_path,
                                    const char* report_title,
                                    const char* output_directory,
                                    const char* report_file_base,
                                    double relative_threshold,
                                    double absolute_threshold_us,
                                    mlx_perf_profile_diff_summary* summary_out) {
  try {
    clear_last_c_api_error();
    require_strings({baseline_json_path, candidate_json_path, output_directory, report_file_base},
                    "mlx_perf_diff_measurement_files");
    ProfileDiffThresholds thresholds;
    if (relative_threshold > 0.0) {
      thresholds.relative_change_threshold = relative_threshold;
    }
    if (absolute_threshold_us > 0.0) {
      thresholds.absolute_microseconds_threshold = absolute_threshold_us;
    }
    const ProfileDiffResult diff_result =
        diff_measurement_files(baseline_json_path, candidate_json_path, thresholds);
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : "Profile Diff Report";
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    if (!write_text_file(base_path + ".json", write_json(build_profile_diff_record(diff_result))) ||
        !write_text_file(base_path + ".html", build_profile_diff_report_document(diff_result, title)) ||
        !write_text_file(base_path + ".md", build_profile_diff_markdown(diff_result))) {
      throw std::runtime_error("mlx_perf_diff_measurement_files: failed to write report files");
    }
    if (summary_out != nullptr) {
      summary_out->overall_verdict = map_diff_verdict(diff_result.overall_verdict);
      summary_out->job_wall_delta_us = diff_result.job_wall_microseconds.delta_value;
      summary_out->gpu_execution_delta_us = diff_result.gpu_execution_microseconds.delta_value;
      summary_out->executed_node_count_delta = diff_result.executed_node_count_delta;
      summary_out->regressed_group_count = static_cast<int>(diff_result.regressed_groups.size());
      summary_out->improved_group_count = static_cast<int>(diff_result.improved_groups.size());
      summary_out->resolved_finding_count = static_cast<int>(diff_result.resolved_findings.size());
      summary_out->new_finding_count = static_cast<int>(diff_result.new_findings.size());
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

int mlx_perf_audit_multi_row_scaling(const char* base_json_path,
                                     const char* wide_json_path,
                                     int base_row_count,
                                     int wide_row_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     mlx_perf_multi_row_audit_summary* summary_out) {
  try {
    clear_last_c_api_error();
    require_strings({base_json_path, wide_json_path, output_directory, report_file_base},
                    "mlx_perf_audit_multi_row_scaling");
    MultiRowAuditOptions options;
    options.base_row_count = base_row_count;
    options.wide_row_count = wide_row_count;
    const MultiRowScalingAuditResult audit = audit_multi_row_scaling_documents(
        parse_json_file(base_json_path), parse_json_file(wide_json_path), options);
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : "Multi-Row Scaling Audit";
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    if (!write_text_file(base_path + ".json", write_json(build_multi_row_audit_record(audit))) ||
        !write_text_file(base_path + ".html", build_multi_row_audit_report_document(audit, title))) {
      throw std::runtime_error("mlx_perf_audit_multi_row_scaling: failed to write report files");
    }
    if (summary_out != nullptr) {
      summary_out->base_executed_node_count = audit.base_executed_node_count;
      summary_out->wide_executed_node_count = audit.wide_executed_node_count;
      summary_out->vanished_custom_kernel_count =
          static_cast<int>(audit.vanished_custom_kernels.size());
      summary_out->finding_count = static_cast<int>(audit.findings.size());
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

int mlx_perf_simulate_speculative_plan_to_report(
    const mlx_perf_speculative_plan_input* input,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    mlx_perf_speculative_plan_summary* summary_out) {
  try {
    clear_last_c_api_error();
    if (input == nullptr) {
      throw std::invalid_argument("mlx_perf_simulate_speculative_plan_to_report: input is null");
    }
    require_strings({output_directory, report_file_base},
                    "mlx_perf_simulate_speculative_plan_to_report");
    SpeculativeCostModelInput model_input;
    model_input.plain_decode_1_microseconds = input->plain_decode_1_us;
    if (input->verify_latency_by_rows_us != nullptr && input->verify_latency_count > 0) {
      model_input.verify_latency_by_rows_microseconds.assign(
          input->verify_latency_by_rows_us,
          input->verify_latency_by_rows_us + input->verify_latency_count);
    }
    model_input.draft_step_microseconds = input->draft_step_us;
    model_input.kept_row_sync_microseconds = input->kept_row_sync_us;
    if (input->conditional_acceptance_probs != nullptr && input->conditional_acceptance_count > 0) {
      model_input.conditional_acceptance_probs.assign(
          input->conditional_acceptance_probs,
          input->conditional_acceptance_probs + input->conditional_acceptance_count);
    }
    model_input.uniform_acceptance_probability = input->uniform_acceptance_probability;

    const SpeculativePlanResult plan_result = simulate_speculative_plan(model_input);
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : "Speculative Decoding Plan";
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    if (!write_text_file(base_path + ".json", write_json(build_speculative_plan_record(plan_result))) ||
        !write_text_file(base_path + ".html",
                         build_speculative_plan_report_document(plan_result, title))) {
      throw std::runtime_error("mlx_perf_simulate_speculative_plan_to_report: failed to write files");
    }
    if (summary_out != nullptr) {
      summary_out->optimal_depth = plan_result.optimal_depth;
      summary_out->recommended_verify_width_cap = plan_result.recommended_verify_width_cap;
      summary_out->should_auto_park = plan_result.should_auto_park ? 1 : 0;
      summary_out->plain_decode_tokens_per_second = plan_result.plain_decode_tokens_per_second;
      summary_out->optimal_tokens_per_second = plan_result.optimal_tokens_per_second;
      summary_out->speedup_vs_plain_decode = plan_result.speedup_vs_plain_decode;
      summary_out->break_even_acceptance_probability =
          plan_result.break_even_acceptance_probability;
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

int mlx_perf_find_crossover_to_report(const char* parameter_name,
                                      double range_low,
                                      double range_high,
                                      double min_step,
                                      mlx_perf_build_graph_for_param_fn baseline_builder,
                                      void* baseline_payload,
                                      mlx_perf_build_graph_for_param_fn candidate_builder,
                                      void* candidate_payload,
                                      const char* report_title,
                                      const char* output_directory,
                                      const char* report_file_base,
                                      mlx_perf_crossover_summary* summary_out) {
  try {
    clear_last_c_api_error();
    require_strings({parameter_name, output_directory, report_file_base},
                    "mlx_perf_find_crossover_to_report");
    if (baseline_builder == nullptr || candidate_builder == nullptr) {
      throw std::invalid_argument("mlx_perf_find_crossover_to_report: builder callbacks required");
    }
    CrossoverOptions options;
    options.min_step = min_step;
    const CrossoverResult crossover = find_crossover_with_probe(
        range_low, range_high,
        [&](double param_value) -> CrossoverProbePoint {
          ParameterizedCallbackFactory base_factory(baseline_builder, param_value, baseline_payload);
          ParameterizedCallbackFactory cand_factory(candidate_builder, param_value, candidate_payload);
          std::unordered_map<int, mlx::core::Stream> streams;
          for (const auto& [stream_index, stream] :
               collect_streams(capture_graph(base_factory.build_fresh_graph()))) {
            streams.emplace(stream_index, stream);
          }
          for (const auto& [stream_index, stream] :
               collect_streams(capture_graph(cand_factory.build_fresh_graph()))) {
            streams.emplace(stream_index, stream);
          }
          const PairedMeasurement paired = measure_pair(
              {"baseline", base_factory}, {"candidate", cand_factory}, streams);
          const PairComparisons cmp = compare_pair(paired);
          return CrossoverProbePoint{
              param_value, cmp.gpu_span.baseline.median, cmp.gpu_span.candidate.median,
              cmp.gpu_span.verdict};
        },
        options);
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : "Crossover Search Report";
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    if (!write_text_file(base_path + ".json",
                         write_json(build_crossover_record(crossover, parameter_name))) ||
        !write_text_file(base_path + ".html",
                         build_crossover_report_document(crossover, title, parameter_name))) {
      throw std::runtime_error("mlx_perf_find_crossover_to_report: failed to write report files");
    }
    if (summary_out != nullptr) {
      summary_out->status = map_crossover_status(crossover.status);
      summary_out->probe_count = static_cast<int>(crossover.probes.size());
      summary_out->last_baseline_win = crossover.last_baseline_win;
      summary_out->first_candidate_win = crossover.first_candidate_win;
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

int mlx_perf_sweep_kernel_variants_to_report(
    const mlx_perf_variant* baseline,
    const mlx_perf_variant* candidates,
    size_t candidate_count,
    int round_count,
    double max_allowed_output_difference,
    const char* report_title,
    const char* output_directory,
    const char* report_file_base,
    mlx_perf_kernel_variant_sweep_summary* summary_out) {
  try {
    clear_last_c_api_error();
    require_strings({output_directory, report_file_base}, "mlx_perf_sweep_kernel_variants_to_report");
    if (baseline == nullptr || candidates == nullptr || candidate_count == 0) {
      throw std::invalid_argument("mlx_perf_sweep_kernel_variants_to_report: baseline and candidates required");
    }
    require_strings({baseline->variant_name}, "mlx_perf_sweep_kernel_variants_to_report");
    require_graph_builder(baseline->build_graph, nullptr, "mlx_perf_sweep_kernel_variants_to_report");

    CallbackGraphFactory base_factory(baseline->build_graph, baseline->builder_payload);
    std::unordered_map<int, mlx::core::Stream> streams;
    for (const auto& [stream_index, stream] :
         collect_streams(capture_graph(base_factory.build_fresh_graph()))) {
      streams.emplace(stream_index, stream);
    }
    std::vector<std::unique_ptr<CallbackGraphFactory>> cand_factories;
    std::vector<SweepPointJob> cand_jobs;
    for (std::size_t candidate_index = 0; candidate_index < candidate_count; ++candidate_index) {
      require_strings({candidates[candidate_index].variant_name},
                      "mlx_perf_sweep_kernel_variants_to_report");
      require_graph_builder(candidates[candidate_index].build_graph, nullptr,
                            "mlx_perf_sweep_kernel_variants_to_report");
      cand_factories.push_back(std::make_unique<CallbackGraphFactory>(
          candidates[candidate_index].build_graph, candidates[candidate_index].builder_payload));
      cand_jobs.push_back({candidates[candidate_index].variant_name, *cand_factories.back()});
      for (const auto& [stream_index, stream] :
           collect_streams(capture_graph(cand_factories.back()->build_fresh_graph()))) {
        streams.emplace(stream_index, stream);
      }
    }
    KernelVariantSweepOptions options;
    if (round_count > 0) {
      options.round_count = round_count;
    }
    if (max_allowed_output_difference > 0.0) {
      options.max_allowed_output_difference = max_allowed_output_difference;
    }
    const KernelVariantSweepResult sweep = sweep_kernel_variants(
        {baseline->variant_name, base_factory}, cand_jobs, streams, options);
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : "Kernel Variant Sweep";
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    if (!write_text_file(base_path + ".json",
                         write_json(build_kernel_variant_sweep_record(sweep))) ||
        !write_text_file(base_path + ".html",
                         build_kernel_variant_sweep_report_document(sweep, title))) {
      throw std::runtime_error("mlx_perf_sweep_kernel_variants_to_report: failed to write files");
    }
    if (summary_out != nullptr) {
      int winning_input_index = 0;
      if (!sweep.ranked_variants.empty() && !sweep.ranked_variants.front().is_baseline) {
        for (std::size_t candidate_index = 0; candidate_index < candidate_count; ++candidate_index) {
          if (sweep.winning_variant_name == candidates[candidate_index].variant_name) {
            winning_input_index = static_cast<int>(candidate_index + 1);
            break;
          }
        }
      }
      summary_out->variant_count = static_cast<int>(sweep.ranked_variants.size());
      summary_out->winning_index = winning_input_index;
      summary_out->best_speedup_vs_baseline = sweep.best_speedup_vs_baseline;
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

int mlx_perf_map_2d_regime_to_report(const char* x_parameter_name,
                                     const double* x_values,
                                     size_t x_count,
                                     const char* y_parameter_name,
                                     const double* y_values,
                                     size_t y_count,
                                     const mlx_perf_2d_variant* variants,
                                     size_t variant_count,
                                     const char* report_title,
                                     const char* output_directory,
                                     const char* report_file_base,
                                     const mlx_perf_regime_map_options* options,
                                     mlx_perf_regime_map_summary* summary_out) {
  constexpr const char* ENTRY_NAME = "mlx_perf_map_2d_regime_to_report";
  try {
    clear_last_c_api_error();
    require_strings({x_parameter_name, y_parameter_name, output_directory, report_file_base},
                    ENTRY_NAME);
    if (x_values == nullptr || x_count == 0 || y_values == nullptr || y_count == 0 ||
        variants == nullptr) {
      throw std::invalid_argument(std::string(ENTRY_NAME) + ": null argument");
    }
    if (variant_count < 2) {
      throw std::invalid_argument(std::string(ENTRY_NAME) + ": at least 2 variants are required");
    }
    RegimeMapOptions map_options;
    if (options != nullptr) {
      if (options->struct_size < sizeof(size_t) ||
          options->struct_size > sizeof(mlx_perf_regime_map_options)) {
        throw std::invalid_argument(std::string(ENTRY_NAME) + ": invalid options struct_size");
      }
      if (options->round_count < 0 || options->screening_round_count < 0) {
        throw std::invalid_argument(std::string(ENTRY_NAME) + ": round_count must not be negative");
      }
      if (options->round_count > 0) {
        map_options.round_count = options->round_count;
      }
      if (options->screening_round_count > 0) {
        map_options.screening_round_count = options->screening_round_count;
      }
      map_options.adaptive_sampling = (options->disable_adaptive_sampling == 0);
      map_options.allow_different_outputs = (options->allow_different_outputs != 0);
      if (options->max_allowed_output_difference > 0.0) {
        map_options.max_allowed_output_difference = options->max_allowed_output_difference;
      }
    }

    std::vector<Regime2DVariantBuilder> cpp_variants;
    cpp_variants.reserve(variant_count);
    for (std::size_t idx = 0; idx < variant_count; ++idx) {
      require_strings({variants[idx].variant_name}, ENTRY_NAME);
      if (variants[idx].build_graph == nullptr) {
        throw std::invalid_argument(std::string(ENTRY_NAME) + ": null argument");
      }
      const mlx_perf_2d_variant c_variant = variants[idx];
      cpp_variants.push_back(Regime2DVariantBuilder{
          c_variant.variant_name,
          [c_variant](double x_val, double y_val) -> std::vector<mlx::core::array> {
            mlx_vector_array handle = mlx_vector_array_new();
            const int status = c_variant.build_graph(handle, x_val, y_val, c_variant.builder_payload);
            if (status != 0) {
              mlx_vector_array_free(handle);
              throw std::runtime_error("build_graph callback returned " + std::to_string(status));
            }
            std::vector<mlx::core::array> outputs = read_mlx_c_vector(handle);
            mlx_vector_array_free(handle);
            if (outputs.empty()) {
              throw std::runtime_error("build_graph callback produced no outputs");
            }
            return outputs;
          }});
    }

    const RegimeMapResult regime_map = map_2d_regime(
        x_parameter_name, std::vector<double>(x_values, x_values + x_count),
        y_parameter_name, std::vector<double>(y_values, y_values + y_count),
        cpp_variants, map_options);
    const std::string title =
        (report_title != nullptr && report_title[0] != '\0') ? std::string(report_title)
                                                             : "2D Regime Map";
    const std::string base_path = std::string(output_directory) + "/" + report_file_base;
    if (!write_text_file(base_path + ".json", write_json(build_regime_map_record(regime_map))) ||
        !write_text_file(base_path + ".html", build_regime_map_report_document(regime_map, title))) {
      throw std::runtime_error("cannot write the report into " + std::string(output_directory));
    }
    if (summary_out != nullptr) {
      summary_out->variant_count = static_cast<int>(regime_map.variant_names.size());
      summary_out->total_cell_count = regime_map.total_cell_count;
      summary_out->evaluated_cell_count = regime_map.evaluated_cell_count;
      summary_out->frontier_cell_count = regime_map.frontier_cell_count;
      summary_out->interpolated_cell_count = regime_map.interpolated_cell_count;
      summary_out->dispatch_rule_count = static_cast<int>(regime_map.dispatch_rules.size());
    }
    return 0;
  } catch (...) {
    return record_failure_in_flight();
  }
}

} // extern "C"
