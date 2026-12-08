#include "comparison_record.h"

#include "dispatch_occupancy.h"
#include "measurement_document.h"
#include "run_memory_record.h"

#include <algorithm>
#include <string>
#include <vector>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;
using Array = JsonValue::Array;


JsonValue sample_record(const SampleSummary& sample_summary,
                        const std::vector<double>& samples) {
  Array sample_values;
  for (const double sample_value : samples) {
    sample_values.push_back(json_number(sample_value));
  }
  return JsonValue(Object{{"median", json_number(sample_summary.median)},
                          {"min", json_number(sample_summary.minimum)},
                          {"max", json_number(sample_summary.maximum)},
                          {"lower_quartile", json_number(sample_summary.lower_quartile)},
                          {"upper_quartile", json_number(sample_summary.upper_quartile)},
                          {"samples", JsonValue(std::move(sample_values))}});
}

JsonValue variant_reference(const VariantMeasurement& variant_measurement,
                            const std::string& measurement_file) {
  return JsonValue(Object{{"variant_name", json_text(variant_measurement.variant_name)},
                          {"measurement_file", json_text(measurement_file)}});
}

} // namespace

JsonValue build_metric_record(const PairedComparison& paired_comparison,
                              const std::vector<double>& baseline_samples,
                              const std::vector<double>& candidate_samples,
                              const std::string& unit_suffix) {
  return JsonValue(Object{
      {"baseline", sample_record(paired_comparison.baseline, baseline_samples)},
      {"candidate", sample_record(paired_comparison.candidate, candidate_samples)},
      {"round_difference" + unit_suffix, JsonValue(Object{
          {"median", json_number(paired_comparison.round_difference.median)},
          {"min", json_number(paired_comparison.round_difference.minimum)},
          {"max", json_number(paired_comparison.round_difference.maximum)}})},
      {"difference_interval" + unit_suffix, JsonValue(Object{
          {"low", json_number(paired_comparison.difference_interval_low)},
          {"high", json_number(paired_comparison.difference_interval_high)},
          {"coverage", json_number(paired_comparison.difference_interval_coverage)}})},
      {"sign_test_p_value", json_number(paired_comparison.sign_test_p_value)},
      {"median_difference" + unit_suffix, json_number(paired_comparison.median_difference)},
      {"relative_difference", json_number(paired_comparison.relative_difference)},
      {"verdict", json_text(std::string(comparison_verdict_name(paired_comparison.verdict)))},
      {"rounds_candidate_faster", json_number(paired_comparison.rounds_candidate_faster)},
      {"round_count", json_number(paired_comparison.round_count)}});
}

namespace {

// null when the rounds carry no memory figures (a pair built before #46).
JsonValue build_memory_comparison_record(const PairComparisons& pair_comparisons,
                                         const VariantRounds& baseline_rounds,
                                         const VariantRounds& candidate_rounds) {
  if (pair_comparisons.peak_mlx_active_added.round_count == 0) {
    return JsonValue();
  }
  return JsonValue(Object{
      {"metrics", JsonValue(Object{
          {"peak_mlx_active_added_bytes",
           build_metric_record(
               pair_comparisons.peak_mlx_active_added,
               collect_run_bytes(baseline_rounds.memory_figures, &RunMemoryFigures::peak_mlx_active_added_bytes),
               collect_run_bytes(candidate_rounds.memory_figures, &RunMemoryFigures::peak_mlx_active_added_bytes),
               "_bytes")},
          {"mlx_held_change_bytes",
           build_metric_record(
               pair_comparisons.mlx_held_change,
               collect_run_bytes(baseline_rounds.memory_figures, &RunMemoryFigures::mlx_held_change_bytes),
               collect_run_bytes(candidate_rounds.memory_figures, &RunMemoryFigures::mlx_held_change_bytes),
               "_bytes")},
          {"system_wired_at_end_bytes",
           build_metric_record(
               pair_comparisons.system_wired_at_end,
               collect_run_bytes(baseline_rounds.memory_figures, &RunMemoryFigures::system_wired_at_end_bytes),
               collect_run_bytes(candidate_rounds.memory_figures, &RunMemoryFigures::system_wired_at_end_bytes),
               "_bytes")}})},
      {"baseline", build_rounds_memory_record(baseline_rounds.memory_figures)},
      {"candidate", build_rounds_memory_record(candidate_rounds.memory_figures)}});
}

JsonValue build_output_agreement_record(const PairedMeasurement& paired_measurement) {
  if (paired_measurement.comparison_kind == ComparisonKind::different_work) {
    return JsonValue();
  }
  return JsonValue(Object{
      {"output_count", json_number(paired_measurement.output_agreement.output_count)},
      {"max_absolute_difference",
       json_number(paired_measurement.output_agreement.max_absolute_difference)}});
}

struct VariantOccupancySummary {
  std::uint64_t total_bytes_read = 0;
  std::uint64_t total_threadgroups = 0;
  std::uint64_t peak_threadgroup_memory_bytes = 0;
  std::uint64_t lowest_max_threads_per_threadgroup = 0;
  double lowest_gpu_core_coverage = -1.0;
};

VariantOccupancySummary summarize_variant_occupancy(const VariantMeasurement& variant) {
  VariantOccupancySummary summary;
  for (const std::size_t node_index : variant.timeline_graph.topological) {
    summary.total_bytes_read += variant.timeline_graph.nodes[node_index].work.bytes_read;
  }
  const int gpu_core_count = variant.serial_telemetry.gpu_device_facts.gpu_core_count;
  for (const NodeTelemetry& attributed_node : variant.serial_telemetry.attributed_nodes) {
    for (const KernelDispatch& dispatch : attributed_node.kernel_dispatches) {
      const std::uint64_t threadgroups = count_threadgroups(dispatch);
      summary.total_threadgroups += threadgroups;
      summary.peak_threadgroup_memory_bytes =
          std::max(summary.peak_threadgroup_memory_bytes, dispatch.threadgroup_memory_bytes);
      if (dispatch.max_threads_per_threadgroup > 0 &&
          (summary.lowest_max_threads_per_threadgroup == 0 ||
           dispatch.max_threads_per_threadgroup < summary.lowest_max_threads_per_threadgroup)) {
        summary.lowest_max_threads_per_threadgroup = dispatch.max_threads_per_threadgroup;
      }
      if (gpu_core_count > 0) {
        const double coverage = gpu_core_coverage(threadgroups, gpu_core_count);
        if (coverage >= 0.0 &&
            (summary.lowest_gpu_core_coverage < 0.0 ||
             coverage < summary.lowest_gpu_core_coverage)) {
          summary.lowest_gpu_core_coverage = coverage;
        }
      }
    }
  }
  return summary;
}

// Emits a structured attribution record when candidate reduced bytes_read or
// threadgroup_count vs. baseline yet regressed on GPU span (#80).
JsonValue build_regression_attribution_record(const PairedMeasurement& paired_measurement,
                                              const PairComparisons& pair_comparisons) {
  if (pair_comparisons.gpu_span.verdict != ComparisonVerdict::candidate_slower) {
    return JsonValue();
  }
  const VariantOccupancySummary baseline = summarize_variant_occupancy(paired_measurement.baseline);
  const VariantOccupancySummary candidate = summarize_variant_occupancy(paired_measurement.candidate);
  const bool reduced_bytes_read = candidate.total_bytes_read < baseline.total_bytes_read;
  const bool reduced_threadgroups = candidate.total_threadgroups < baseline.total_threadgroups;
  if (!reduced_bytes_read && !reduced_threadgroups) {
    return JsonValue();
  }
  std::string suspected_cause = "occupancy_or_latency_hiding_regression";
  if (candidate.peak_threadgroup_memory_bytes > baseline.peak_threadgroup_memory_bytes) {
    suspected_cause = "increased_threadgroup_memory";
  } else if (candidate.lowest_max_threads_per_threadgroup > 0 &&
             (baseline.lowest_max_threads_per_threadgroup == 0 ||
              candidate.lowest_max_threads_per_threadgroup <
                  baseline.lowest_max_threads_per_threadgroup)) {
    suspected_cause = "increased_register_pressure";
  } else if (candidate.lowest_gpu_core_coverage >= 0.0 &&
             baseline.lowest_gpu_core_coverage >= 0.0 &&
             candidate.lowest_gpu_core_coverage < baseline.lowest_gpu_core_coverage) {
    suspected_cause = "reduced_gpu_core_coverage";
  }
  return JsonValue(Object{
      {"suspected_cause", json_text(suspected_cause)},
      {"reduced_bytes_read", JsonValue(reduced_bytes_read)},
      {"reduced_threadgroups", JsonValue(reduced_threadgroups)},
      {"baseline_peak_threadgroup_memory_bytes",
       json_number(static_cast<double>(baseline.peak_threadgroup_memory_bytes))},
      {"candidate_peak_threadgroup_memory_bytes",
       json_number(static_cast<double>(candidate.peak_threadgroup_memory_bytes))},
      {"baseline_lowest_max_threads_per_threadgroup",
       json_number(static_cast<double>(baseline.lowest_max_threads_per_threadgroup))},
      {"candidate_lowest_max_threads_per_threadgroup",
       json_number(static_cast<double>(candidate.lowest_max_threads_per_threadgroup))},
      {"baseline_lowest_gpu_core_coverage",
       baseline.lowest_gpu_core_coverage >= 0.0
           ? json_number(baseline.lowest_gpu_core_coverage)
           : JsonValue()},
      {"candidate_lowest_gpu_core_coverage",
       candidate.lowest_gpu_core_coverage >= 0.0
           ? json_number(candidate.lowest_gpu_core_coverage)
           : JsonValue()}});
}

std::string comparison_kind_name(ComparisonKind comparison_kind) {
  return comparison_kind == ComparisonKind::different_work ? "different_work" : "same_work";
}

} // namespace

JsonValue build_comparison_record(const PairedMeasurement& paired_measurement,
                                  const std::string& baseline_measurement_file,
                                  const std::string& candidate_measurement_file) {
  const PairComparisons pair_comparisons = compare_pair(paired_measurement);
  const VariantRounds& baseline_rounds = paired_measurement.baseline_rounds;
  const VariantRounds& candidate_rounds = paired_measurement.candidate_rounds;
  return JsonValue(Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("comparison")},
      {"comparison_kind", json_text(comparison_kind_name(paired_measurement.comparison_kind))},
      {"baseline", variant_reference(paired_measurement.baseline, baseline_measurement_file)},
      {"candidate",
       variant_reference(paired_measurement.candidate, candidate_measurement_file)},
      {"metrics", JsonValue(Object{
          {"job_wall_us", build_metric_record(pair_comparisons.job_wall,
                                        baseline_rounds.job_wall_microseconds,
                                        candidate_rounds.job_wall_microseconds)},
          {"gpu_span_us", build_metric_record(pair_comparisons.gpu_span,
                                        baseline_rounds.gpu_span_microseconds,
                                        candidate_rounds.gpu_span_microseconds)},
          {"host_submission_us",
           build_metric_record(pair_comparisons.host_submission,
                         baseline_rounds.host_submission_microseconds,
                         candidate_rounds.host_submission_microseconds)}})},
      {"memory", build_memory_comparison_record(pair_comparisons, baseline_rounds, candidate_rounds)},
      {"output_agreement", build_output_agreement_record(paired_measurement)},
      {"regression_attribution",
       build_regression_attribution_record(paired_measurement, pair_comparisons)}});
}

} // namespace mlx_perf
