#include "kernel_variant_sweep.h"

#include "dispatch_occupancy.h"
#include "measurement_document.h"
#include "output_agreement.h"
#include "report_assets.h"
#include "report_components.h"
#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace mlx_perf {
namespace {

constexpr double BYTES_PER_GIGABYTE = 1073741824.0;
constexpr double BARRIER_TRADEOFF_MIN_SLOWER_RATIO = 1.05;

RankedKernelVariant make_ranked_entry(const KernelVariantPointInput& input,
                                      double baseline_gpu_us,
                                      bool is_baseline) {
  RankedKernelVariant entry;
  entry.variant_name = input.variant_name;
  entry.is_baseline = is_baseline;
  entry.output_agreed = input.output_agreed;
  entry.gpu_span_median_microseconds = input.gpu_span_median_microseconds;
  entry.job_wall_median_microseconds = input.job_wall_median_microseconds;
  entry.max_abs_output_difference = input.max_abs_output_difference;
  entry.speedup_vs_baseline =
      (input.gpu_span_median_microseconds > 0.0 && baseline_gpu_us > 0.0)
          ? (baseline_gpu_us / input.gpu_span_median_microseconds)
          : 1.0;
  if (input.gpu_span_median_microseconds > 0.0 && input.total_bytes_moved > 0) {
    const double seconds = input.gpu_span_median_microseconds * 1e-6;
    entry.achieved_bandwidth_gb_per_second =
        (static_cast<double>(input.total_bytes_moved) / BYTES_PER_GIGABYTE) / seconds;
  }
  entry.threadgroup_memory_bytes = input.threadgroup_memory_bytes;
  entry.max_threads_per_threadgroup = input.max_threads_per_threadgroup;
  entry.gpu_core_coverage = input.gpu_core_coverage;
  entry.static_barrier_count = input.static_barrier_count;
  return entry;
}

void annotate_barrier_vs_sram_tradeoffs(std::vector<RankedKernelVariant>& ranked) {
  for (std::size_t variant_index = 0; variant_index < ranked.size(); ++variant_index) {
    RankedKernelVariant& slower = ranked[variant_index];
    if (slower.is_baseline) {
      continue;
    }
    for (std::size_t faster_index = 0; faster_index < variant_index; ++faster_index) {
      const RankedKernelVariant& faster = ranked[faster_index];
      if (faster.is_baseline || faster.threadgroup_memory_bytes == 0) {
        continue;
      }
      const bool strictly_less_sram =
          slower.threadgroup_memory_bytes < faster.threadgroup_memory_bytes;
      const bool measurably_slower =
          faster.gpu_span_median_microseconds > 0.0 &&
          slower.gpu_span_median_microseconds >=
              faster.gpu_span_median_microseconds * BARRIER_TRADEOFF_MIN_SLOWER_RATIO;
      if (strictly_less_sram && measurably_slower) {
        slower.has_barrier_or_serialization_tradeoff = true;
        slower.tradeoff_note =
            "barrier_or_serialization_tradeoff: uses less threadgroup SRAM (" +
            format_bytes(static_cast<std::size_t>(slower.threadgroup_memory_bytes)) + " vs " +
            format_bytes(static_cast<std::size_t>(faster.threadgroup_memory_bytes)) + " in " +
            faster.variant_name + ") yet runs slower (" +
            format_microseconds(slower.gpu_span_median_microseconds) + " vs " +
            format_microseconds(faster.gpu_span_median_microseconds) + ")";
        if (slower.static_barrier_count >= 0 && faster.static_barrier_count >= 0) {
          slower.tradeoff_note += "; barriers/iter: " + std::to_string(slower.static_barrier_count) +
                                  " vs " + std::to_string(faster.static_barrier_count);
        }
        break;
      }
    }
  }
}

KernelVariantPointInput extract_point_input(const SweepPointMeasurement& point,
                                            double max_abs_diff,
                                            bool agreed,
                                            int static_barrier_count) {
  KernelVariantPointInput input;
  input.variant_name = point.point_name;
  input.gpu_span_median_microseconds = point.gpu_span_summary.median;
  input.job_wall_median_microseconds = point.job_wall_summary.median;
  input.max_abs_output_difference = max_abs_diff;
  input.output_agreed = agreed;
  input.total_bytes_moved = point.aggregate_work.bytes_read + point.aggregate_work.bytes_written;
  input.static_barrier_count = static_barrier_count;
  const int cores = point.variant_measurement.serial_telemetry.gpu_device_facts.gpu_core_count;
  for (const NodeTelemetry& node : point.variant_measurement.serial_telemetry.attributed_nodes) {
    for (const KernelDispatch& dispatch : node.kernel_dispatches) {
      input.threadgroup_memory_bytes =
          std::max(input.threadgroup_memory_bytes, dispatch.threadgroup_memory_bytes);
      if (dispatch.max_threads_per_threadgroup > 0 &&
          (input.max_threads_per_threadgroup == 0 ||
           dispatch.max_threads_per_threadgroup < input.max_threads_per_threadgroup)) {
        input.max_threads_per_threadgroup = dispatch.max_threads_per_threadgroup;
      }
      if (cores > 0) {
        const double coverage = gpu_core_coverage(count_threadgroups(dispatch), cores);
        if (coverage >= 0.0 && (input.gpu_core_coverage < 0.0 || coverage < input.gpu_core_coverage)) {
          input.gpu_core_coverage = coverage;
        }
      }
    }
  }
  return input;
}

std::string format_fixed(double value, const char* fmt) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), fmt, value);
  return buf;
}

} // namespace

KernelVariantSweepResult rank_kernel_variants(
    const KernelVariantPointInput& baseline_input,
    const std::vector<KernelVariantPointInput>& candidate_inputs,
    const KernelVariantSweepOptions& options) {
  if (baseline_input.variant_name.empty() || baseline_input.gpu_span_median_microseconds <= 0.0) {
    throw std::invalid_argument("kernel_variant_sweep: baseline must have a name and positive GPU span");
  }
  if (candidate_inputs.empty()) {
    throw std::invalid_argument("kernel_variant_sweep: at least one candidate variant is required");
  }
  for (const KernelVariantPointInput& candidate : candidate_inputs) {
    if (options.require_output_agreement &&
        (!candidate.output_agreed ||
         candidate.max_abs_output_difference > options.max_allowed_output_difference)) {
      throw std::invalid_argument("kernel_variant_sweep: output mismatch in variant '" +
                                  candidate.variant_name + "'");
    }
  }

  std::vector<RankedKernelVariant> ranked;
  ranked.reserve(candidate_inputs.size() + 1);
  ranked.push_back(make_ranked_entry(baseline_input, baseline_input.gpu_span_median_microseconds, true));
  for (const KernelVariantPointInput& candidate : candidate_inputs) {
    ranked.push_back(
        make_ranked_entry(candidate, baseline_input.gpu_span_median_microseconds, false));
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const RankedKernelVariant& left, const RankedKernelVariant& right) {
              return left.gpu_span_median_microseconds < right.gpu_span_median_microseconds;
            });
  for (std::size_t rank_index = 0; rank_index < ranked.size(); ++rank_index) {
    ranked[rank_index].rank = static_cast<int>(rank_index + 1);
  }
  annotate_barrier_vs_sram_tradeoffs(ranked);

  KernelVariantSweepResult sweep_result;
  sweep_result.baseline_name = baseline_input.variant_name;
  sweep_result.winning_variant_name = ranked.front().variant_name;
  sweep_result.best_speedup_vs_baseline = ranked.front().speedup_vs_baseline;
  sweep_result.ranked_variants = std::move(ranked);
  return sweep_result;
}

KernelVariantSweepResult sweep_kernel_variants(
    const SweepPointJob& baseline_job,
    const std::vector<SweepPointJob>& candidate_jobs,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    const KernelVariantSweepOptions& options) {
  if (candidate_jobs.empty()) {
    throw std::invalid_argument("sweep_kernel_variants: at least one candidate job is required");
  }
  std::vector<mlx::core::array> baseline_outputs = run_warm_up(baseline_job.graph_factory);
  std::vector<double> candidate_max_diffs;
  std::vector<bool> candidate_agreements;
  candidate_max_diffs.reserve(candidate_jobs.size());
  candidate_agreements.reserve(candidate_jobs.size());

  for (const SweepPointJob& candidate_job : candidate_jobs) {
    std::vector<mlx::core::array> candidate_outputs = run_warm_up(candidate_job.graph_factory);
    const OutputAgreement agreement = compare_outputs(baseline_outputs, candidate_outputs);
    const bool agreed = agreement.max_absolute_difference <= options.max_allowed_output_difference;
    if (options.require_output_agreement && !agreed) {
      throw std::invalid_argument("sweep_kernel_variants: output mismatch in candidate '" +
                                  candidate_job.point_name + "'");
    }
    candidate_max_diffs.push_back(agreement.max_absolute_difference);
    candidate_agreements.push_back(agreed);
  }

  std::vector<SweepPointJob> all_jobs;
  all_jobs.reserve(candidate_jobs.size() + 1);
  all_jobs.push_back(baseline_job);
  for (const SweepPointJob& candidate_job : candidate_jobs) {
    all_jobs.push_back(candidate_job);
  }
  SweepOptions sweep_options;
  sweep_options.round_count = options.round_count;
  const SweepMeasurement sweep = measure_sweep(all_jobs, stream_index_to_stream, sweep_options);

  const int base_barriers = options.static_barrier_counts.empty() ? -1 : options.static_barrier_counts[0];
  const KernelVariantPointInput baseline_input =
      extract_point_input(sweep.points.front(), 0.0, true, base_barriers);
  std::vector<KernelVariantPointInput> candidate_inputs;
  for (std::size_t candidate_index = 0; candidate_index < candidate_jobs.size(); ++candidate_index) {
    const int barriers = (candidate_index + 1 < options.static_barrier_counts.size())
                             ? options.static_barrier_counts[candidate_index + 1]
                             : -1;
    candidate_inputs.push_back(extract_point_input(
        sweep.points[candidate_index + 1], candidate_max_diffs[candidate_index],
        candidate_agreements[candidate_index], barriers));
  }
  return rank_kernel_variants(baseline_input, candidate_inputs, options);
}

JsonValue build_kernel_variant_sweep_record(const KernelVariantSweepResult& sweep_result) {
  JsonValue::Array variants_json;
  for (const RankedKernelVariant& entry : sweep_result.ranked_variants) {
    variants_json.push_back(JsonValue(JsonValue::Object{
        {"rank", json_number(entry.rank)},
        {"variant_name", json_text(entry.variant_name)},
        {"is_baseline", JsonValue(entry.is_baseline)},
        {"output_agreed", JsonValue(entry.output_agreed)},
        {"gpu_span_median_us", json_number(entry.gpu_span_median_microseconds)},
        {"job_wall_median_us", json_number(entry.job_wall_median_microseconds)},
        {"speedup_vs_baseline", json_number(entry.speedup_vs_baseline)},
        {"max_abs_output_diff", json_number(entry.max_abs_output_difference)},
        {"achieved_bandwidth_gb_s", json_number(entry.achieved_bandwidth_gb_per_second)},
        {"threadgroup_memory_bytes", json_number(static_cast<double>(entry.threadgroup_memory_bytes))},
        {"max_threads_per_threadgroup",
         json_number(static_cast<double>(entry.max_threads_per_threadgroup))},
        {"gpu_core_coverage",
         entry.gpu_core_coverage >= 0.0 ? json_number(entry.gpu_core_coverage) : JsonValue()},
        {"static_barrier_count",
         entry.static_barrier_count >= 0 ? json_number(entry.static_barrier_count) : JsonValue()},
        {"barrier_or_serialization_tradeoff", JsonValue(entry.has_barrier_or_serialization_tradeoff)},
        {"tradeoff_note", entry.tradeoff_note.empty() ? JsonValue() : json_text(entry.tradeoff_note)}}));
  }
  return JsonValue(JsonValue::Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("kernel_variant_sweep")},
      {"baseline_name", json_text(sweep_result.baseline_name)},
      {"winning_variant_name", json_text(sweep_result.winning_variant_name)},
      {"best_speedup_vs_baseline", json_number(sweep_result.best_speedup_vs_baseline)},
      {"ranked_variants", JsonValue(std::move(variants_json))}});
}

std::string build_kernel_variant_sweep_report_document(
    const KernelVariantSweepResult& sweep_result,
    const std::string& report_title) {
  std::ostringstream html;
  html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
       << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
       << "<title>" << escape_html_text(report_title) << "</title><style>" << report_stylesheet()
       << "</style></head><body><header><h1>" << escape_html_text(report_title)
       << "</h1><p>Winner: " << escape_html_text(sweep_result.winning_variant_name) << " ("
       << format_fixed(sweep_result.best_speedup_vs_baseline, "%.2fx")
       << " vs " << escape_html_text(sweep_result.baseline_name) << ")</p></header>"
       << "<section id=\"variant-ranking\"><h2>Ranked kernel variants</h2>"
       << "<div class=\"table-wrap\"><table class=\"sortable\"><thead><tr>"
       << "<th>Rank</th><th>Variant</th><th>GPU span</th><th>Speedup</th><th>BW (GB/s)</th>"
       << "<th>SRAM</th><th>Max threads/TG</th><th>Barriers</th><th>Tradeoff note</th>"
       << "</tr></thead><tbody>";
  for (const RankedKernelVariant& entry : sweep_result.ranked_variants) {
    html << "<tr><td>" << entry.rank << "</td><td>" << escape_html_text(entry.variant_name)
         << "</td>" << render_duration_cell(entry.gpu_span_median_microseconds) << "<td>"
         << format_fixed(entry.speedup_vs_baseline, "%.2fx") << "</td><td>"
         << format_fixed(entry.achieved_bandwidth_gb_per_second, "%.1f") << "</td><td>"
         << escape_html_text(format_bytes(static_cast<std::size_t>(entry.threadgroup_memory_bytes)))
         << "</td><td>" << entry.max_threads_per_threadgroup << "</td><td>"
         << (entry.static_barrier_count >= 0 ? std::to_string(entry.static_barrier_count) : "n/a")
         << "</td><td>" << escape_html_text(entry.tradeoff_note) << "</td></tr>";
  }
  html << "</tbody></table></div></section><script>" << report_sort_script()
       << "</script></body></html>\n";
  return html.str();
}

} // namespace mlx_perf
