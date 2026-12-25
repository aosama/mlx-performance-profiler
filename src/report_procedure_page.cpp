#include "report_procedure_page.h"

#include "blocking_wait_summary.h"
#include "buffer_cache_analysis.h"
#include "gpu_backend_vocabulary.h"
#include "kernel_launch_summary.h"
#include "procedure_step_analysis.h"
#include "report_assets.h"
#include "report_launch_comparison_section.h"
#include "report_memory_verdict.h"
#include "report_verdict_section.h"
#include "report_wired_memory_section.h"
#include "storage_io_attribution.h"
#include "text_format.h"

#include <algorithm>
#include <sstream>

namespace mlx_perf {
namespace {

const char* verdict_css_class(ComparisonVerdict verdict) {
  if (verdict == ComparisonVerdict::candidate_faster) return "faster";
  if (verdict == ComparisonVerdict::candidate_slower) return "slower";
  return "within-spread";
}

std::string render_memory_pressure_note(const PairedProcedureMeasurement& paired_measurement);

std::string render_verdict(const PairedProcedureMeasurement& paired_measurement,
                           const ProcedureComparisons& procedure_comparisons) {
  const std::string& baseline_name = paired_measurement.baseline.procedure_name;
  const std::string& candidate_name = paired_measurement.candidate.procedure_name;
  std::ostringstream section_html;
  section_html << "<section id=\"verdict\"><h2>Verdict</h2><p class=\"verdict "
               << verdict_css_class(procedure_comparisons.duration.verdict) << "\">"
               << escape_html_text(describe_verdict(baseline_name, candidate_name, procedure_comparisons.duration))
               << "</p>" << render_memory_pressure_note(paired_measurement)
               << render_verdict_table(baseline_name, candidate_name,
                                       {{"Procedure duration", &procedure_comparisons.duration},
                                        {"GPU busy", &procedure_comparisons.gpu_busy},
                                        {"GPU idle (waiting on the host)", &procedure_comparisons.gpu_idle}})
               << "<p class=\"note\">Each round runs both procedures, flipping which goes first; the verdict"
               << " is judged on the per-round differences, so drift both share within a round cancels, and"
               << " a difference counts only when the whole interval lies on one side of zero (at least 10 of"
               << " 12 rounds). A run is timed from run() starting until every command buffer it committed has"
               << " completed. GPU busy is the time at least one of those buffers was on the GPU; GPU idle is"
               << " the rest of the run, when the GPU had nothing of the procedure's to do. Every sample is in"
               << " the comparison's JSON file.</p></section>";
  return section_html.str();
}

double median_of(const std::vector<double>& round_values) {
  return summarize_samples(round_values).median;
}

std::string render_handoff_row(const ProcedureMeasurement& procedure_measurement) {
  const double median_duration = median_of(collect_round_values(procedure_measurement, &ProcedureRun::duration_microseconds));
  const double median_busy = median_of(collect_round_values(procedure_measurement, &ProcedureRun::gpu_busy_microseconds));
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(procedure_measurement.procedure_name) << "</td><td class=\"number\">"
           << median_of(collect_round_counts(procedure_measurement, &ProcedureRun::command_buffer_count))
           << "</td><td class=\"number\">"
           << median_of(collect_round_counts(procedure_measurement, &ProcedureRun::blocking_wait_count))
           << "</td><td class=\"number\">"
           << format_microseconds(median_of(
                  collect_round_values(procedure_measurement, &ProcedureRun::blocking_wait_microseconds)))
           << "</td><td class=\"number\">" << format_microseconds(median_busy) << " of "
           << format_microseconds(median_duration) << " (" << static_cast<int>(
                  median_duration > 0.0 ? 100.0 * median_busy / median_duration + 0.5 : 0.0)
           << "%)</td><td class=\"number\">" << procedure_measurement.observed_launches.size() << "</td></tr>";
  return row_html.str();
}

std::string describe_wait_categories(const BlockingWaitBreakdown& breakdown) {
  if (breakdown.by_category.empty()) {
    return "none";
  }
  std::ostringstream categories_text;
  for (std::size_t category_index = 0; category_index < breakdown.by_category.size();
       ++category_index) {
    if (category_index > 0) {
      categories_text << ", ";
    }
    const BlockingWaitCategorySummary& category_summary = breakdown.by_category[category_index];
    categories_text << blocking_wait_category_name(category_summary.category) << ": "
                    << category_summary.wait_count << " ("
                    << format_microseconds(category_summary.total_wait_microseconds) << ")";
  }
  return categories_text.str();
}

std::string describe_top_wait_kernels(const BlockingWaitBreakdown& breakdown) {
  if (breakdown.top_preceding_kernels.empty()) {
    return "—";
  }
  std::ostringstream kernels_text;
  const std::size_t shown_count = std::min<std::size_t>(breakdown.top_preceding_kernels.size(), 3);
  for (std::size_t kernel_index = 0; kernel_index < shown_count; ++kernel_index) {
    if (kernel_index > 0) {
      kernels_text << ", ";
    }
    const BlockingWaitKernelAttribution& kernel_entry =
        breakdown.top_preceding_kernels[kernel_index];
    kernels_text << kernel_entry.kernel_function_name << " ×" << kernel_entry.wait_count;
  }
  return kernels_text.str();
}

std::string describe_top_wait_call_sites(const BlockingWaitBreakdown& breakdown) {
  if (breakdown.top_call_sites.empty()) {
    return "—";
  }
  std::ostringstream sites_text;
  const std::size_t shown_count = std::min<std::size_t>(breakdown.top_call_sites.size(), 3);
  for (std::size_t site_index = 0; site_index < shown_count; ++site_index) {
    if (site_index > 0) {
      sites_text << ", ";
    }
    const BlockingWaitCallSiteAttribution& site_entry = breakdown.top_call_sites[site_index];
    sites_text << site_entry.caller_symbol << " ×" << site_entry.wait_count;
  }
  return sites_text.str();
}

std::string render_wait_breakdown_row(const ProcedureMeasurement& procedure_measurement) {
  const BlockingWaitBreakdown breakdown =
      summarize_blocking_waits(procedure_measurement.observed_blocking_waits);
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(procedure_measurement.procedure_name) << "</td><td>"
           << escape_html_text(describe_wait_categories(breakdown)) << "</td><td class=\"number\">"
           << breakdown.zero_submission_wait_count << " / " << breakdown.single_submission_wait_count
           << " / " << breakdown.batched_submission_wait_count << "</td><td><code>"
           << escape_html_text(describe_top_wait_kernels(breakdown)) << "</code></td><td><code>"
           << escape_html_text(describe_top_wait_call_sites(breakdown)) << "</code></td></tr>";
  return row_html.str();
}

std::string render_handoffs(const PairedProcedureMeasurement& paired_measurement) {
  std::ostringstream section_html;
  section_html << "<section id=\"handoffs\"><h2>Hand-offs per run</h2><div class=\"table-wrap\"><table>"
               << "<thead><tr><th>Procedure</th><th>Command buffers</th><th>Blocking waits</th>"
               << "<th>Host time blocked</th><th>GPU busy of the run</th><th>Kernel launches</th></tr></thead><tbody>"
               << render_handoff_row(paired_measurement.baseline)
               << render_handoff_row(paired_measurement.candidate)
               << "</tbody></table></div><p class=\"note\">Medians over the rounds; kernel launches are from"
               << " one extra observed run of each. A blocking wait is an eval or synchronize that stopped the"
               << " host until the GPU finished; each one is a hand-off in which neither side can run ahead,"
               << " so their number is often the finding. Command buffers are MLX's submissions to the GPU.</p>";
  if (!paired_measurement.baseline.observed_blocking_waits.empty() ||
      !paired_measurement.candidate.observed_blocking_waits.empty()) {
    section_html << "<h3>Blocking wait breakdown (observed run)</h3><div class=\"table-wrap\"><table>"
                 << "<thead><tr><th>Procedure</th><th>Wait categories</th>"
                 << "<th>Granularity (0 / 1 / 2+ buffers)</th><th>Top preceding kernels</th>"
                 << "<th>Top wait call sites</th></tr></thead><tbody>"
                 << render_wait_breakdown_row(paired_measurement.baseline)
                 << render_wait_breakdown_row(paired_measurement.candidate)
                 << "</tbody></table></div>";
  }
  if (!paired_measurement.baseline.observed_host_spans.empty() ||
      !paired_measurement.candidate.observed_host_spans.empty()) {
    auto render_io_row = [](const ProcedureMeasurement& proc) {
      const StorageIoSummary io = summarize_storage_io_spans(proc.observed_host_spans);
      char bw_buf[32];
      std::snprintf(bw_buf, sizeof(bw_buf), "%.2f GiB/s", io.effective_bandwidth_gib_per_second);
      std::ostringstream row;
      row << "<tr><td>" << escape_html_text(proc.procedure_name) << "</td><td class=\"number\">"
          << proc.observed_host_spans.size() << " (" << io.io_span_count
          << " I/O)</td><td class=\"number\">" << format_microseconds(io.storage_io_microseconds)
          << "</td><td class=\"number\">"
          << format_bytes(static_cast<std::size_t>(io.total_bytes_read)) << " / "
          << format_bytes(static_cast<std::size_t>(io.total_bytes_written))
          << "</td><td class=\"number\">" << io.total_io_operations << " ("
          << format_bytes(static_cast<std::size_t>(io.mean_transfer_bytes_per_op))
          << "/op)</td><td class=\"number\">" << bw_buf << "</td></tr>";
      return row.str();
    };
    section_html << "<h3>Host spans &amp; storage I/O (observed run)</h3><div class=\"table-wrap\"><table>"
                 << "<thead><tr><th>Procedure</th><th>Spans</th><th>Storage I/O time</th>"
                 << "<th>Bytes (read / written)</th><th>I/O ops (mean/op)</th>"
                 << "<th>Effective bandwidth</th></tr></thead><tbody>"
                 << render_io_row(paired_measurement.baseline)
                 << render_io_row(paired_measurement.candidate)
                 << "</tbody></table></div>";
  }
  section_html << "</section>";
  return section_html.str();
}

std::string describe_step_alerts(const ProcedureStepAnalysis& analysis) {
  if (analysis.has_sawtooth_oscillation) {
    return "sawtooth (" + analysis.oscillating_metric + ")";
  }
  if (analysis.regime_cliff_step_index >= 0) {
    return "regime cliff @ step " + std::to_string(analysis.regime_cliff_step_index);
  }
  if (analysis.has_step_zero_spike) {
    return "step-0 handoff spike";
  }
  return analysis.step_count > 0 ? "steady" : "—";
}

std::string render_step_dynamics_row(const ProcedureMeasurement& procedure_measurement,
                                     const ProcedureStepAnalysis& analysis) {
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(procedure_measurement.procedure_name)
           << "</td><td class=\"number\">" << analysis.step_count << "</td><td class=\"number\">"
           << (analysis.has_steady_state_split
                   ? format_microseconds(analysis.step_zero_duration_microseconds)
                   : "—")
           << "</td><td class=\"number\">"
           << (analysis.has_steady_state_split
                   ? format_microseconds(analysis.steady_state_median_duration_microseconds) +
                         " (IQR " +
                         format_microseconds(analysis.steady_state_iqr_duration_microseconds) + ")"
                   : "—")
           << "</td><td class=\"number\">"
           << (analysis.has_steady_state_split
                   ? std::to_string(static_cast<int>(
                         analysis.steady_state_median_kernel_launch_count + 0.5))
                   : "—")
           << "</td><td><code>" << escape_html_text(describe_step_alerts(analysis))
           << "</code></td><td>"
           << escape_html_text(analysis.recommendation.empty()
                                   ? analysis.summary
                                   : analysis.summary + " " + analysis.recommendation)
           << "</td></tr>";
  return row_html.str();
}

std::string render_step_sparkline_polyline(const std::vector<ProcedureStepSample>& steps,
                                           std::size_t max_steps,
                                           double max_duration_us,
                                           const char* stroke_color) {
  if (steps.empty() || max_steps == 0 || max_duration_us <= 0.0) {
    return "";
  }
  constexpr double LEFT = 40.0;
  constexpr double TOP = 12.0;
  constexpr double WIDTH = 560.0;
  constexpr double HEIGHT = 96.0;
  std::ostringstream poly;
  poly << "<polyline fill=\"none\" stroke=\"" << stroke_color
       << "\" stroke-width=\"2\" points=\"";
  for (std::size_t idx = 0; idx < steps.size(); ++idx) {
    const double x_pos = max_steps > 1
        ? LEFT + WIDTH * static_cast<double>(idx) / static_cast<double>(max_steps - 1)
        : LEFT + WIDTH * 0.5;
    const double y_pos = TOP + HEIGHT *
        (1.0 - std::clamp(steps[idx].duration_microseconds / max_duration_us, 0.0, 1.0));
    if (idx > 0) {
      poly << " ";
    }
    poly << static_cast<int>(x_pos + 0.5) << "," << static_cast<int>(y_pos + 0.5);
  }
  poly << "\"/>";
  return poly.str();
}

std::string render_step_dynamics_section(const PairedProcedureMeasurement& paired_measurement) {
  const auto& base_steps = paired_measurement.baseline.observed_steps;
  const auto& cand_steps = paired_measurement.candidate.observed_steps;
  if (base_steps.empty() && cand_steps.empty()) {
    return "";
  }
  const ProcedureStepAnalysis base_analysis = analyze_procedure_steps(base_steps);
  const ProcedureStepAnalysis cand_analysis = analyze_procedure_steps(cand_steps);
  const std::size_t max_steps = std::max(base_steps.size(), cand_steps.size());
  double max_duration_us = 1.0;
  for (const ProcedureStepSample& s : base_steps) {
    max_duration_us = std::max(max_duration_us, s.duration_microseconds);
  }
  for (const ProcedureStepSample& s : cand_steps) {
    max_duration_us = std::max(max_duration_us, s.duration_microseconds);
  }

  std::ostringstream section_html;
  section_html << "<section id=\"step-dynamics\"><h2>Step-by-step dynamics (observed run)</h2>"
               << "<div class=\"table-wrap\"><table><thead><tr><th>Procedure</th><th>Steps</th>"
               << "<th>Step 0 (cold/handoff)</th><th>Steady-state median (IQR)</th>"
               << "<th>Steady launches/step</th><th>Dynamics alert</th><th>Diagnosis</th>"
               << "</tr></thead><tbody>"
               << render_step_dynamics_row(paired_measurement.baseline, base_analysis)
               << render_step_dynamics_row(paired_measurement.candidate, cand_analysis)
               << "</tbody></table></div>"
               << "<svg viewBox=\"0 0 620 124\" width=\"100%\" height=\"124\" role=\"img\" "
               << "aria-label=\"Per-step duration sparkline\">"
               << "<rect x=\"40\" y=\"12\" width=\"560\" height=\"96\" fill=\"none\" "
               << "stroke=\"currentColor\" stroke-opacity=\"0.18\"/>"
               << render_step_sparkline_polyline(base_steps, max_steps, max_duration_us, "#d97706")
               << render_step_sparkline_polyline(cand_steps, max_steps, max_duration_us, "#2563eb")
               << "</svg><p class=\"note\">Per-step durations from the observed run "
               << "(amber: " << escape_html_text(paired_measurement.baseline.procedure_name)
               << ", blue: " << escape_html_text(paired_measurement.candidate.procedure_name)
               << "; peak " << format_microseconds(max_duration_us) << ").</p></section>";
  return section_html.str();
}

std::string render_memory_pressure_note(const PairedProcedureMeasurement& paired_measurement) {
  const ProcedureMeasurement& baseline = paired_measurement.baseline;
  const ProcedureMeasurement& candidate = paired_measurement.candidate;
  return render_memory_pressure_note(
      MemoryPressureCounts{baseline.procedure_name, count_rounds_crossing_wire_limit(baseline),
                           count_rounds_with_compression(baseline), static_cast<int>(baseline.rounds.size())},
      MemoryPressureCounts{candidate.procedure_name, count_rounds_crossing_wire_limit(candidate),
                           count_rounds_with_compression(candidate), static_cast<int>(candidate.rounds.size())});
}

std::string render_buffer_cache_row(const ProcedureMeasurement& procedure_measurement) {
  const BufferCacheAnalysis analysis = analyze_buffer_cache_behavior(
      procedure_measurement.observed_wired_memory,
      procedure_measurement.observed_run.memory_figures);
  std::ostringstream row_html;
  row_html << "<tr><td>" << escape_html_text(procedure_measurement.procedure_name)
           << "</td><td><code>" << escape_html_text(std::string(buffer_cache_regime_name(analysis.regime)))
           << "</code></td><td class=\"number\">" << format_bytes(analysis.median_boundary_cache_bytes)
           << " / " << format_bytes(analysis.peak_cache_bytes) << "</td><td class=\"number\">"
           << analysis.cache_flush_count << " (" << format_bytes(analysis.total_cache_flushed_bytes)
           << ")</td><td class=\"number\">" << analysis.post_warmup_growth_step_count << " (+"
           << format_bytes(analysis.post_warmup_cache_growth_bytes) << ")</td><td>"
           << escape_html_text(analysis.recommendation.empty() ? analysis.summary
                                                               : analysis.summary + " " +
                                                                     analysis.recommendation)
           << "</td></tr>";
  return row_html.str();
}

std::string render_memory_section(const PairedProcedureMeasurement& paired_measurement,
                                  const ProcedureComparisons& procedure_comparisons) {
  std::ostringstream section_html;
  section_html << "<section id=\"memory\"><h2>Memory per run</h2>"
               << render_memory_verdict_table(paired_measurement.baseline.procedure_name,
                                              paired_measurement.candidate.procedure_name,
                                              {&procedure_comparisons.peak_mlx_active_added,
                                               &procedure_comparisons.mlx_held_change,
                                               &procedure_comparisons.system_wired_at_end});
  if (!paired_measurement.baseline.observed_wired_memory.empty() ||
      !paired_measurement.candidate.observed_wired_memory.empty()) {
    section_html << "<h3>MLX BufferCache stability (observed run)</h3><div class=\"table-wrap\"><table>"
                 << "<thead><tr><th>Procedure</th><th>Regime</th><th>Pool (median / peak)</th>"
                 << "<th>Pool flushes</th><th>Post-warmup growth</th><th>Diagnosis</th></tr></thead><tbody>"
                 << render_buffer_cache_row(paired_measurement.baseline)
                 << render_buffer_cache_row(paired_measurement.candidate)
                 << "</tbody></table></div>";
  }
  section_html << "</section>";
  return section_html.str();
}

std::string render_procedure_wired_memory(const std::string& section_id,
                                          const ProcedureMeasurement& procedure_measurement) {
  return render_wired_memory_section(
      {section_id, "Wired memory: " + procedure_measurement.procedure_name,
       "Sampled in " + procedure_measurement.procedure_name + "'s observed run (not one of the judged rounds):"
       " as it began, after every blocking wait for the GPU on any thread, every millisecond in between, as"
       " its GPU work completed, and then until macOS had un-wired what it released (at most 3 s)."},
      procedure_measurement.observed_wired_memory);
}

} // namespace

std::string build_procedure_comparison_document(const std::string& page_title,
                                                const PairedProcedureMeasurement& paired_measurement,
                                                const ProcedureComparisons& procedure_comparisons) {
  const int gpu_core_count = paired_measurement.gpu_device_facts.gpu_core_count;
  std::ostringstream page_html;
  page_html << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>"
            << escape_html_text(page_title) << "</title><style>" << report_stylesheet()
            << "</style></head><body><header><h1>" << escape_html_text(page_title) << "</h1><p>"
            << "Two procedures, each run whole: " << escape_html_text(paired_measurement.baseline.procedure_name)
            << " vs " << escape_html_text(paired_measurement.candidate.procedure_name) << "</p></header>"
            << render_verdict(paired_measurement, procedure_comparisons) << render_handoffs(paired_measurement)
            << render_step_dynamics_section(paired_measurement)
            << render_memory_section(paired_measurement, procedure_comparisons)
            << render_procedure_wired_memory("wired-memory-baseline", paired_measurement.baseline)
            << render_procedure_wired_memory("wired-memory-candidate", paired_measurement.candidate)
            << render_launch_comparison_section(
                   paired_measurement.baseline.procedure_name,
                   summarize_launches_by_function(paired_measurement.baseline.observed_launches, gpu_core_count),
                   paired_measurement.candidate.procedure_name,
                   summarize_launches_by_function(paired_measurement.candidate.observed_launches, gpu_core_count),
                   gpu_core_count, gpu_vocabulary::KERNEL_FUNCTION_HEADING)
            << "</body></html>\n";
  return page_html.str();
}

} // namespace mlx_perf
