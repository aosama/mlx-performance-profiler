#include "advisor_rules/host_stall_rule.h"

#include "sample_statistics.h"
#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <utility>

namespace mlx_perf {
namespace {

constexpr double HOST_BUILD_MIN_MICROSECONDS = 250.0;
constexpr double HOST_BUILD_TO_GPU_RATIO_THRESHOLD = 0.15;

bool is_timed_build_pass(const std::string& pass_name) {
  return pass_name == "job_wall" || pass_name == "timeline" || pass_name == "serial" ||
         pass_name == "gpu_span";
}

double compute_median_graph_build_us(const std::vector<GraphBuildPass>& build_passes) {
  std::vector<double> timed_calls;
  for (const GraphBuildPass& pass : build_passes) {
    if (is_timed_build_pass(pass.pass_name)) {
      timed_calls.insert(timed_calls.end(), pass.call_microseconds.begin(),
                         pass.call_microseconds.end());
    }
  }
  if (timed_calls.empty()) {
    return 0.0;
  }
  return summarize_samples(timed_calls).median;
}

std::string summarize_top_host_spans(const std::vector<GraphBuildPass>& build_passes,
                                     std::map<std::string, std::string>& evidence) {
  std::map<std::string, double> span_name_to_total_us;
  int pass_call_count = 0;
  for (const GraphBuildPass& pass : build_passes) {
    if (!is_timed_build_pass(pass.pass_name)) {
      continue;
    }
    pass_call_count += static_cast<int>(pass.call_microseconds.size());
    for (const HostSpan& span : pass.host_spans) {
      span_name_to_total_us[span.name] += span.duration_microseconds();
    }
  }
  if (span_name_to_total_us.empty() || pass_call_count <= 0) {
    return "";
  }
  std::vector<std::pair<std::string, double>> ranked_spans(
      span_name_to_total_us.begin(), span_name_to_total_us.end());
  std::sort(ranked_spans.begin(), ranked_spans.end(),
            [](const auto& left, const auto& right) { return left.second > right.second; });
  std::string summary;
  const std::size_t shown_count = std::min<std::size_t>(ranked_spans.size(), 3);
  for (std::size_t span_index = 0; span_index < shown_count; ++span_index) {
    const double avg_us = ranked_spans[span_index].second / static_cast<double>(pass_call_count);
    if (span_index > 0) {
      summary += ", ";
    }
    summary += ranked_spans[span_index].first + " (" + format_microseconds(avg_us) + "/call)";
    evidence["top_host_span_" + std::to_string(span_index + 1)] =
        ranked_spans[span_index].first + " (" + format_microseconds(avg_us) + ")";
  }
  return summary;
}

std::string format_percent_ratio(double ratio) {
  char formatted_percent[24];
  std::snprintf(formatted_percent, sizeof(formatted_percent), "%.1f%%", ratio * 100.0);
  return formatted_percent;
}

std::string summarize_mid_build_call_sites(const std::vector<GraphBuildPass>& build_passes,
                                           std::map<std::string, std::string>& evidence) {
  std::vector<BlockingWaitEvent> observed_wait_events;
  for (const GraphBuildPass& pass : build_passes) {
    if (is_timed_build_pass(pass.pass_name) || pass.pass_name == "stream_discovery") {
      observed_wait_events.insert(observed_wait_events.end(),
                                  pass.mid_build_wait_events.begin(),
                                  pass.mid_build_wait_events.end());
    }
  }
  const BlockingWaitBreakdown breakdown = summarize_blocking_waits(observed_wait_events, 3);
  std::string formatted_sites;
  for (std::size_t index = 0; index < breakdown.top_call_sites.size(); ++index) {
    const BlockingWaitCallSiteAttribution& site = breakdown.top_call_sites[index];
    if (index > 0) {
      formatted_sites += ", ";
    }
    const std::string entry = site.caller_symbol + " ×" + std::to_string(site.wait_count);
    formatted_sites += entry;
    evidence["top_wait_call_site_" + std::to_string(index + 1)] = entry;
  }
  return formatted_sites;
}

AdvisorFinding build_mid_graph_sync_finding(const std::vector<GraphBuildPass>& build_passes,
                                            int total_mid_build_waits,
                                            int total_timed_calls,
                                            double average_wait_us,
                                            double total_wait_us,
                                            double average_gpu_busy_us,
                                            double whole_step_gpu_us) {
  const bool has_gpu_busy_attribution = average_gpu_busy_us > 0.0;
  // Removing a mid-build sync does not erase productive GPU kernels that ran
  // before the wait; the recoverable time is the sync bubble (wait minus
  // productive mid-build GPU busy time).
  const double recoverable_bubble_us = has_gpu_busy_attribution
      ? std::max(0.0, average_wait_us - average_gpu_busy_us)
      : average_wait_us;
  const double per_call_waits = total_timed_calls > 0
      ? static_cast<double>(total_mid_build_waits) / static_cast<double>(total_timed_calls)
      : static_cast<double>(total_mid_build_waits);

  AdvisorFinding sync_finding;
  sync_finding.rule_id = "mid_graph_sync_during_build";
  sync_finding.category = "host_overhead";
  sync_finding.severity = has_gpu_busy_attribution
      ? std::max(AdvisorSeverity::warning,
                 classify_savings_severity(recoverable_bubble_us, whole_step_gpu_us, 0))
      : AdvisorSeverity::high_impact;
  const std::string call_sites =
      summarize_mid_build_call_sites(build_passes, sync_finding.evidence);
  const std::string call_site_clause =
      call_sites.empty() ? "" : " at " + call_sites;
  sync_finding.title = "Blocking GPU synchronization detected inside graph construction (" +
                       std::to_string(total_mid_build_waits) + " wait(s))";
  sync_finding.summary = has_gpu_busy_attribution
      ? "The graph builder triggered " + std::to_string(total_mid_build_waits) +
            " blocking GPU wait(s)" + call_site_clause + " (" +
            format_microseconds(average_wait_us) + "/call: " +
            format_microseconds(average_gpu_busy_us) + " productive GPU compute + " +
            format_microseconds(recoverable_bubble_us) +
            " sync bubble) before returning fresh outputs, preventing full-graph capture."
      : "The graph builder triggered " + std::to_string(total_mid_build_waits) +
            " blocking GPU wait(s)" + call_site_clause + " (" +
            format_microseconds(average_wait_us) + "/call, " +
            format_microseconds(total_wait_us) +
            " across timed passes) before returning fresh outputs, stalling the CPU and "
            "preventing full-graph capture.";
  sync_finding.recommendation = "Defer eval() / item() readbacks out of graph construction so "
                                "the full lazy DAG evaluates in one pass without mid-build syncs.";
  sync_finding.estimated_savings_microseconds = recoverable_bubble_us;
  sync_finding.evidence["mid_build_blocking_waits"] = std::to_string(total_mid_build_waits);
  sync_finding.evidence["mid_build_waits_per_call"] =
      std::to_string(static_cast<int>(per_call_waits + 0.5));
  sync_finding.evidence["mid_build_wait_per_call_us"] = format_microseconds(average_wait_us);
  sync_finding.evidence["mid_build_wait_total_us"] = format_microseconds(total_wait_us);
  if (has_gpu_busy_attribution) {
    sync_finding.evidence["mid_build_gpu_busy_per_call_us"] =
        format_microseconds(average_gpu_busy_us);
    sync_finding.evidence["mid_build_sync_bubble_per_call_us"] =
        format_microseconds(recoverable_bubble_us);
  }
  return sync_finding;
}

AdvisorFinding build_host_build_bottleneck_finding(const PlanAdvisorContext& advisor_context,
                                                 double pure_host_build_us,
                                                 double whole_step_gpu_us) {
  const double ratio = pure_host_build_us / whole_step_gpu_us;
  AdvisorFinding build_finding;
  build_finding.rule_id = "host_graph_build_bottleneck";
  build_finding.category = "host_overhead";
  build_finding.severity = classify_savings_severity(
      pure_host_build_us * 0.75, whole_step_gpu_us + pure_host_build_us, 0);
  const std::string top_spans =
      summarize_top_host_spans(advisor_context.graph_build_passes, build_finding.evidence);
  build_finding.title = "Host graph construction (" + format_microseconds(pure_host_build_us) +
                        ") is " + format_percent_ratio(ratio) + " of GPU compute";
  build_finding.summary = "Median pure host graph build takes " +
                          format_microseconds(pure_host_build_us) + " alongside " +
                          format_microseconds(whole_step_gpu_us) + " of GPU execution" +
                          (top_spans.empty() ? "." : " (top host spans: " + top_spans + ").");
  build_finding.recommendation = "Overlap or eliminate host-side work (async storage prefetch, "
                                 "host-side memoization, or early async_eval pipelining) before "
                                 "micro-optimizing GPU kernels.";
  build_finding.estimated_savings_microseconds = pure_host_build_us * 0.75;
  build_finding.evidence["graph_build_median_us"] = format_microseconds(pure_host_build_us);
  build_finding.evidence["gpu_reference_us"] = format_microseconds(whole_step_gpu_us);
  build_finding.evidence["host_to_gpu_ratio"] = format_percent_ratio(ratio);
  return build_finding;
}

} // namespace

void evaluate_host_stall_rule(const PlanAdvisorContext& advisor_context,
                              std::vector<AdvisorFinding>& findings) {
  if (advisor_context.graph_build_passes.empty()) {
    return;
  }
  int total_mid_build_waits = 0;
  int total_timed_calls = 0;
  double total_mid_build_wait_us = 0.0;
  double total_mid_build_gpu_busy_us = 0.0;
  for (const GraphBuildPass& pass : advisor_context.graph_build_passes) {
    if (is_timed_build_pass(pass.pass_name)) {
      total_mid_build_waits += pass.mid_build_blocking_wait_count;
      total_mid_build_wait_us += pass.mid_build_blocking_wait_microseconds;
      total_mid_build_gpu_busy_us += pass.mid_build_gpu_busy_microseconds;
      total_timed_calls += static_cast<int>(pass.call_microseconds.size());
    }
  }
  const double per_call_wait_us = total_timed_calls > 0
      ? total_mid_build_wait_us / static_cast<double>(total_timed_calls)
      : total_mid_build_wait_us;
  const double per_call_mid_build_gpu_busy_us = total_timed_calls > 0
      ? total_mid_build_gpu_busy_us / static_cast<double>(total_timed_calls)
      : total_mid_build_gpu_busy_us;
  const double whole_step_gpu_us =
      advisor_context.total_reference_microseconds + per_call_mid_build_gpu_busy_us;

  if (total_mid_build_waits > 0) {
    findings.push_back(build_mid_graph_sync_finding(
        advisor_context.graph_build_passes, total_mid_build_waits, total_timed_calls,
        per_call_wait_us, total_mid_build_wait_us, per_call_mid_build_gpu_busy_us,
        whole_step_gpu_us));
  }

  // Subtract blocking GPU wait time already attributed above so we measure
  // pure host CPU graph construction without double-counting mid-build waits.
  const double build_median_us = compute_median_graph_build_us(advisor_context.graph_build_passes);
  const double pure_host_build_us = std::max(0.0, build_median_us - per_call_wait_us);
  if (pure_host_build_us < HOST_BUILD_MIN_MICROSECONDS || whole_step_gpu_us <= 0.0 ||
      pure_host_build_us <= HOST_BUILD_TO_GPU_RATIO_THRESHOLD * whole_step_gpu_us) {
    return;
  }
  findings.push_back(
      build_host_build_bottleneck_finding(advisor_context, pure_host_build_us, whole_step_gpu_us));
}

} // namespace mlx_perf
