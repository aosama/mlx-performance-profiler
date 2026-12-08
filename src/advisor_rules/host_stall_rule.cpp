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

AdvisorFinding build_mid_graph_sync_finding(int total_mid_build_waits,
                                            double average_wait_us,
                                            double total_wait_us) {
  AdvisorFinding sync_finding;
  sync_finding.rule_id = "mid_graph_sync_during_build";
  sync_finding.category = "host_overhead";
  sync_finding.severity = AdvisorSeverity::high_impact;
  sync_finding.title = "Blocking GPU synchronization detected inside graph construction (" +
                       std::to_string(total_mid_build_waits) + " wait(s))";
  sync_finding.summary = "The graph builder triggered " + std::to_string(total_mid_build_waits) +
                         " blocking GPU wait(s) (" + format_microseconds(average_wait_us) +
                         "/call, " + format_microseconds(total_wait_us) +
                         " across timed passes) before returning fresh outputs, stalling the CPU "
                         "and preventing full-graph capture.";
  sync_finding.recommendation = "Defer eval() / item() readbacks out of graph construction so "
                                "the full lazy DAG evaluates in one pass without mid-build syncs.";
  // Savings are per-step (averaged across timed build calls), not summed across all rounds.
  sync_finding.estimated_savings_microseconds = average_wait_us;
  sync_finding.evidence = {
      {"mid_build_blocking_waits", std::to_string(total_mid_build_waits)},
      {"mid_build_wait_per_call_us", format_microseconds(average_wait_us)},
      {"mid_build_wait_total_us", format_microseconds(total_wait_us)},
  };
  return sync_finding;
}

AdvisorFinding build_host_build_bottleneck_finding(const PlanAdvisorContext& advisor_context,
                                                 double build_median_us,
                                                 double gpu_reference_us) {
  const double ratio = build_median_us / gpu_reference_us;
  AdvisorFinding build_finding;
  build_finding.rule_id = "host_graph_build_bottleneck";
  build_finding.category = "host_overhead";
  build_finding.severity = classify_savings_severity(
      build_median_us * 0.75, gpu_reference_us + build_median_us, 0);
  const std::string top_spans =
      summarize_top_host_spans(advisor_context.graph_build_passes, build_finding.evidence);
  build_finding.title = "Host graph construction (" + format_microseconds(build_median_us) +
                        ") is " + format_percent_ratio(ratio) + " of GPU compute";
  build_finding.summary = "Median host graph build takes " + format_microseconds(build_median_us) +
                          " alongside " + format_microseconds(gpu_reference_us) +
                          " of GPU execution" +
                          (top_spans.empty() ? "." : " (top host spans: " + top_spans + ").");
  build_finding.recommendation = "Overlap or eliminate host-side work (async storage prefetch, "
                                 "host-side memoization, or early async_eval pipelining) before "
                                 "micro-optimizing GPU kernels.";
  build_finding.estimated_savings_microseconds = build_median_us * 0.75;
  build_finding.evidence["graph_build_median_us"] = format_microseconds(build_median_us);
  build_finding.evidence["gpu_reference_us"] = format_microseconds(gpu_reference_us);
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
  for (const GraphBuildPass& pass : advisor_context.graph_build_passes) {
    if (is_timed_build_pass(pass.pass_name)) {
      total_mid_build_waits += pass.mid_build_blocking_wait_count;
      total_mid_build_wait_us += pass.mid_build_blocking_wait_microseconds;
      total_timed_calls += static_cast<int>(pass.call_microseconds.size());
    }
  }
  if (total_mid_build_waits > 0) {
    const double per_call_wait_us = total_timed_calls > 0
        ? total_mid_build_wait_us / static_cast<double>(total_timed_calls)
        : total_mid_build_wait_us;
    findings.push_back(
        build_mid_graph_sync_finding(total_mid_build_waits, per_call_wait_us,
                                     total_mid_build_wait_us));
  }

  const double build_median_us = compute_median_graph_build_us(advisor_context.graph_build_passes);
  const double gpu_reference_us = advisor_context.total_reference_microseconds;
  if (build_median_us < HOST_BUILD_MIN_MICROSECONDS || gpu_reference_us <= 0.0 ||
      build_median_us <= HOST_BUILD_TO_GPU_RATIO_THRESHOLD * gpu_reference_us) {
    return;
  }
  findings.push_back(
      build_host_build_bottleneck_finding(advisor_context, build_median_us, gpu_reference_us));
}

} // namespace mlx_perf
