#include "advisor_rules/async_pipelining_rule.h"

#include "sample_statistics.h"
#include "text_format.h"

#include <algorithm>
#include <string>

namespace mlx_perf {
namespace {

constexpr std::size_t DEEP_GRAPH_MIN_NODES = 200;
constexpr double PIPELINE_MIN_BUILD_MICROSECONDS = 1000.0;
constexpr double PIPELINE_MIN_WALL_SHARE = 0.05;

bool is_timed_pass(const std::string& pass_name) {
  return pass_name == "job_wall" || pass_name == "timeline" || pass_name == "serial" ||
         pass_name == "gpu_span";
}

AdvisorFinding build_partial_graph_finding(std::size_t executed_node_count,
                                           int mid_build_command_buffers,
                                           int total_timed_calls) {
  const int per_call_buffers = total_timed_calls > 0
      ? (mid_build_command_buffers + total_timed_calls / 2) / total_timed_calls
      : mid_build_command_buffers;
  AdvisorFinding partial_finding;
  partial_finding.rule_id = "partial_graph_mid_build_submission";
  partial_finding.category = "measurement_integrity";
  partial_finding.severity = AdvisorSeverity::info;
  partial_finding.title = "Mid-build GPU submission (" + std::to_string(per_call_buffers) +
                          " command buffer(s)/call) — graph capture covers trailing suffix only";
  partial_finding.summary = "The graph callback submitted " + std::to_string(per_call_buffers) +
                            " GPU command buffer(s)/call (" +
                            std::to_string(mid_build_command_buffers) +
                            " across timed passes) before returning fresh outputs, so "
                            "executed_node_count (" +
                            std::to_string(executed_node_count) +
                            ") and measured_gpu_execution_us observe only the unevaluated tail.";
  partial_finding.recommendation = "When intentional mid-build async_eval pipelining is active, "
                                   "use mlx_perf_compare_procedures or RoundProfiler for honest "
                                   "whole-step timing rather than comparing partial-graph GPU sums.";
  partial_finding.evidence = {
      {"executed_node_count", std::to_string(executed_node_count)},
      {"mid_build_command_buffers", std::to_string(mid_build_command_buffers)},
      {"mid_build_command_buffers_per_call", std::to_string(per_call_buffers)},
  };
  return partial_finding;
}

AdvisorFinding build_early_pipelining_finding(const PlanAdvisorContext& advisor_context,
                                              double build_median_us,
                                              double job_wall_us) {
  const std::size_t node_count = advisor_context.gpu_timeline.nodes.size();
  AdvisorFinding pipeline_finding;
  pipeline_finding.rule_id = "early_async_eval_pipelining";
  pipeline_finding.category = "host_gpu_pipelining";
  pipeline_finding.severity = classify_savings_severity(
      build_median_us, std::max(job_wall_us, advisor_context.total_reference_microseconds), 0);
  pipeline_finding.title = "Deep graph (" + std::to_string(node_count) + " nodes) spends " +
                           format_microseconds(build_median_us) + " in un-overlapped host build";
  pipeline_finding.summary = "The entire " + std::to_string(node_count) +
                             "-node graph is constructed in " +
                             format_microseconds(build_median_us) +
                             " before submitting any GPU work, leaving the GPU idle during host "
                             "graph construction.";
  pipeline_finding.recommendation = "Insert a non-blocking async_eval every 6-10 layers (~150-250 "
                                    "nodes) during graph construction so GPU execution overlaps "
                                    "with host graph build and command encoding (up to ~" +
                                    format_microseconds(build_median_us) + " wall savings).";
  pipeline_finding.estimated_savings_microseconds = build_median_us;
  pipeline_finding.evidence = {
      {"executed_node_count", std::to_string(node_count)},
      {"graph_build_median_us", format_microseconds(build_median_us)},
      {"job_wall_median_us", format_microseconds(job_wall_us)},
  };
  return pipeline_finding;
}

} // namespace

void evaluate_async_pipelining_rule(const PlanAdvisorContext& advisor_context,
                                    std::vector<AdvisorFinding>& findings) {
  if (advisor_context.graph_build_passes.empty()) {
    return;
  }
  int mid_build_command_buffers = 0;
  std::vector<double> build_call_samples;
  for (const GraphBuildPass& pass : advisor_context.graph_build_passes) {
    if (!is_timed_pass(pass.pass_name)) {
      continue;
    }
    mid_build_command_buffers += pass.mid_build_command_buffer_count;
    build_call_samples.insert(build_call_samples.end(), pass.call_microseconds.begin(),
                              pass.call_microseconds.end());
  }
  if (mid_build_command_buffers > 0) {
    findings.push_back(build_partial_graph_finding(
        advisor_context.gpu_timeline.nodes.size(), mid_build_command_buffers,
        static_cast<int>(build_call_samples.size())));
    return;
  }
  if (build_call_samples.empty() ||
      advisor_context.gpu_timeline.nodes.size() < DEEP_GRAPH_MIN_NODES) {
    return;
  }
  const double build_median_us = summarize_samples(build_call_samples).median;
  const double job_wall_us = advisor_context.job_totals.job_wall_microseconds;
  const double threshold_us =
      std::max(PIPELINE_MIN_BUILD_MICROSECONDS, PIPELINE_MIN_WALL_SHARE * job_wall_us);
  if (build_median_us >= threshold_us) {
    findings.push_back(build_early_pipelining_finding(advisor_context, build_median_us, job_wall_us));
  }
}

} // namespace mlx_perf
