#include "plan_advisor.h"

#include "advisor_grouping.h"
#include "advisor_rules/async_pipelining_rule.h"
#include "advisor_rules/buffer_donation_rule.h"
#include "advisor_rules/command_buffer_fragmentation_rule.h"
#include "advisor_rules/cross_stream_stall_rule.h"
#include "advisor_rules/data_independent_subgraph_rule.h"
#include "advisor_rules/gemm_fusion_readiness_rule.h"
#include "advisor_rules/host_stall_rule.h"
#include "advisor_rules/memory_access_path_rule.h"
#include "advisor_rules/occupancy_cliff_rule.h"
#include "advisor_rules/overlapping_slice_hoist_rule.h"
#include "advisor_rules/projection_pushdown_rule.h"
#include "advisor_rules/redundant_materialization_rule.h"
#include "advisor_rules/serial_bubble_and_spill_rule.h"
#include "advisor_rules/sibling_projection_fusion_rule.h"
#include "advisor_rules/sparse_gather_amplification_rule.h"
#include "advisor_rules/strided_copy_and_tiny_chain_rule.h"
#include "advisor_rules/topk_over_materialization_rule.h"
#include "advisor_rules/unrolled_slice_update_rule.h"
#include "advisor_rules/whole_stage_fusion_rule.h"
#include "dispatch_occupancy.h"
#include "timed_unit_work.h"

#include <algorithm>
#include <set>
#include <tuple>

namespace mlx_perf {
namespace {

constexpr double HIGH_IMPACT_SAVINGS_MICROSECONDS = 500.0;
constexpr double HIGH_IMPACT_SAVINGS_SHARE = 0.05;
constexpr std::uint64_t HIGH_IMPACT_SAVINGS_BYTES = 16ULL * 1024ULL * 1024ULL;
constexpr double WARNING_SAVINGS_MICROSECONDS = 50.0;
constexpr double WARNING_SAVINGS_SHARE = 0.01;
constexpr std::uint64_t WARNING_SAVINGS_BYTES = 1ULL * 1024ULL * 1024ULL;

int severity_rank(AdvisorSeverity severity) {
  switch (severity) {
    case AdvisorSeverity::high_impact: return 2;
    case AdvisorSeverity::warning: return 1;
    case AdvisorSeverity::info: break;
  }
  return 0;
}

void build_consumer_adjacency(const GpuTimeline& gpu_timeline,
                              std::vector<std::vector<int>>& node_position_to_consumers) {
  const int node_count = static_cast<int>(gpu_timeline.nodes.size());
  node_position_to_consumers.assign(gpu_timeline.nodes.size(), {});
  for (int consumer_position = 0; consumer_position < node_count; ++consumer_position) {
    std::set<int> seen_producers;
    for (const int producer_position : gpu_timeline.nodes[consumer_position].input_positions) {
      if (producer_position >= 0 && producer_position < node_count &&
          seen_producers.insert(producer_position).second) {
        node_position_to_consumers[producer_position].push_back(consumer_position);
      }
    }
  }
}

void normalize_finding_nodes(AdvisorFinding& finding) {
  std::sort(finding.node_positions.begin(), finding.node_positions.end());
  finding.node_positions.erase(
      std::unique(finding.node_positions.begin(), finding.node_positions.end()),
      finding.node_positions.end());
}

void deduplicate_and_sort_findings(std::vector<AdvisorFinding>& findings) {
  std::set<std::pair<std::string, std::vector<int>>> seen_finding_keys;
  std::vector<AdvisorFinding> unique_findings;
  for (AdvisorFinding& finding : findings) {
    normalize_finding_nodes(finding);
    if (seen_finding_keys.insert({finding.rule_id, finding.node_positions}).second) {
      unique_findings.push_back(std::move(finding));
    }
  }
  std::sort(unique_findings.begin(), unique_findings.end(),
            [](const AdvisorFinding& left, const AdvisorFinding& right) {
              if (left.estimated_savings_microseconds != right.estimated_savings_microseconds) {
                return left.estimated_savings_microseconds > right.estimated_savings_microseconds;
              }
              if (left.estimated_savings_bytes != right.estimated_savings_bytes) {
                return left.estimated_savings_bytes > right.estimated_savings_bytes;
              }
              if (severity_rank(left.severity) != severity_rank(right.severity)) {
                return severity_rank(left.severity) > severity_rank(right.severity);
              }
              return std::tie(left.rule_id, left.node_positions) <
                     std::tie(right.rule_id, right.node_positions);
            });
  findings = std::move(unique_findings);
}

} // namespace

std::string_view advisor_severity_name(AdvisorSeverity severity) {
  switch (severity) {
    case AdvisorSeverity::high_impact: return "high_impact";
    case AdvisorSeverity::warning: return "warning";
    case AdvisorSeverity::info: break;
  }
  return "info";
}

AdvisorSeverity classify_savings_severity(double estimated_savings_microseconds,
                                          double total_reference_microseconds,
                                          std::uint64_t estimated_savings_bytes) {
  const double savings_share = total_reference_microseconds > 0.0
      ? estimated_savings_microseconds / total_reference_microseconds
      : 0.0;
  if (estimated_savings_microseconds >= HIGH_IMPACT_SAVINGS_MICROSECONDS ||
      savings_share >= HIGH_IMPACT_SAVINGS_SHARE ||
      estimated_savings_bytes >= HIGH_IMPACT_SAVINGS_BYTES) {
    return AdvisorSeverity::high_impact;
  }
  if (estimated_savings_microseconds >= WARNING_SAVINGS_MICROSECONDS ||
      savings_share >= WARNING_SAVINGS_SHARE ||
      estimated_savings_bytes >= WARNING_SAVINGS_BYTES) {
    return AdvisorSeverity::warning;
  }
  return AdvisorSeverity::info;
}

const std::vector<GraphBuildPass>& empty_graph_build_passes() {
  static const std::vector<GraphBuildPass> empty_passes;
  return empty_passes;
}

const SubmissionRecord& empty_submission_record() {
  static const SubmissionRecord empty_record;
  return empty_record;
}

PlanAdvisorContext build_plan_advisor_context(
    const CapturedGraph& timeline_graph,
    const GpuTimeline& gpu_timeline,
    const RunTelemetry& serial_telemetry,
    const JobTotals& job_totals,
    const MachineCeilings& machine_ceilings,
    const std::vector<OperationTotal>& operation_totals,
    const std::vector<GraphBuildPass>& graph_build_passes,
    const SubmissionRecord& unsplit_submission_record) {
  PlanAdvisorContext context{timeline_graph, gpu_timeline, serial_telemetry,
                             job_totals, machine_ceilings, operation_totals,
                             graph_build_passes, unsplit_submission_record,
                             {}, {}, {}, {}, {}, {}, 0.0};
  build_consumer_adjacency(gpu_timeline, context.node_position_to_consumers);
  const std::size_t node_count = gpu_timeline.nodes.size();
  const int gpu_core_count = serial_telemetry.gpu_device_facts.gpu_core_count;
  context.node_position_to_cost_microseconds.resize(node_count, 0.0);
  context.node_position_to_lowest_core_coverage.resize(node_count, -1.0);
  context.node_position_to_launch_count.resize(node_count, -1);
  context.node_position_to_work_judgement.resize(node_count);
  context.node_position_to_profile.resize(node_count);

  double summed_cost_microseconds = 0.0;
  for (std::size_t node_position = 0; node_position < node_count; ++node_position) {
    const GraphNode* graph_node = gpu_timeline.nodes[node_position].node;
    const NodeTelemetry* serial_node = graph_node != nullptr
        ? find_attributed_node(serial_telemetry, node_position, graph_node->op_name)
        : nullptr;
    const WorkJudgement judgement =
        judge_node(gpu_timeline, node_position, serial_telemetry, machine_ceilings);
    const NodeExecutionProfile profile = build_node_execution_profile(
        gpu_timeline, node_position, serial_node, judgement, gpu_core_count);
    context.node_position_to_work_judgement[node_position] = judgement;
    context.node_position_to_profile[node_position] = profile;
    context.node_position_to_cost_microseconds[node_position] = profile.cost_microseconds;
    context.node_position_to_lowest_core_coverage[node_position] = profile.lowest_core_coverage;
    context.node_position_to_launch_count[node_position] = profile.launch_count;
    summed_cost_microseconds += profile.cost_microseconds;
  }
  context.total_reference_microseconds = gpu_timeline.measured_gpu_compute_microseconds > 0.0
      ? gpu_timeline.measured_gpu_compute_microseconds
      : summed_cost_microseconds;
  return context;
}

std::vector<AdvisorFinding> run_plan_advisor(const PlanAdvisorContext& advisor_context) {
  std::vector<AdvisorFinding> findings;
  if (!advisor_context.gpu_timeline.nodes.empty()) {
    evaluate_projection_pushdown_rule(advisor_context, findings);
    evaluate_sibling_projection_fusion_rule(advisor_context, findings);
    evaluate_whole_stage_fusion_rule(advisor_context, findings);
    evaluate_redundant_materialization_rule(advisor_context, findings);
    evaluate_topk_over_materialization_rule(advisor_context, findings);
    evaluate_sparse_gather_amplification_rule(advisor_context, findings);
    evaluate_serial_bubble_and_spill_rule(advisor_context, findings);
    evaluate_overlapping_slice_hoist_rule(advisor_context, findings);
    evaluate_memory_access_path_rule(advisor_context, findings);
    evaluate_buffer_donation_rule(advisor_context, findings);
    evaluate_unrolled_slice_update_rule(advisor_context, findings);
    evaluate_data_independent_subgraph_rule(advisor_context, findings);
    evaluate_strided_copy_and_tiny_chain_rule(advisor_context, findings);
    evaluate_occupancy_cliff_rule(advisor_context, findings);
    evaluate_gemm_fusion_readiness_rule(advisor_context, findings);
    evaluate_cross_stream_stall_rule(advisor_context, findings);
  }
  evaluate_host_stall_rule(advisor_context, findings);
  evaluate_async_pipelining_rule(advisor_context, findings);
  evaluate_command_buffer_fragmentation_rule(advisor_context, findings);
  for (AdvisorFinding& finding : findings) {
    if (finding.kernel_family.empty()) {
      finding.kernel_family = derive_finding_kernel_family(finding, &advisor_context.gpu_timeline);
    }
  }
  deduplicate_and_sort_findings(findings);
  return findings;
}

std::vector<AdvisorFinding> analyze_measurement_plan(
    const CapturedGraph& timeline_graph,
    const GpuTimeline& gpu_timeline,
    const RunTelemetry& serial_telemetry,
    const JobTotals& job_totals,
    const MachineCeilings& machine_ceilings,
    const std::vector<GraphBuildPass>& graph_build_passes,
    const SubmissionRecord& unsplit_submission_record) {
  const std::vector<OperationTotal> operation_totals =
      compute_operation_totals(gpu_timeline, serial_telemetry, machine_ceilings);
  const PlanAdvisorContext advisor_context = build_plan_advisor_context(
      timeline_graph, gpu_timeline, serial_telemetry, job_totals, machine_ceilings,
      operation_totals, graph_build_passes, unsplit_submission_record);
  return run_plan_advisor(advisor_context);
}

} // namespace mlx_perf
