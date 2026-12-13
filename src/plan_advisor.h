#pragma once

// Plan Advisor: one concern only — run deterministic, cost-based analysis rules
// over a measured MLX execution DAG and rank actionable optimization findings
// by estimated GPU time and memory traffic savings (#75). Pure: no GPU, no files.

#include "advisor_foundations.h"
#include "gpu_timeline.h"
#include "graph_build_timer.h"
#include "graph_model.h"
#include "job_totals.h"
#include "machine_ceilings.h"
#include "operation_totals.h"
#include "submission_recorder.h"
#include "telemetry.h"
#include "work_limits.h"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

enum class AdvisorSeverity {
  info,
  warning,
  high_impact,
};

std::string_view advisor_severity_name(AdvisorSeverity severity);

struct AdvisorFinding {
  std::string rule_id;
  std::string category;
  // Op or kernel family this finding applies to, used to group repeated findings (#96).
  std::string kernel_family;
  AdvisorSeverity severity = AdvisorSeverity::info;
  std::string title;
  std::string summary;
  std::string recommendation;
  // Positions into GpuTimeline::nodes participating in this finding.
  std::vector<int> node_positions;
  double estimated_savings_microseconds = 0.0;
  std::uint64_t estimated_savings_bytes = 0;
  // Deterministic key-value evidence explaining why the rule fired.
  std::map<std::string, std::string> evidence;
};

// Precomputed DAG adjacency and per-node cost/occupancy summaries shared across
// all advisor rules so each rule runs in linear time without redoing joins.
struct PlanAdvisorContext {
  const CapturedGraph& timeline_graph;
  const GpuTimeline& gpu_timeline;
  const RunTelemetry& serial_telemetry;
  const JobTotals& job_totals;
  const MachineCeilings& machine_ceilings;
  const std::vector<OperationTotal>& operation_totals;
  const std::vector<GraphBuildPass>& graph_build_passes;
  const SubmissionRecord& unsplit_submission_record;

  std::vector<std::vector<int>> node_position_to_consumers;
  std::vector<double> node_position_to_cost_microseconds;
  // Lowest gpu_core_coverage across a node's launches; negative when unknown or no launches.
  std::vector<double> node_position_to_lowest_core_coverage;
  // Kernel launch count from the serial pass; -1 when the serial pass did not match.
  std::vector<int> node_position_to_launch_count;
  std::vector<WorkJudgement> node_position_to_work_judgement;
  // Grounded per-node semantics, cost provenance, stats completeness, and dispatch bounds.
  std::vector<NodeExecutionProfile> node_position_to_profile;
  // Total reference execution time (GPU compute in per_node runs, else serial total).
  double total_reference_microseconds = 0.0;
};

const std::vector<GraphBuildPass>& empty_graph_build_passes();
const SubmissionRecord& empty_submission_record();

// Precomputes DAG consumer lists, per-node costs, launch occupancy and work
// judgements for every node in `gpu_timeline`.
PlanAdvisorContext build_plan_advisor_context(
    const CapturedGraph& timeline_graph,
    const GpuTimeline& gpu_timeline,
    const RunTelemetry& serial_telemetry,
    const JobTotals& job_totals,
    const MachineCeilings& machine_ceilings,
    const std::vector<OperationTotal>& operation_totals,
    const std::vector<GraphBuildPass>& graph_build_passes = empty_graph_build_passes(),
    const SubmissionRecord& unsplit_submission_record = empty_submission_record());

// Assigns a consistent severity tier from estimated time and memory savings.
AdvisorSeverity classify_savings_severity(double estimated_savings_microseconds,
                                          double total_reference_microseconds,
                                          std::uint64_t estimated_savings_bytes);

// Executes all registered advisor rules, deduplicates identical findings, and
// sorts descending by estimated time savings, then memory savings.
std::vector<AdvisorFinding> run_plan_advisor(const PlanAdvisorContext& advisor_context);

// Convenience entry point for callers that have raw measurement components but
// have not yet computed operation totals or an advisor context.
std::vector<AdvisorFinding> analyze_measurement_plan(
    const CapturedGraph& timeline_graph,
    const GpuTimeline& gpu_timeline,
    const RunTelemetry& serial_telemetry,
    const JobTotals& job_totals,
    const MachineCeilings& machine_ceilings,
    const std::vector<GraphBuildPass>& graph_build_passes = empty_graph_build_passes(),
    const SubmissionRecord& unsplit_submission_record = empty_submission_record());

} // namespace mlx_perf
