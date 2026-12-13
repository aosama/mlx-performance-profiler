#pragma once

// Logical Plan Lifter: one concern only — translate a measured MLX execution
// DAG (via PlanAdvisorContext) into a relational / SQL EXPLAIN ANALYZE plan
// tree with workload phase classification, row cardinality, GPU cost, bytes
// moved, and linked Plan Advisor annotations (#88). Pure: no GPU, no files.

#include "plan_advisor.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

enum class WorkloadPhase {
  batch_prefill,
  single_row_decode,
  mixed,
  generic,
};

enum class LogicalOperatorKind {
  row_map,
  parallel_projection_scan,
  sequence_window_join,
  row_filter,
  streaming_reduction,
  cross_axis_join,
  view,
};

struct LogicalPlanAnnotation {
  std::string rule_id;
  AdvisorSeverity severity = AdvisorSeverity::info;
  std::string title;
};

struct LogicalPlanNode {
  int logical_id = 0;
  // Immediate consumer logical node in the EXPLAIN tree, or -1 for a root.
  int parent_logical_id = -1;
  int depth = 0;
  LogicalOperatorKind kind = LogicalOperatorKind::row_map;
  std::string relational_label;
  std::string relational_description;
  std::string primitive_summary;
  // Backing positions into GpuTimeline::nodes for graph highlighting.
  std::vector<int> node_positions;
  // Inferred sequence/row cardinality; -1 when not applicable or unknown.
  std::int64_t rows_in = -1;
  std::int64_t rows_out = -1;
  double gpu_time_microseconds = 0.0;
  std::uint64_t bytes_moved = 0;
  std::vector<LogicalPlanAnnotation> advisor_annotations;
};

struct LogicalPlan {
  WorkloadPhase workload_phase = WorkloadPhase::generic;
  std::string workload_summary;
  std::size_t physical_node_count = 0;
  std::vector<LogicalPlanNode> nodes;
};

std::string_view workload_phase_name(WorkloadPhase workload_phase);
std::string_view logical_operator_kind_name(LogicalOperatorKind operator_kind);

// Lifts the executed DAG in `advisor_context` into a deterministic relational
// execution plan and attaches matching Plan Advisor findings directly to the
// logical nodes they optimize.
LogicalPlan lift_logical_plan(const PlanAdvisorContext& advisor_context,
                              const std::vector<AdvisorFinding>& advisor_findings);

// Formats a concise indented EXPLAIN ANALYZE tree (Spark / Postgres style)
// using either relational SQL labels or raw MLX primitive summaries.
std::string format_explain_text(const LogicalPlan& logical_plan,
                                bool use_relational_names = true);

} // namespace mlx_perf
