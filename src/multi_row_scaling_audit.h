#pragma once

// Multi-row batch/verify scaling audit (#79): one concern only — compare a
// base-row capture (typically M=1) against a multi-row capture (M=k) to detect
// linear weight re-reads (grid.z=M), multi-row fused kernel fallbacks, and
// routed-expert deduplication potential. Pure: no GPU.

#include "json_value.h"
#include "measurement_session.h"
#include "plan_advisor.h"

#include <string>
#include <vector>

namespace mlx_perf {

struct MultiRowGroupScaling {
  std::string op_name;
  std::string kernel_name;
  std::string output_width;
  int base_node_count = 0;
  int wide_node_count = 0;
  int node_count_delta = 0;
  double base_compute_microseconds = 0.0;
  double wide_compute_microseconds = 0.0;
  double scaling_ratio = 0.0;
  bool has_scaling_ratio = false;
  bool is_memory_bound_or_custom = false;
};

struct MultiRowAuditOptions {
  int base_row_count = 1;
  int wide_row_count = 4;
  // Optional MoE routed-expert metadata across the M-row window (#79 comment).
  int moe_top_k = 0;
  int moe_distinct_experts_in_window = 0;
};

struct MultiRowScalingAuditResult {
  int base_row_count = 1;
  int wide_row_count = 4;
  int base_executed_node_count = 0;
  int wide_executed_node_count = 0;
  int node_count_delta = 0;
  double node_count_growth_ratio = 0.0;
  std::vector<std::string> vanished_custom_kernels;
  std::vector<std::string> added_fallback_ops;
  std::vector<MultiRowGroupScaling> scaled_groups;
  std::vector<AdvisorFinding> findings;
};

// Audits two parsed schema-v2 measurement JSON documents labeled with M_base and M_wide.
MultiRowScalingAuditResult audit_multi_row_scaling_documents(
    const JsonValue& base_document,
    const JsonValue& wide_document,
    const MultiRowAuditOptions& options = {});

// Audits two live in-memory VariantMeasurements directly.
MultiRowScalingAuditResult audit_multi_row_scaling(
    const VariantMeasurement& base_measurement,
    const VariantMeasurement& wide_measurement,
    const MultiRowAuditOptions& options = {});

// Serializes a MultiRowScalingAuditResult to JSON.
JsonValue build_multi_row_audit_record(const MultiRowScalingAuditResult& audit_result);

} // namespace mlx_perf
