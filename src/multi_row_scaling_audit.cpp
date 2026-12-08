#include "multi_row_scaling_audit.h"

#include "measurement_document.h"
#include "plan_advisor_record.h"
#include "text_format.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace mlx_perf {
namespace {

constexpr double LINEAR_REREAD_RATIO_THRESHOLD = 1.40;
constexpr double FALLBACK_NODE_GROWTH_THRESHOLD = 0.25;
constexpr double MIN_GROUP_BASE_MICROSECONDS = 20.0;

// Normalizes shapes like "[1, 4, 2048]" to their trailing feature width "2048"
// so M=1 ([1, 1, D]) matches M=k ([1, k, D]).
std::string extract_output_width(const std::string& shape_string) {
  const std::size_t close_pos = shape_string.rfind(']');
  const std::size_t comma_pos = shape_string.rfind(',');
  if (close_pos == std::string::npos) {
    return shape_string;
  }
  const std::size_t start = comma_pos == std::string::npos ? 1 : comma_pos + 1;
  if (start >= close_pos) {
    return shape_string;
  }
  std::string width = shape_string.substr(start, close_pos - start);
  const std::size_t first_non_space = width.find_first_not_of(" \t");
  if (first_non_space == std::string::npos) {
    return "";
  }
  const std::size_t last_non_space = width.find_last_not_of(" \t");
  return width.substr(first_non_space, last_non_space - first_non_space + 1);
}

double read_number(const JsonValue& object, const std::string& key, double fallback = 0.0) {
  const JsonValue* field = object.find(key);
  return (field != nullptr && field->is_number()) ? field->as_number() : fallback;
}

std::string read_string(const JsonValue& object, const std::string& key) {
  const JsonValue* field = object.find(key);
  return (field != nullptr && field->is_string()) ? field->as_string() : "";
}

struct NormalizedGroupStats {
  int node_count = 0;
  double compute_us = 0.0;
  bool is_memory_bound_or_custom = false;
  bool is_gather_or_moe = false;
};

using NormalizedGroupKey = std::tuple<std::string, std::string, std::string>;

std::map<NormalizedGroupKey, NormalizedGroupStats> collect_normalized_groups(
    const JsonValue& document) {
  std::map<NormalizedGroupKey, NormalizedGroupStats> groups;
  const JsonValue* totals = document.find("operation_totals");
  if (totals == nullptr || !totals->is_array()) {
    return groups;
  }
  for (const JsonValue& entry : totals->as_array()) {
    if (!entry.is_object()) {
      continue;
    }
    const std::string op_name = read_string(entry, "op_name");
    const std::string kernel_name = read_string(entry, "kernel_name");
    const std::string width = extract_output_width(read_string(entry, "output_shape"));
    NormalizedGroupStats& stats = groups[{op_name, kernel_name, width}];
    stats.node_count += static_cast<int>(read_number(entry, "node_count"));
    stats.compute_us += read_number(entry, "total_compute_us",
                                    read_number(entry, "total_serial_duration_us"));
    const JsonValue* work = entry.find("data_and_arithmetic");
    const std::string limited_by =
        (work != nullptr && work->is_object()) ? read_string(*work, "limited_by") : "";
    if (op_name == "CustomKernel" || !kernel_name.empty() || limited_by == "data_movement") {
      stats.is_memory_bound_or_custom = true;
    }
    if (op_name == "GatherQmm" || op_name == "GatherMM" ||
        kernel_name.find("moe") != std::string::npos) {
      stats.is_gather_or_moe = true;
    }
  }
  return groups;
}

std::string format_ratio(double ratio) {
  char formatted[24];
  std::snprintf(formatted, sizeof(formatted), "%.2fx", ratio);
  return formatted;
}

void append_linear_reread_findings(const MultiRowAuditOptions& options,
                                   MultiRowScalingAuditResult& audit_result) {
  for (const MultiRowGroupScaling& group : audit_result.scaled_groups) {
    if (options.wide_row_count > 4 || !group.has_scaling_ratio ||
        !group.is_memory_bound_or_custom ||
        group.base_compute_microseconds < MIN_GROUP_BASE_MICROSECONDS ||
        group.scaling_ratio <= LINEAR_REREAD_RATIO_THRESHOLD) {
      continue;
    }
    AdvisorFinding reread_finding;
    const std::string family = group.kernel_name.empty() ? group.op_name : group.kernel_name;
    reread_finding.rule_id = "linear_weight_reread_scaling";
    reread_finding.category = "multi_row_scaling";
    reread_finding.severity = AdvisorSeverity::high_impact;
    reread_finding.title = family + " scales " + format_ratio(group.scaling_ratio) +
                           " from M=" + std::to_string(options.base_row_count) + " to M=" +
                           std::to_string(options.wide_row_count);
    reread_finding.summary = family + " (width " + group.output_width + ") jumped from " +
                             format_microseconds(group.base_compute_microseconds) + " to " +
                             format_microseconds(group.wide_compute_microseconds) +
                             " (" + format_ratio(group.scaling_ratio) +
                             "), indicating per-row DRAM weight re-reads instead of shared loads.";
    reread_finding.recommendation = "Share loaded weight tiles across all M rows inside registers/"
                                    "threadgroup SRAM rather than dispatching grid.z = M.";
    reread_finding.estimated_savings_microseconds =
        std::max(0.0, group.wide_compute_microseconds - group.base_compute_microseconds * 1.15);
    reread_finding.evidence = {
        {"op_family", family},
        {"output_width", group.output_width},
        {"scaling_ratio", format_ratio(group.scaling_ratio)},
        {"base_compute_us", format_microseconds(group.base_compute_microseconds)},
        {"wide_compute_us", format_microseconds(group.wide_compute_microseconds)},
    };
    audit_result.findings.push_back(std::move(reread_finding));
  }
}

void append_fallback_finding(const MultiRowAuditOptions& options,
                             MultiRowScalingAuditResult& audit_result) {
  if (audit_result.node_count_growth_ratio <= FALLBACK_NODE_GROWTH_THRESHOLD ||
      audit_result.vanished_custom_kernels.empty()) {
    return;
  }
  AdvisorFinding fallback_finding;
  fallback_finding.rule_id = "multi_row_kernel_fallback";
  fallback_finding.category = "multi_row_scaling";
  fallback_finding.severity = AdvisorSeverity::high_impact;
  fallback_finding.title = "Multi-row fallback expanded graph by +" +
                           std::to_string(audit_result.node_count_delta) + " nodes (" +
                           std::to_string(audit_result.vanished_custom_kernels.size()) +
                           " fused kernel(s) vanished)";
  fallback_finding.summary = "Executed nodes grew from " +
                             std::to_string(audit_result.base_executed_node_count) + " (M=" +
                             std::to_string(options.base_row_count) + ") to " +
                             std::to_string(audit_result.wide_executed_node_count) + " (M=" +
                             std::to_string(options.wide_row_count) + ") after fused kernel " +
                             audit_result.vanished_custom_kernels.front() + " disappeared.";
  fallback_finding.recommendation = "Extend the fused M=1 kernel to support M<=4 batch verification "
                                    "instead of falling back to unfused composed operators.";
  fallback_finding.evidence = {
      {"vanished_kernel", audit_result.vanished_custom_kernels.front()},
      {"node_count_delta", std::to_string(audit_result.node_count_delta)},
  };
  audit_result.findings.push_back(std::move(fallback_finding));
}

void append_moe_dedup_finding(const MultiRowAuditOptions& options,
                              MultiRowScalingAuditResult& audit_result,
                              bool has_gather_or_moe) {
  if (options.wide_row_count < 2 || options.moe_top_k <= 0 ||
      options.moe_distinct_experts_in_window <= 0 || !has_gather_or_moe) {
    return;
  }
  const int total_slots = options.wide_row_count * options.moe_top_k;
  if (options.moe_distinct_experts_in_window >= total_slots) {
    return;
  }
  const double saved_fraction =
      1.0 - static_cast<double>(options.moe_distinct_experts_in_window) /
                static_cast<double>(total_slots);
  AdvisorFinding dedup_finding;
  dedup_finding.rule_id = "routed_expert_deduplication_potential";
  dedup_finding.category = "multi_row_scaling";
  dedup_finding.severity = AdvisorSeverity::warning;
  dedup_finding.title = "Routed expert deduplication can cut MoE weight reads (" +
                        std::to_string(options.moe_distinct_experts_in_window) + "/" +
                        std::to_string(total_slots) + " unique experts)";
  dedup_finding.summary = "Across M=" + std::to_string(options.wide_row_count) +
                          " rows (top_k=" + std::to_string(options.moe_top_k) + "), only " +
                          std::to_string(options.moe_distinct_experts_in_window) + " of " +
                          std::to_string(total_slots) + " expert slots are distinct.";
  dedup_finding.recommendation = "Sort/group routed expert assignments across the M-row verify "
                                 "window so duplicate experts load weights once.";
  char pct[24];
  std::snprintf(pct, sizeof(pct), "%.1f%%", saved_fraction * 100.0);
  dedup_finding.evidence = {
      {"total_row_expert_slots", std::to_string(total_slots)},
      {"distinct_experts", std::to_string(options.moe_distinct_experts_in_window)},
      {"dram_read_reduction_potential", pct},
  };
  audit_result.findings.push_back(std::move(dedup_finding));
}

void detect_reread_and_fallback_findings(const MultiRowAuditOptions& options,
                                         MultiRowScalingAuditResult& audit_result,
                                         bool has_gather_or_moe) {
  append_linear_reread_findings(options, audit_result);
  append_fallback_finding(options, audit_result);
  append_moe_dedup_finding(options, audit_result, has_gather_or_moe);
}

} // namespace

MultiRowScalingAuditResult audit_multi_row_scaling_documents(
    const JsonValue& base_document,
    const JsonValue& wide_document,
    const MultiRowAuditOptions& options) {
  if (options.base_row_count <= 0 || options.wide_row_count <= options.base_row_count) {
    throw std::invalid_argument("multi_row_scaling_audit: require 0 < base_row_count < wide_row_count");
  }
  if (!base_document.is_object() || !wide_document.is_object() ||
      base_document.find("job") == nullptr || wide_document.find("job") == nullptr) {
    throw std::invalid_argument("multi_row_scaling_audit: invalid measurement documents");
  }

  MultiRowScalingAuditResult audit_result;
  audit_result.base_row_count = options.base_row_count;
  audit_result.wide_row_count = options.wide_row_count;
  audit_result.base_executed_node_count =
      static_cast<int>(read_number(base_document.at("job"), "executed_node_count"));
  audit_result.wide_executed_node_count =
      static_cast<int>(read_number(wide_document.at("job"), "executed_node_count"));
  audit_result.node_count_delta =
      audit_result.wide_executed_node_count - audit_result.base_executed_node_count;
  if (audit_result.base_executed_node_count > 0) {
    audit_result.node_count_growth_ratio =
        static_cast<double>(audit_result.node_count_delta) /
        static_cast<double>(audit_result.base_executed_node_count);
  }

  const auto base_groups = collect_normalized_groups(base_document);
  const auto wide_groups = collect_normalized_groups(wide_document);
  std::set<NormalizedGroupKey> all_keys;
  bool has_gather_or_moe = false;
  for (const auto& [key, stats] : base_groups) {
    all_keys.insert(key);
    has_gather_or_moe |= stats.is_gather_or_moe;
  }
  for (const auto& [key, stats] : wide_groups) {
    all_keys.insert(key);
    has_gather_or_moe |= stats.is_gather_or_moe;
  }

  for (const NormalizedGroupKey& key : all_keys) {
    MultiRowGroupScaling row_group;
    row_group.op_name = std::get<0>(key);
    row_group.kernel_name = std::get<1>(key);
    row_group.output_width = std::get<2>(key);
    const auto base_it = base_groups.find(key);
    const auto wide_it = wide_groups.find(key);
    if (base_it != base_groups.end()) {
      row_group.base_node_count = base_it->second.node_count;
      row_group.base_compute_microseconds = base_it->second.compute_us;
      row_group.is_memory_bound_or_custom |= base_it->second.is_memory_bound_or_custom;
    }
    if (wide_it != wide_groups.end()) {
      row_group.wide_node_count = wide_it->second.node_count;
      row_group.wide_compute_microseconds = wide_it->second.compute_us;
      row_group.is_memory_bound_or_custom |= wide_it->second.is_memory_bound_or_custom;
    }
    row_group.node_count_delta = row_group.wide_node_count - row_group.base_node_count;
    if (row_group.base_compute_microseconds > 0.0 && row_group.wide_node_count > 0) {
      row_group.has_scaling_ratio = true;
      row_group.scaling_ratio =
          row_group.wide_compute_microseconds / row_group.base_compute_microseconds;
    }
    if (row_group.base_node_count > 0 && row_group.wide_node_count == 0 &&
        (row_group.op_name == "CustomKernel" || !row_group.kernel_name.empty())) {
      audit_result.vanished_custom_kernels.push_back(
          row_group.kernel_name.empty() ? row_group.op_name : row_group.kernel_name);
    }
    if (row_group.base_node_count == 0 && row_group.wide_node_count > 0) {
      audit_result.added_fallback_ops.push_back(row_group.op_name);
    }
    audit_result.scaled_groups.push_back(std::move(row_group));
  }

  detect_reread_and_fallback_findings(options, audit_result, has_gather_or_moe);
  return audit_result;
}

MultiRowScalingAuditResult audit_multi_row_scaling(
    const VariantMeasurement& base_measurement,
    const VariantMeasurement& wide_measurement,
    const MultiRowAuditOptions& options) {
  return audit_multi_row_scaling_documents(build_measurement_document(base_measurement),
                                           build_measurement_document(wide_measurement), options);
}

JsonValue build_multi_row_audit_record(const MultiRowScalingAuditResult& audit_result) {
  JsonValue::Array groups_json;
  for (const MultiRowGroupScaling& group : audit_result.scaled_groups) {
    groups_json.push_back(JsonValue(JsonValue::Object{
        {"op_name", json_text(group.op_name)},
        {"kernel_name", json_text(group.kernel_name)},
        {"output_width", json_text(group.output_width)},
        {"base_node_count", json_number(group.base_node_count)},
        {"wide_node_count", json_number(group.wide_node_count)},
        {"node_count_delta", json_number(group.node_count_delta)},
        {"base_compute_us", json_number(group.base_compute_microseconds)},
        {"wide_compute_us", json_number(group.wide_compute_microseconds)},
        {"scaling_ratio", group.has_scaling_ratio ? json_number(group.scaling_ratio) : JsonValue()}}));
  }
  JsonValue::Array vanished_json;
  for (const std::string& kernel_name : audit_result.vanished_custom_kernels) {
    vanished_json.push_back(json_text(kernel_name));
  }
  return JsonValue(JsonValue::Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("multi_row_scaling_audit")},
      {"base_row_count", json_number(audit_result.base_row_count)},
      {"wide_row_count", json_number(audit_result.wide_row_count)},
      {"base_executed_node_count", json_number(audit_result.base_executed_node_count)},
      {"wide_executed_node_count", json_number(audit_result.wide_executed_node_count)},
      {"node_count_delta", json_number(audit_result.node_count_delta)},
      {"node_count_growth_ratio", json_number(audit_result.node_count_growth_ratio)},
      {"vanished_custom_kernels", JsonValue(std::move(vanished_json))},
      {"scaled_groups", JsonValue(std::move(groups_json))},
      {"advisor", build_plan_advisor_record(audit_result.findings)}});
}

} // namespace mlx_perf
