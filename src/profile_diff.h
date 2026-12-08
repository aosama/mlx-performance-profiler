#pragma once

// Profile diff analyzer (#74): one concern only — compare two schema-v2
// measurement JSON documents (baseline vs candidate) into top-level deltas,
// grouped op/kernel deltas, advisor-finding diffs, and regression verdicts.
// Pure: no GPU.

#include "json_value.h"

#include <string>
#include <vector>

namespace mlx_perf {

enum class ProfileDiffVerdict { faster, unchanged, regressed };

struct ProfileDiffThresholds {
  double relative_change_threshold = 0.03;
  double absolute_microseconds_threshold = 25.0;
};

struct MetricDelta {
  double baseline_value = 0.0;
  double candidate_value = 0.0;
  double delta_value = 0.0;
  double relative_change = 0.0;
  bool has_relative_change = false;
  ProfileDiffVerdict verdict = ProfileDiffVerdict::unchanged;
};

struct OperationGroupDiff {
  std::string op_name;
  std::string kernel_name;
  std::string output_shape;
  std::string output_dtype;
  bool present_in_baseline = false;
  bool present_in_candidate = false;
  int baseline_node_count = 0;
  int candidate_node_count = 0;
  int node_count_delta = 0;
  double baseline_compute_microseconds = 0.0;
  double candidate_compute_microseconds = 0.0;
  double delta_microseconds = 0.0;
  double relative_change = 0.0;
  bool has_relative_change = false;
  double baseline_data_movement_share = -1.0;
  double candidate_data_movement_share = -1.0;
  double baseline_arithmetic_share = -1.0;
  double candidate_arithmetic_share = -1.0;
  ProfileDiffVerdict verdict = ProfileDiffVerdict::unchanged;
};

struct AdvisorFindingKey {
  std::string rule_id;
  std::string title;
  std::string severity;
  double estimated_savings_microseconds = 0.0;
};

struct ProfileDiffResult {
  std::string baseline_variant_name;
  std::string candidate_variant_name;
  ProfileDiffThresholds thresholds;
  ProfileDiffVerdict overall_verdict = ProfileDiffVerdict::unchanged;
  MetricDelta job_wall_microseconds;
  MetricDelta gpu_execution_microseconds;
  MetricDelta cross_stream_stall_microseconds;
  int baseline_executed_node_count = 0;
  int candidate_executed_node_count = 0;
  int executed_node_count_delta = 0;
  int baseline_command_buffer_count = 0;
  int candidate_command_buffer_count = 0;
  int command_buffer_count_delta = 0;
  std::vector<OperationGroupDiff> operation_groups;
  std::vector<OperationGroupDiff> regressed_groups;
  std::vector<OperationGroupDiff> improved_groups;
  std::vector<AdvisorFindingKey> resolved_findings;
  std::vector<AdvisorFindingKey> persisting_findings;
  std::vector<AdvisorFindingKey> new_findings;
};

const char* profile_diff_verdict_name(ProfileDiffVerdict verdict);

// Compares two parsed schema_version == 2 measurement documents.
// Throws std::invalid_argument on unsupported schema version or missing job fields.
ProfileDiffResult diff_measurement_documents(const JsonValue& baseline_document,
                                             const JsonValue& candidate_document,
                                             const ProfileDiffThresholds& thresholds = {});

// Convenience file loader wrapping parse_json_file + diff_measurement_documents.
ProfileDiffResult diff_measurement_files(const std::string& baseline_json_path,
                                         const std::string& candidate_json_path,
                                         const ProfileDiffThresholds& thresholds = {});

} // namespace mlx_perf
