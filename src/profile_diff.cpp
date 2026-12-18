#include "profile_diff.h"

#include "measurement_document.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace mlx_perf {
namespace {

using GroupTupleKey = std::tuple<std::string, std::string, std::string, std::string>;

double read_optional_number(const JsonValue& object, const std::string& key, double fallback = 0.0) {
  const JsonValue* field = object.find(key);
  if (field == nullptr || !field->is_number()) {
    return fallback;
  }
  return field->as_number();
}

std::string read_optional_string(const JsonValue& object, const std::string& key,
                                 const std::string& fallback = "") {
  const JsonValue* field = object.find(key);
  if (field == nullptr || !field->is_string()) {
    return fallback;
  }
  return field->as_string();
}

void validate_measurement_document(const JsonValue& document, const char* side_label) {
  if (!document.is_object()) {
    throw std::invalid_argument(std::string(side_label) + ": measurement document must be an object");
  }
  const JsonValue* version_field = document.find("schema_version");
  if (version_field == nullptr || !version_field->is_number() ||
      static_cast<int>(version_field->as_number()) != MEASUREMENT_SCHEMA_VERSION) {
    throw std::invalid_argument(std::string(side_label) + ": expected schema_version " +
                                std::to_string(MEASUREMENT_SCHEMA_VERSION));
  }
  const JsonValue* job_field = document.find("job");
  if (job_field == nullptr || !job_field->is_object()) {
    throw std::invalid_argument(std::string(side_label) + ": missing 'job' object");
  }
}

ProfileDiffVerdict classify_delta_verdict(double baseline_value,
                                          double candidate_value,
                                          const ProfileDiffThresholds& thresholds) {
  const double delta = candidate_value - baseline_value;
  if (std::abs(delta) < thresholds.absolute_microseconds_threshold) {
    return ProfileDiffVerdict::unchanged;
  }
  if (baseline_value > 0.0 &&
      std::abs(delta / baseline_value) < thresholds.relative_change_threshold) {
    return ProfileDiffVerdict::unchanged;
  }
  return delta < 0.0 ? ProfileDiffVerdict::faster : ProfileDiffVerdict::regressed;
}

MetricDelta build_metric_delta(double baseline_value,
                               double candidate_value,
                               const ProfileDiffThresholds& thresholds) {
  MetricDelta delta;
  delta.baseline_value = baseline_value;
  delta.candidate_value = candidate_value;
  delta.delta_value = candidate_value - baseline_value;
  if (baseline_value > 0.0) {
    delta.has_relative_change = true;
    delta.relative_change = delta.delta_value / baseline_value;
  }
  delta.verdict = classify_delta_verdict(baseline_value, candidate_value, thresholds);
  return delta;
}

double read_job_wall_median_us(const JsonValue& job_object) {
  // Schema v2 stores job_wall_us as {median, min, max, samples}; accept the
  // legacy flat job_wall_median_us only when job_wall_us is absent.
  const JsonValue* wall_object = job_object.find("job_wall_us");
  if (wall_object != nullptr && wall_object->is_object()) {
    return read_optional_number(*wall_object, "median");
  }
  return read_optional_number(job_object, "job_wall_median_us");
}

std::string read_output_shape(const JsonValue& entry) {
  // Schema v2 stores operation_totals[].output_shape as an integer array;
  // format it as [d0, d1, ...] while still reading legacy string shapes.
  const JsonValue* shape_field = entry.find("output_shape");
  if (shape_field == nullptr) {
    return "";
  }
  if (shape_field->is_string()) {
    return shape_field->as_string();
  }
  if (!shape_field->is_array()) {
    return "";
  }
  std::string formatted = "[";
  const auto& dimensions = shape_field->as_array();
  for (std::size_t dimension_index = 0; dimension_index < dimensions.size(); ++dimension_index) {
    if (dimension_index > 0) {
      formatted += ", ";
    }
    if (dimensions[dimension_index].is_number()) {
      formatted += std::to_string(static_cast<long long>(dimensions[dimension_index].as_number()));
    }
  }
  formatted += "]";
  return formatted;
}

int read_command_buffer_count(const JsonValue& job_object) {
  const JsonValue* cb_object = job_object.find("command_buffers");
  if (cb_object != nullptr && cb_object->is_object()) {
    const JsonValue* count_field = cb_object->find("observed_command_buffer_count");
    if (count_field != nullptr && count_field->is_number()) {
      return static_cast<int>(count_field->as_number());
    }
  }
  return static_cast<int>(read_optional_number(job_object, "observed_command_buffer_count", 0.0));
}

struct ParsedOpTotal {
  int node_count = 0;
  double compute_us = 0.0;
  double data_movement_share = -1.0;
  double arithmetic_share = -1.0;
};

std::map<GroupTupleKey, ParsedOpTotal> parse_operation_totals(const JsonValue& document) {
  std::map<GroupTupleKey, ParsedOpTotal> groups;
  const JsonValue* totals_field = document.find("operation_totals");
  if (totals_field == nullptr || !totals_field->is_array()) {
    return groups;
  }
  for (const JsonValue& entry : totals_field->as_array()) {
    if (!entry.is_object()) {
      continue;
    }
    const GroupTupleKey key{
        read_optional_string(entry, "op_name"),
        read_optional_string(entry, "kernel_name"),
        read_output_shape(entry),
        read_optional_string(entry, "output_dtype"),
    };
    ParsedOpTotal parsed;
    parsed.node_count = static_cast<int>(read_optional_number(entry, "node_count", 0.0));
    parsed.compute_us = read_optional_number(entry, "total_compute_us",
                                             read_optional_number(entry, "total_serial_duration_us", 0.0));
    // Schema v2 places data_movement_share and arithmetic_share directly on
    // each operation_totals[] object; fall back to nested data_and_arithmetic.
    parsed.data_movement_share = read_optional_number(entry, "data_movement_share", -1.0);
    parsed.arithmetic_share = read_optional_number(entry, "arithmetic_share", -1.0);
    const JsonValue* work_field = entry.find("data_and_arithmetic");
    if (work_field != nullptr && work_field->is_object()) {
      if (parsed.data_movement_share < 0.0) {
        parsed.data_movement_share = read_optional_number(*work_field, "data_movement_share", -1.0);
      }
      if (parsed.arithmetic_share < 0.0) {
        parsed.arithmetic_share = read_optional_number(*work_field, "arithmetic_share", -1.0);
      }
    }
    groups[key] = parsed;
  }
  return groups;
}

std::vector<AdvisorFindingKey> parse_advisor_findings(const JsonValue& document) {
  std::vector<AdvisorFindingKey> parsed_findings;
  const JsonValue* advisor_field = document.find("advisor");
  if (advisor_field == nullptr || !advisor_field->is_object()) {
    return parsed_findings;
  }
  const JsonValue* findings_field = advisor_field->find("findings");
  if (findings_field == nullptr || !findings_field->is_array()) {
    return parsed_findings;
  }
  for (const JsonValue& finding_json : findings_field->as_array()) {
    if (!finding_json.is_object()) {
      continue;
    }
    parsed_findings.push_back(AdvisorFindingKey{
        read_optional_string(finding_json, "rule_id"),
        read_optional_string(finding_json, "title"),
        read_optional_string(finding_json, "severity"),
        read_optional_number(finding_json, "estimated_savings_us", 0.0),
    });
  }
  return parsed_findings;
}

void diff_advisor_findings(const JsonValue& baseline_document,
                           const JsonValue& candidate_document,
                           ProfileDiffResult& diff_result) {
  const std::vector<AdvisorFindingKey> baseline_findings = parse_advisor_findings(baseline_document);
  const std::vector<AdvisorFindingKey> candidate_findings = parse_advisor_findings(candidate_document);
  std::set<std::pair<std::string, std::string>> baseline_keys;
  std::set<std::pair<std::string, std::string>> candidate_keys;
  for (const AdvisorFindingKey& finding : baseline_findings) {
    baseline_keys.insert({finding.rule_id, finding.title});
  }
  for (const AdvisorFindingKey& finding : candidate_findings) {
    candidate_keys.insert({finding.rule_id, finding.title});
  }
  for (const AdvisorFindingKey& finding : baseline_findings) {
    if (candidate_keys.count({finding.rule_id, finding.title}) > 0) {
      diff_result.persisting_findings.push_back(finding);
    } else {
      diff_result.resolved_findings.push_back(finding);
    }
  }
  for (const AdvisorFindingKey& finding : candidate_findings) {
    if (baseline_keys.count({finding.rule_id, finding.title}) == 0) {
      diff_result.new_findings.push_back(finding);
    }
  }
}

void populate_operation_group_diffs(const JsonValue& baseline_document,
                                    const JsonValue& candidate_document,
                                    const ProfileDiffThresholds& thresholds,
                                    ProfileDiffResult& diff_result) {
  const auto baseline_groups = parse_operation_totals(baseline_document);
  const auto candidate_groups = parse_operation_totals(candidate_document);
  std::set<GroupTupleKey> all_keys;
  for (const auto& [key, _] : baseline_groups) {
    all_keys.insert(key);
  }
  for (const auto& [key, _] : candidate_groups) {
    all_keys.insert(key);
  }
  for (const GroupTupleKey& key : all_keys) {
    OperationGroupDiff group;
    group.op_name = std::get<0>(key);
    group.kernel_name = std::get<1>(key);
    group.output_shape = std::get<2>(key);
    group.output_dtype = std::get<3>(key);
    const auto base_it = baseline_groups.find(key);
    if (base_it != baseline_groups.end()) {
      group.present_in_baseline = true;
      group.baseline_node_count = base_it->second.node_count;
      group.baseline_compute_microseconds = base_it->second.compute_us;
      group.baseline_data_movement_share = base_it->second.data_movement_share;
      group.baseline_arithmetic_share = base_it->second.arithmetic_share;
    }
    const auto cand_it = candidate_groups.find(key);
    if (cand_it != candidate_groups.end()) {
      group.present_in_candidate = true;
      group.candidate_node_count = cand_it->second.node_count;
      group.candidate_compute_microseconds = cand_it->second.compute_us;
      group.candidate_data_movement_share = cand_it->second.data_movement_share;
      group.candidate_arithmetic_share = cand_it->second.arithmetic_share;
    }
    group.node_count_delta = group.candidate_node_count - group.baseline_node_count;
    group.delta_microseconds =
        group.candidate_compute_microseconds - group.baseline_compute_microseconds;
    if (group.baseline_compute_microseconds > 0.0) {
      group.has_relative_change = true;
      group.relative_change = group.delta_microseconds / group.baseline_compute_microseconds;
    }
    group.verdict = classify_delta_verdict(
        group.baseline_compute_microseconds, group.candidate_compute_microseconds, thresholds);
    if (group.verdict == ProfileDiffVerdict::regressed) {
      diff_result.regressed_groups.push_back(group);
    } else if (group.verdict == ProfileDiffVerdict::faster) {
      diff_result.improved_groups.push_back(group);
    }
    diff_result.operation_groups.push_back(std::move(group));
  }
  std::sort(diff_result.operation_groups.begin(), diff_result.operation_groups.end(),
            [](const OperationGroupDiff& left, const OperationGroupDiff& right) {
              return std::abs(left.delta_microseconds) > std::abs(right.delta_microseconds);
            });
}

} // namespace

const char* profile_diff_verdict_name(ProfileDiffVerdict verdict) {
  switch (verdict) {
    case ProfileDiffVerdict::faster: return "faster";
    case ProfileDiffVerdict::regressed: return "regressed";
    case ProfileDiffVerdict::unchanged: break;
  }
  return "unchanged";
}

ProfileDiffResult diff_measurement_documents(const JsonValue& baseline_document,
                                             const JsonValue& candidate_document,
                                             const ProfileDiffThresholds& thresholds) {
  validate_measurement_document(baseline_document, "baseline");
  validate_measurement_document(candidate_document, "candidate");
  const JsonValue& baseline_job = baseline_document.at("job");
  const JsonValue& candidate_job = candidate_document.at("job");

  ProfileDiffResult diff_result;
  diff_result.baseline_variant_name = read_optional_string(baseline_document, "variant", "baseline");
  diff_result.candidate_variant_name =
      read_optional_string(candidate_document, "variant", "candidate");
  diff_result.thresholds = thresholds;
  diff_result.job_wall_microseconds = build_metric_delta(
      read_job_wall_median_us(baseline_job),
      read_job_wall_median_us(candidate_job), thresholds);
  diff_result.gpu_execution_microseconds = build_metric_delta(
      read_optional_number(baseline_job, "measured_gpu_execution_us"),
      read_optional_number(candidate_job, "measured_gpu_execution_us"), thresholds);
  diff_result.cross_stream_stall_microseconds = build_metric_delta(
      read_optional_number(baseline_job, "cross_stream_stall_us"),
      read_optional_number(candidate_job, "cross_stream_stall_us"), thresholds);
  diff_result.baseline_executed_node_count =
      static_cast<int>(read_optional_number(baseline_job, "executed_node_count"));
  diff_result.candidate_executed_node_count =
      static_cast<int>(read_optional_number(candidate_job, "executed_node_count"));
  diff_result.executed_node_count_delta =
      diff_result.candidate_executed_node_count - diff_result.baseline_executed_node_count;
  diff_result.baseline_command_buffer_count = read_command_buffer_count(baseline_job);
  diff_result.candidate_command_buffer_count = read_command_buffer_count(candidate_job);
  diff_result.command_buffer_count_delta =
      diff_result.candidate_command_buffer_count - diff_result.baseline_command_buffer_count;
  diff_result.overall_verdict = diff_result.job_wall_microseconds.verdict != ProfileDiffVerdict::unchanged
      ? diff_result.job_wall_microseconds.verdict
      : diff_result.gpu_execution_microseconds.verdict;

  populate_operation_group_diffs(baseline_document, candidate_document, thresholds, diff_result);
  diff_advisor_findings(baseline_document, candidate_document, diff_result);
  return diff_result;
}

ProfileDiffResult diff_measurement_files(const std::string& baseline_json_path,
                                         const std::string& candidate_json_path,
                                         const ProfileDiffThresholds& thresholds) {
  return diff_measurement_documents(parse_json_file(baseline_json_path),
                                    parse_json_file(candidate_json_path), thresholds);
}

} // namespace mlx_perf
