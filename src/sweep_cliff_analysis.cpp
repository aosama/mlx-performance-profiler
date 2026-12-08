#include "sweep_cliff_analysis.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace mlx_perf {
namespace {

constexpr double TIME_PER_UNIT_CLIFF_RATIO = 1.60;

bool is_composed_fallback_op(const std::string& op_name) {
  return op_name == "Scatter" || op_name == "PutAlongAxis" || op_name == "Broadcast" ||
         op_name == "Copy" || op_name == "Slice" || op_name == "Concatenate";
}

std::string op_family_label(const OperationTotal& total) {
  return total.key.kernel_name.empty() ? total.key.op_name : total.key.kernel_name;
}

std::set<std::string> custom_kernels_in_point(const SweepCliffPoint& point) {
  std::set<std::string> kernels;
  for (const OperationTotal& total : point.operation_totals) {
    if (total.node_count > 0 &&
        (total.key.op_name == "CustomKernel" || !total.key.kernel_name.empty())) {
      kernels.insert(op_family_label(total));
    }
  }
  return kernels;
}

std::map<std::string, int> op_counts_in_point(const SweepCliffPoint& point) {
  std::map<std::string, int> counts;
  for (const OperationTotal& total : point.operation_totals) {
    counts[total.key.op_name] += total.node_count;
  }
  return counts;
}

std::string classify_log_log_slope(double slope) {
  if (slope < 0.25) {
    return "O(1)";
  }
  if (slope < 1.15) {
    return "O(N)";
  }
  if (slope < 1.70) {
    return "O(N log N)";
  }
  return "O(N^2)";
}

double fit_log_log_slope(const std::vector<std::pair<double, double>>& xy_samples) {
  if (xy_samples.size() < 2) {
    return 0.0;
  }
  double sum_x = 0.0;
  double sum_y = 0.0;
  double sum_xx = 0.0;
  double sum_xy = 0.0;
  const double sample_count = static_cast<double>(xy_samples.size());
  for (const auto& [param, time_us] : xy_samples) {
    const double lx = std::log(param);
    const double ly = std::log(time_us);
    sum_x += lx;
    sum_y += ly;
    sum_xx += lx * lx;
    sum_xy += lx * ly;
  }
  const double denom = sample_count * sum_xx - sum_x * sum_x;
  if (std::abs(denom) < 1e-12) {
    return 0.0;
  }
  return (sample_count * sum_xy - sum_x * sum_y) / denom;
}

void inspect_adjacent_cliff_pair(const SweepCliffPoint& prev,
                                 const SweepCliffPoint& curr,
                                 std::vector<SweepCliff>& cliffs) {
  const std::set<std::string> prev_kernels = custom_kernels_in_point(prev);
  const std::set<std::string> curr_kernels = custom_kernels_in_point(curr);
  std::vector<std::string> vanished;
  for (const std::string& kernel : prev_kernels) {
    if (curr_kernels.count(kernel) == 0) {
      vanished.push_back(kernel);
    }
  }
  const auto prev_ops = op_counts_in_point(prev);
  const auto curr_ops = op_counts_in_point(curr);
  std::vector<std::string> added_fallback;
  for (const auto& [op_name, curr_count] : curr_ops) {
    const auto prev_it = prev_ops.find(op_name);
    const int prev_count = prev_it == prev_ops.end() ? 0 : prev_it->second;
    if (curr_count > prev_count && (prev_count == 0 || is_composed_fallback_op(op_name))) {
      added_fallback.push_back(op_name);
    }
  }
  const int node_delta = curr.executed_node_count - prev.executed_node_count;
  bool has_unit_jump = false;
  double unit_jump_ratio = 0.0;
  if (prev.has_parameter_value && curr.has_parameter_value &&
      prev.parameter_value > 0.0 && curr.parameter_value > 0.0 &&
      prev.gpu_span_microseconds > 0.0 && curr.gpu_span_microseconds > 0.0) {
    const double prev_per_unit = prev.gpu_span_microseconds / prev.parameter_value;
    const double curr_per_unit = curr.gpu_span_microseconds / curr.parameter_value;
    unit_jump_ratio = curr_per_unit / prev_per_unit;
    has_unit_jump = true;
  }
  const bool kernel_fallback_cliff = !vanished.empty() && (node_delta > 0 || !added_fallback.empty());
  const bool superlinear_cliff = has_unit_jump && unit_jump_ratio >= TIME_PER_UNIT_CLIFF_RATIO;
  if (kernel_fallback_cliff || superlinear_cliff) {
    SweepCliff cliff;
    cliff.from_point = prev.point_name;
    cliff.to_point = curr.point_name;
    cliff.has_parameter_values = prev.has_parameter_value && curr.has_parameter_value;
    cliff.from_parameter_value = prev.parameter_value;
    cliff.to_parameter_value = curr.parameter_value;
    cliff.vanished_kernels = std::move(vanished);
    cliff.added_ops = std::move(added_fallback);
    cliff.node_count_delta = node_delta;
    cliff.gpu_span_delta_microseconds = curr.gpu_span_microseconds - prev.gpu_span_microseconds;
    cliff.time_per_unit_jump_ratio = unit_jump_ratio;
    cliff.has_time_per_unit_jump = has_unit_jump;
    cliffs.push_back(std::move(cliff));
  }
}

void detect_adjacent_cliffs(const std::vector<SweepCliffPoint>& points,
                            std::vector<SweepCliff>& cliffs) {
  for (std::size_t point_index = 0; point_index + 1 < points.size(); ++point_index) {
    inspect_adjacent_cliff_pair(points[point_index], points[point_index + 1], cliffs);
  }
}

void fit_empirical_scaling(const std::vector<SweepCliffPoint>& points,
                           std::vector<EmpiricalScalingFit>& scaling_fits) {
  std::map<std::string, std::vector<std::pair<double, double>>> family_to_samples;
  for (const SweepCliffPoint& point : points) {
    if (!point.has_parameter_value || point.parameter_value <= 0.0) {
      continue;
    }
    std::map<std::string, double> point_family_us;
    for (const OperationTotal& total : point.operation_totals) {
      if (total.total_compute_microseconds > 0.0) {
        point_family_us[op_family_label(total)] += total.total_compute_microseconds;
      }
    }
    for (const auto& [family, total_us] : point_family_us) {
      family_to_samples[family].push_back({point.parameter_value, total_us});
    }
  }
  for (const auto& [family, samples] : family_to_samples) {
    if (samples.size() < 2) {
      continue;
    }
    const double slope = fit_log_log_slope(samples);
    scaling_fits.push_back(EmpiricalScalingFit{
        family, slope, classify_log_log_slope(slope), samples.front().second,
        samples.back().second});
  }
  std::sort(scaling_fits.begin(), scaling_fits.end(),
            [](const EmpiricalScalingFit& left, const EmpiricalScalingFit& right) {
              return left.log_log_slope > right.log_log_slope;
            });
}

} // namespace

SweepCliffAnalysisResult analyze_sweep_cliffs_and_scaling(
    const std::vector<SweepCliffPoint>& points) {
  SweepCliffAnalysisResult analysis;
  if (points.size() < 2) {
    return analysis;
  }
  detect_adjacent_cliffs(points, analysis.cliffs);
  fit_empirical_scaling(points, analysis.scaling_fits);
  return analysis;
}

SweepCliffAnalysisResult analyze_sweep_measurement_cliffs(
    const SweepMeasurement& sweep_measurement,
    const std::vector<double>& point_parameter_values) {
  std::vector<SweepCliffPoint> cliff_points;
  cliff_points.reserve(sweep_measurement.points.size());
  for (std::size_t point_index = 0; point_index < sweep_measurement.points.size(); ++point_index) {
    const SweepPointMeasurement& point = sweep_measurement.points[point_index];
    SweepCliffPoint cliff_point;
    cliff_point.point_name = point.point_name;
    if (point_index < point_parameter_values.size() && point_parameter_values[point_index] > 0.0) {
      cliff_point.has_parameter_value = true;
      cliff_point.parameter_value = point_parameter_values[point_index];
    }
    cliff_point.gpu_span_microseconds = point.gpu_span_summary.median;
    cliff_point.executed_node_count =
        static_cast<int>(point.variant_measurement.gpu_timeline.nodes.size());
    cliff_point.operation_totals = compute_operation_totals(
        point.variant_measurement.gpu_timeline, point.variant_measurement.serial_telemetry,
        sweep_measurement.machine_ceilings);
    cliff_points.push_back(std::move(cliff_point));
  }
  return analyze_sweep_cliffs_and_scaling(cliff_points);
}

JsonValue build_sweep_cliff_analysis_record(const SweepCliffAnalysisResult& analysis) {
  JsonValue::Array cliffs_json;
  for (const SweepCliff& cliff : analysis.cliffs) {
    JsonValue::Array vanished_json;
    for (const std::string& kernel : cliff.vanished_kernels) {
      vanished_json.push_back(json_text(kernel));
    }
    JsonValue::Array added_json;
    for (const std::string& op : cliff.added_ops) {
      added_json.push_back(json_text(op));
    }
    cliffs_json.push_back(JsonValue(JsonValue::Object{
        {"from_point", json_text(cliff.from_point)},
        {"to_point", json_text(cliff.to_point)},
        {"vanished_kernels", JsonValue(std::move(vanished_json))},
        {"added_ops", JsonValue(std::move(added_json))},
        {"node_count_delta", json_number(cliff.node_count_delta)},
        {"gpu_span_delta_us", json_number(cliff.gpu_span_delta_microseconds)},
        {"time_per_unit_jump_ratio",
         cliff.has_time_per_unit_jump ? json_number(cliff.time_per_unit_jump_ratio) : JsonValue()}}));
  }
  JsonValue::Array fits_json;
  for (const EmpiricalScalingFit& fit : analysis.scaling_fits) {
    fits_json.push_back(JsonValue(JsonValue::Object{
        {"op_family", json_text(fit.op_family)},
        {"log_log_slope", json_number(fit.log_log_slope)},
        {"complexity_class", json_text(fit.complexity_class)},
        {"first_compute_us", json_number(fit.first_compute_microseconds)},
        {"last_compute_us", json_number(fit.last_compute_microseconds)}}));
  }
  return JsonValue(JsonValue::Object{
      {"cliffs", JsonValue(std::move(cliffs_json))},
      {"scaling_fits", JsonValue(std::move(fits_json))}});
}

} // namespace mlx_perf
