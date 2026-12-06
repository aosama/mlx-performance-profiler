#include "work_record.h"

#include <string>

namespace mlx_perf {
namespace {

using Object = JsonValue::Object;

JsonValue number_or_null(bool is_known, double number_value) {
  return is_known ? json_number(number_value) : JsonValue();
}

void add_gathered_experts(const NodeWork& unit_work, Object& work_record) {
  work_record["gathered_experts_total"] = number_or_null(
      unit_work.is_gathered, static_cast<double>(unit_work.gathered_experts_total));
  work_record["gathered_experts_used"] = number_or_null(
      unit_work.gathered_experts_used > 0, static_cast<double>(unit_work.gathered_experts_used));
}

void add_judgement(const WorkJudgement& work_judgement, Object& work_record) {
  work_record["data_movement_at_ceiling_us"] = number_or_null(
      work_judgement.has_data_movement_time, work_judgement.data_movement_microseconds);
  work_record["arithmetic_at_ceiling_us"] = number_or_null(
      work_judgement.has_arithmetic_time, work_judgement.arithmetic_microseconds);
  work_record["data_movement_share"] =
      number_or_null(work_judgement.has_shares, work_judgement.data_movement_share);
  work_record["arithmetic_share"] = number_or_null(
      work_judgement.has_shares && work_judgement.has_arithmetic_time, work_judgement.arithmetic_share);
  work_record["likely_on_chip_resident"] =
      work_judgement.has_shares ? JsonValue(work_judgement.is_likely_on_chip_resident) : JsonValue();
  const std::string limit_name(work_limit_name(work_judgement.limited_by));
  work_record["limited_by"] = limit_name.empty() ? JsonValue() : json_text(limit_name);
}

// The bracket spread, null when both brackets did not measure both metrics, so
// the ratios are always finite and at least 1.0.
JsonValue calibration_spread_record(const MachineCeilings& machine_ceilings) {
  const CalibrationSpread& spread = machine_ceilings.calibration_spread;
  if (!spread.is_recorded) {
    return JsonValue();
  }
  return JsonValue(Object{
      {"memory_before_bytes_per_second", json_number(spread.memory_before_bytes_per_second)},
      {"memory_after_bytes_per_second", json_number(spread.memory_after_bytes_per_second)},
      {"arithmetic_before_operations_per_second",
       json_number(spread.arithmetic_before_operations_per_second)},
      {"arithmetic_after_operations_per_second",
       json_number(spread.arithmetic_after_operations_per_second)},
      {"memory_spread_ratio", json_number(spread.memory_spread_ratio)},
      {"arithmetic_spread_ratio", json_number(spread.arithmetic_spread_ratio)},
      {"was_busy", JsonValue(spread.was_busy)}});
}

} // namespace

JsonValue build_machine_ceilings_record(const MachineCeilings& machine_ceilings) {
  if (!machine_ceilings.is_measured) {
    return JsonValue();
  }
  return JsonValue(Object{
      {"memory_read_bytes_per_second", json_number(machine_ceilings.memory_read_bytes_per_second)},
      {"arithmetic_operations_per_second", json_number(machine_ceilings.arithmetic_operations_per_second)},
      {"arithmetic_dtype", json_text(machine_ceilings.arithmetic_dtype)},
      {"calibration_spread", calibration_spread_record(machine_ceilings)}});
}

JsonValue build_work_record(const NodeWork& unit_work, const WorkJudgement& work_judgement) {
  if (!has_recorded_work(unit_work)) {
    return JsonValue();
  }
  Object work_record;
  work_record["bytes_read"] = json_number(static_cast<double>(unit_work.bytes_read));
  work_record["bytes_written"] = json_number(static_cast<double>(unit_work.bytes_written));
  work_record["arithmetic_operations"] =
      number_or_null(unit_work.is_arithmetic_counted, unit_work.arithmetic_operations);
  work_record["work_source"] = json_text(std::string(work_source_name(unit_work.work_source)));
  add_gathered_experts(unit_work, work_record);
  add_judgement(work_judgement, work_record);
  return JsonValue(std::move(work_record));
}

} // namespace mlx_perf
