#include "speculative_plan_record.h"

#include "measurement_document.h"

namespace mlx_perf {

JsonValue build_speculative_plan_record(const SpeculativePlanResult& plan_result) {
  JsonValue::Array curve_json;
  for (const SpeculativeDepthEvaluation& point : plan_result.depth_curve) {
    curve_json.push_back(JsonValue(JsonValue::Object{
        {"draft_depth", json_number(point.draft_depth)},
        {"verify_width", json_number(point.verify_width)},
        {"expected_accepted_tokens", json_number(point.expected_accepted_tokens)},
        {"round_latency_us", json_number(point.round_latency_microseconds)},
        {"tokens_per_second", json_number(point.tokens_per_second)},
        {"speedup_vs_plain_decode", json_number(point.speedup_vs_plain_decode)}}));
  }
  JsonValue::Array sensitivity_json;
  for (const SpeculativeSensitivityEntry& entry : plan_result.sensitivity_table) {
    sensitivity_json.push_back(JsonValue(JsonValue::Object{
        {"component", json_text(entry.component_name)},
        {"reduction_fraction", json_number(entry.reduction_fraction)},
        {"optimal_depth", json_number(entry.optimal_depth)},
        {"optimal_tokens_per_second", json_number(entry.optimal_tokens_per_second)},
        {"throughput_gain_tps", json_number(entry.throughput_gain_tokens_per_second)},
        {"throughput_gain_per_ms_saved", json_number(entry.throughput_gain_per_ms_saved)}}));
  }
  return JsonValue(JsonValue::Object{
      {"schema_version", json_number(MEASUREMENT_SCHEMA_VERSION)},
      {"kind", json_text("speculative_plan")},
      {"plain_decode_tokens_per_second", json_number(plan_result.plain_decode_tokens_per_second)},
      {"optimal_depth", json_number(plan_result.optimal_depth)},
      {"recommended_verify_width_cap", json_number(plan_result.recommended_verify_width_cap)},
      {"optimal_tokens_per_second", json_number(plan_result.optimal_tokens_per_second)},
      {"speedup_vs_plain_decode", json_number(plan_result.speedup_vs_plain_decode)},
      {"should_auto_park", JsonValue(plan_result.should_auto_park)},
      {"break_even_acceptance_probability",
       json_number(plan_result.break_even_acceptance_probability)},
      {"depth_curve", JsonValue(std::move(curve_json))},
      {"sensitivity_table", JsonValue(std::move(sensitivity_json))}});
}

} // namespace mlx_perf
