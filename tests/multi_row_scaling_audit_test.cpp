// Unit tests for multi_row_scaling_audit (#79). Pure — no GPU.

#include "json_writer.h"
#include "multi_row_scaling_audit.h"
#include "report_multi_row_audit_section.h"
#include "test_harness.h"

#include <stdexcept>
#include <string>

namespace {

using namespace mlx_perf;

JsonValue make_capture(int executed_nodes,
                       const std::string& row_shape,
                       double qmm_us,
                       bool has_fused_kernel,
                       double custom_kernel_us,
                       int fallback_slice_nodes) {
  JsonValue::Array totals;
  totals.push_back(JsonValue(JsonValue::Object{
      {"op_name", json_text("QuantizedMatmul")},
      {"kernel_name", json_text("steel_qmv")},
      {"output_shape", json_text(row_shape)},
      {"output_dtype", json_text("bfloat16")},
      {"node_count", json_number(32)},
      {"total_compute_us", json_number(qmm_us)},
      {"data_and_arithmetic", JsonValue(JsonValue::Object{{"limited_by", json_text("data_movement")}})}}));
  totals.push_back(JsonValue(JsonValue::Object{
      {"op_name", json_text("GatherQmm")},
      {"kernel_name", json_text("gather_moe")},
      {"output_shape", json_text(row_shape)},
      {"output_dtype", json_text("bfloat16")},
      {"node_count", json_number(32)},
      {"total_compute_us", json_number(custom_kernel_us)},
      {"data_and_arithmetic", JsonValue(JsonValue::Object{{"limited_by", json_text("data_movement")}})}}));
  if (has_fused_kernel) {
    totals.push_back(JsonValue(JsonValue::Object{
        {"op_name", json_text("CustomKernel")},
        {"kernel_name", json_text("fused_recurrent_m1")},
        {"output_shape", json_text(row_shape)},
        {"output_dtype", json_text("bfloat16")},
        {"node_count", json_number(16)},
        {"total_compute_us", json_number(300.0)}}));
  }
  if (fallback_slice_nodes > 0) {
    totals.push_back(JsonValue(JsonValue::Object{
        {"op_name", json_text("Slice")},
        {"kernel_name", json_text("")},
        {"output_shape", json_text(row_shape)},
        {"output_dtype", json_text("bfloat16")},
        {"node_count", json_number(fallback_slice_nodes)},
        {"total_compute_us", json_number(200.0)}}));
  }
  return JsonValue(JsonValue::Object{
      {"schema_version", json_number(2)},
      {"job", JsonValue(JsonValue::Object{{"executed_node_count", json_number(executed_nodes)}})},
      {"operation_totals", JsonValue(std::move(totals))}});
}

// --- positive ---

void should_flag_linear_reread_scaling_fallback_explosion_and_moe_dedup() {
  const JsonValue m1 = make_capture(100, "[1, 1, 2048]", 1000.0, true, 500.0, 0);
  // M=3: stock QMM stays flat (1.05x), GatherQmm scales 2.8x (linear re-read!),
  // fused_recurrent_m1 vanishes and nodes explode +40%.
  const JsonValue m3 = make_capture(140, "[1, 3, 2048]", 1050.0, false, 1400.0, 56);

  MultiRowAuditOptions options;
  options.base_row_count = 1;
  options.wide_row_count = 3;
  options.moe_top_k = 8;
  options.moe_distinct_experts_in_window = 14;  // vs 24 slots

  const MultiRowScalingAuditResult audit = audit_multi_row_scaling_documents(m1, m3, options);
  EXPECT_TRUE(audit.vanished_custom_kernels.size() == 1);
  EXPECT_TRUE(audit.vanished_custom_kernels[0] == "fused_recurrent_m1");

  bool saw_reread = false;
  bool saw_fallback = false;
  bool saw_dedup = false;
  for (const AdvisorFinding& finding : audit.findings) {
    saw_reread |= (finding.rule_id == "linear_weight_reread_scaling");
    saw_fallback |= (finding.rule_id == "multi_row_kernel_fallback");
    saw_dedup |= (finding.rule_id == "routed_expert_deduplication_potential");
  }
  EXPECT_TRUE(saw_reread);
  EXPECT_TRUE(saw_fallback);
  EXPECT_TRUE(saw_dedup);

  const JsonValue record = parse_json(write_json(build_multi_row_audit_record(audit)));
  EXPECT_TRUE(record.at("kind").as_string() == "multi_row_scaling_audit");
  EXPECT_TRUE(build_multi_row_audit_report_document(audit, "M=1 vs M=3").find("gather_moe") !=
              std::string::npos);
}

// --- negative & edge ---

void should_not_flag_flat_batched_scaling_and_reject_invalid_row_counts() {
  const JsonValue m1 = make_capture(100, "[1, 1, 2048]", 1000.0, true, 500.0, 0);
  const JsonValue m3 = make_capture(100, "[1, 3, 2048]", 1050.0, true, 540.0, 0);
  const MultiRowScalingAuditResult clean = audit_multi_row_scaling_documents(m1, m3, {1, 3, 0, 0});
  EXPECT_TRUE(clean.findings.empty());

  bool threw = false;
  try {
    (void)audit_multi_row_scaling_documents(m1, m3, {4, 2, 0, 0});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_linear_reread_scaling_fallback_explosion_and_moe_dedup),
      TEST_CASE(should_not_flag_flat_batched_scaling_and_reject_invalid_row_counts),
  });
}
