// Unit tests for overlapping_slice_hoist_rule (#86): repeated transforms over
// overlapping prefix slices of one parent tensor and back-to-back cast chains.

#include "advisor_fixture.h"
#include "advisor_rules/overlapping_slice_hoist_rule.h"
#include "plan_advisor.h"
#include "test_harness.h"

#include <string>
#include <vector>

namespace {

using namespace mlx_perf;

std::vector<AdvisorFinding> run_rule(const VariantMeasurement& run) {
  const std::vector<OperationTotal> totals = compute_operation_totals(
      run.gpu_timeline, run.serial_telemetry, run.machine_ceilings);
  const PlanAdvisorContext context = build_plan_advisor_context(
      run.timeline_graph, run.gpu_timeline, run.serial_telemetry, run.job_totals,
      run.machine_ceilings, totals);
  std::vector<AdvisorFinding> findings;
  evaluate_overlapping_slice_hoist_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_four_overlapping_prefix_slices_cast_from_same_parent_buffer() {
  VariantMeasurement run;
  // Shared parent block_keys = 8 MiB (array_id 9001). Four overlapping prefix slices:
  // 2 MiB, 4 MiB, 6 MiB, 8 MiB -> 20 MiB total (2.5x parent bytes), each cast bf16 -> fp32.
  const std::size_t parent_bytes = 8ULL * 1024 * 1024;
  const std::vector<std::size_t> prefix_bytes = {
      2ULL * 1024 * 1024, 4ULL * 1024 * 1024, 6ULL * 1024 * 1024, 8ULL * 1024 * 1024};
  for (std::size_t subblock = 0; subblock < prefix_bytes.size(); ++subblock) {
    const std::size_t bytes = prefix_bytes[subblock];
    const int slice_pos = advisor_fixture::append_node(
        run, {"SL" + std::to_string(subblock), "Slice", {1, 1, static_cast<int>(bytes / 256), 128},
              "[1, 1, B, 128]", "bfloat16", bytes, 0, {}, 1.0, 1.0, 1.0, 0, 0, false, 0.0,
              0, false, "", true, false, 100 + subblock, 9001, parent_bytes});
    advisor_fixture::append_node(
        run, {"C" + std::to_string(subblock), "AsType", {1, 1, static_cast<int>(bytes / 256), 128},
              "[1, 1, B, 128]", "float32", 2 * bytes, 0, {slice_pos},
              30.0 * static_cast<double>(subblock + 1), 2.0, 35.0, bytes, 2 * bytes});
  }
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "overlapping_slice_hoist");
  EXPECT_TRUE(findings[0].node_positions.size() == 4);
  EXPECT_TRUE(findings[0].evidence.at("overlap_ratio") == "2.50x");
  EXPECT_TRUE(findings[0].estimated_savings_bytes > 0);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds > 100.0);
}

void should_flag_back_to_back_astype_chain() {
  VariantMeasurement run;
  const int cast1 = advisor_fixture::append_node(
      run, {"C1", "AsType", {1, 512, 2048}, "[1, 512, 2048]", "float32",
            4ULL * 1024 * 1024, 0, {}, 60.0});
  advisor_fixture::append_node(
      run, {"C2", "AsType", {1, 512, 2048}, "[1, 512, 2048]", "bfloat16",
            2ULL * 1024 * 1024, 0, {cast1}, 40.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "redundant_cast_chain");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{0, 1}));
}

// --- edge / boundary ---

void should_not_flag_four_disjoint_non_overlapping_shards_of_same_parent() {
  VariantMeasurement run;
  // 4 disjoint 2 MiB shards of an 8 MiB parent -> sum == 8 MiB == 1.0x parent (not overlapping).
  const std::size_t parent_bytes = 8ULL * 1024 * 1024;
  const std::size_t shard_bytes = 2ULL * 1024 * 1024;
  for (std::size_t shard = 0; shard < 4; ++shard) {
    const int slice_pos = advisor_fixture::append_node(
        run, {"SH" + std::to_string(shard), "Slice", {1, 1, 8192, 128}, "[1, 1, 8192, 128]",
              "bfloat16", shard_bytes, 0, {}, 1.0, 1.0, 1.0, 0, 0, false, 0.0,
              0, false, "", true, false, 200U + shard, 9002, parent_bytes});
    advisor_fixture::append_node(
        run, {"C" + std::to_string(shard), "AsType", {1, 1, 8192, 128}, "[1, 1, 8192, 128]",
              "float32", 2 * shard_bytes, 0, {slice_pos}, 40.0, 2.0, 42.0,
              shard_bytes, 2 * shard_bytes});
  }
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

// --- negative ---

void should_not_flag_single_slice_transform() {
  VariantMeasurement run;
  const int slice_pos = advisor_fixture::append_node(
      run, {"SL0", "Slice", {1, 1, 8192, 128}, "[1, 1, 8192, 128]", "bfloat16",
            2ULL * 1024 * 1024, 0, {}, 1.0, 1.0, 1.0, 0, 0, false, 0.0,
            0, false, "", true, false, 300, 9003, 8ULL * 1024 * 1024});
  advisor_fixture::append_node(
      run, {"C0", "AsType", {1, 1, 8192, 128}, "[1, 1, 8192, 128]", "float32",
            4ULL * 1024 * 1024, 0, {slice_pos}, 40.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_four_overlapping_prefix_slices_cast_from_same_parent_buffer),
      TEST_CASE(should_flag_back_to_back_astype_chain),
      TEST_CASE(should_not_flag_four_disjoint_non_overlapping_shards_of_same_parent),
      TEST_CASE(should_not_flag_single_slice_transform),
  });
}
