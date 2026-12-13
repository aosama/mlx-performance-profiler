// Unit and capture tests for strided_copy_and_tiny_chain_rule (#72): hidden
// contiguity copies, non-contiguous custom kernels, launch-overhead-dominated
// chains, and MLX capture_graph contiguity flags on transposed/sliced arrays.

#include "advisor_fixture.h"
#include "advisor_rules/strided_copy_and_tiny_chain_rule.h"
#include "graph_model.h"
#include "mlx/ops.h"
#include "plan_advisor.h"
#include "test_harness.h"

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
  evaluate_strided_copy_and_tiny_chain_rule(context, findings);
  return findings;
}

// --- positive ---

void should_flag_hidden_copy_and_custom_kernel_fed_strided_input() {
  VariantMeasurement run;
  const int strided_slice = advisor_fixture::append_node(
      run, {"SL", "Slice", {1, 512, 1024}, "[1, 512, 1024]", "bfloat16",
            1ULL * 1024 * 1024, 0, {}, 1.0, 1.0, 1.0, 0, 0, false, 0.0,
            0, false, "", false, false});
  advisor_fixture::append_node(
      run, {"CP", "Copy", {1, 512, 1024}, "[1, 512, 1024]", "bfloat16",
            1ULL * 1024 * 1024, 0, {strided_slice}, 65.0, 2.0, 70.0,
            1ULL * 1024 * 1024, 1ULL * 1024 * 1024, false, 0.0, 64, true, "", true, true});
  advisor_fixture::append_node(
      run, {"CK", "CustomKernel", {1, 512, 1024}, "[1, 512, 1024]", "bfloat16",
            1ULL * 1024 * 1024, 0, {strided_slice}, 80.0, 2.0, 85.0,
            1ULL * 1024 * 1024, 1ULL * 1024 * 1024, false, 0.0, 64, true,
            "custom_kernel_row_op", true, true});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 2);
  EXPECT_TRUE(findings[0].rule_id == "non_contiguous_input_or_copy");
  EXPECT_TRUE(findings[1].rule_id == "non_contiguous_input_or_copy");
  EXPECT_TRUE(findings[0].evidence.at("is_hidden_copy") == "true");
  EXPECT_TRUE(findings[1].evidence.at("is_hidden_copy") == "false");
}

void should_flag_launch_overhead_dominated_tiny_op_chain() {
  VariantMeasurement run;
  // 4 tiny ops with 10 µs scheduler delay per internal transition (30 µs total)
  // versus 20 µs compute; 5 µs queue wait per op must not inflate savings.
  const int n0 = advisor_fixture::append_node(
      run, {"A", "Add", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {}, 5.0, 10.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 5.0});
  const int n1 = advisor_fixture::append_node(
      run, {"B", "Multiply", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {n0}, 5.0, 10.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 5.0});
  const int n2 = advisor_fixture::append_node(
      run, {"C", "SiLU", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {n1}, 5.0, 10.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 5.0});
  advisor_fixture::append_node(
      run, {"D", "RMSNorm", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {n2}, 5.0, 10.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 5.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "tiny_kernel_fusion_chain");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{0, 1, 2, 3}));
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 30.0);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds < 35.0);
}

void should_exclude_heavy_predecessor_queue_wait_from_tiny_chain_savings() {
  VariantMeasurement run;
  // A 10 ms attention kernel precedes a 3-op index chain queued right behind it.
  // Each tiny op accumulates ~10 ms of wait_on_gpu, but the internal inter-kernel
  // GPU gaps inside the chain are only 15 µs each (30 µs total).
  const int heavy_attention = advisor_fixture::append_node(
      run, {"ATTN", "ScaledDotProductAttention", {1, 16, 1024, 128}, "[1, 16, 1024, 128]",
            "bfloat16", 4'194'304, 0, {}, 10'000.0, 2.0, 10'002.0, 0, 0, false, 0.0,
            256, true, "", true, false, 0, 0, 0, 0.0, 0, true, 0.0, 10'000.0, -1});
  const int arange_node = advisor_fixture::append_node(
      run, {"AR", "Arange", {128}, "[128]", "int32", 512, 0, {}, 2.0, 0.0, 10'002.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 9'990.0, 0,
            true, 10'000.0, 10'002.0, heavy_attention});
  const int add_node = advisor_fixture::append_node(
      run, {"AD", "Add", {128}, "[128]", "int32", 512, 0, {arange_node}, 2.0, 15.0, 10'019.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 9'985.0, 0,
            true, 10'017.0, 10'019.0, arange_node});
  advisor_fixture::append_node(
      run, {"FD", "FloorDivide", {128}, "[128]", "int32", 512, 0, {add_node}, 2.0, 15.0, 10'036.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 9'980.0, 0,
            true, 10'034.0, 10'036.0, add_node});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "tiny_kernel_fusion_chain");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{1, 2, 3}));
  // Internal gaps (15 + 15 = 30 µs) plus negligible intermediate traffic;
  // never scales with the 10,000 µs preceding attention kernel.
  EXPECT_TRUE(findings[0].estimated_savings_microseconds >= 30.0);
  EXPECT_TRUE(findings[0].estimated_savings_microseconds < 40.0);
}

// --- edge / boundary ---

void should_capture_non_row_contiguous_flags_on_real_mlx_transpose_and_last_axis_slice() {
  const mlx::core::array base = mlx::core::zeros({4, 8});
  const mlx::core::array transposed = mlx::core::transpose(base);
  const mlx::core::array consumer_of_transposed = mlx::core::add(transposed, mlx::core::array(1.0f));
  const mlx::core::array last_axis_slice = mlx::core::slice(base, {0, 0}, {4, 4});
  const mlx::core::array first_axis_slice = mlx::core::slice(base, {0, 0}, {2, 8});

  const CapturedGraph captured =
      capture_graph({consumer_of_transposed, last_axis_slice, first_axis_slice});
  bool saw_transposed_non_contiguous = false;
  bool saw_consumer_with_non_contiguous_input = false;
  bool saw_last_axis_slice_non_contiguous = false;
  bool saw_first_axis_slice_contiguous = false;
  for (const GraphNode& node : captured.nodes) {
    if (node.op_name == "Transpose" && !node.is_row_contiguous) {
      saw_transposed_non_contiguous = true;
    }
    if (node.op_name == "Add" && node.has_non_contiguous_input) {
      saw_consumer_with_non_contiguous_input = true;
    }
    if (node.op_name == "Slice" && node.shape_dimensions == std::vector<int>{4, 4} &&
        !node.is_row_contiguous) {
      saw_last_axis_slice_non_contiguous = true;
    }
    if (node.op_name == "Slice" && node.shape_dimensions == std::vector<int>{2, 8} &&
        node.is_row_contiguous) {
      saw_first_axis_slice_contiguous = true;
    }
  }
  EXPECT_TRUE(saw_transposed_non_contiguous);
  EXPECT_TRUE(saw_consumer_with_non_contiguous_input);
  EXPECT_TRUE(saw_last_axis_slice_non_contiguous);
  EXPECT_TRUE(saw_first_axis_slice_contiguous);
}

void should_still_detect_launch_dominated_tail_after_compute_heavy_head() {
  VariantMeasurement run;
  // Compute-heavy head (100 µs compute, 2 µs overhead) followed by 3 launch-dominated ops.
  const int head = advisor_fixture::append_node(
      run, {"H", "RMSNorm", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {}, 100.0, 2.0, 102.0, 0, 0, false, 0.0, 64, true});
  const int t0 = advisor_fixture::append_node(
      run, {"T0", "Add", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {head}, 3.0, 12.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 4.0});
  const int t1 = advisor_fixture::append_node(
      run, {"T1", "SiLU", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {t0}, 3.0, 12.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 4.0});
  advisor_fixture::append_node(
      run, {"T2", "Multiply", {1, 1, 2048}, "[1, 1, 2048]", "bfloat16",
            4'096, 0, {t1}, 3.0, 12.0, 15.0, 0, 0, false, 0.0, 64, true, "", true, false,
            0, 0, 0, 4.0});
  advisor_fixture::finalize_run(run);

  const std::vector<AdvisorFinding> findings = run_rule(run);
  EXPECT_TRUE(findings.size() == 1);
  EXPECT_TRUE(findings[0].rule_id == "tiny_kernel_fusion_chain");
  EXPECT_TRUE(findings[0].node_positions == (std::vector<int>{1, 2, 3}));
}

// --- negative ---

void should_not_flag_contiguous_copy_or_compute_dominated_chain() {
  VariantMeasurement run;
  const int contig_slice = advisor_fixture::append_node(
      run, {"SL", "Slice", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {}, 1.0, 1.0, 1.0, 0, 0, false, 0.0, 0, false, "", true, false});
  const int n0 = advisor_fixture::append_node(
      run, {"A", "Add", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {contig_slice}, 40.0, 3.0, 44.0});
  const int n1 = advisor_fixture::append_node(
      run, {"B", "SiLU", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {n0}, 40.0, 3.0, 44.0});
  advisor_fixture::append_node(
      run, {"C", "Multiply", {1, 64, 2048}, "[1, 64, 2048]", "bfloat16",
            262'144, 0, {n1}, 40.0, 3.0, 44.0});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_flag_tiny_chain_whose_only_wait_is_behind_heavy_predecessor() {
  VariantMeasurement run;
  // 10 ms predecessor followed by 3 tiny ops with only 2 µs inter-kernel gaps:
  // queue wait behind the heavy predecessor must not trigger the rule.
  const int heavy_matmul = advisor_fixture::append_node(
      run, {"MM", "Matmul", {1, 1024, 1024}, "[1, 1024, 1024]", "bfloat16",
            2'097'152, 0, {}, 10'000.0, 2.0, 10'002.0, 0, 0, false, 0.0,
            256, true, "", true, false, 0, 0, 0, 0.0, 0, true, 0.0, 10'000.0, -1});
  const int arange_node = advisor_fixture::append_node(
      run, {"AR", "Arange", {128}, "[128]", "int32", 512, 0, {}, 2.0, 1.0, 10'002.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 9'990.0, 0,
            true, 10'001.0, 10'003.0, heavy_matmul});
  const int add_node = advisor_fixture::append_node(
      run, {"AD", "Add", {128}, "[128]", "int32", 512, 0, {arange_node}, 2.0, 2.0, 10'007.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 9'985.0, 0,
            true, 10'005.0, 10'007.0, arange_node});
  advisor_fixture::append_node(
      run, {"FD", "FloorDivide", {128}, "[128]", "int32", 512, 0, {add_node}, 2.0, 2.0, 10'011.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 9'980.0, 0,
            true, 10'009.0, 10'011.0, add_node});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_count_intervening_stream_kernel_as_tiny_chain_gap() {
  VariantMeasurement run;
  // Unrelated 5 ms kernel runs on the same stream between A and B:
  // B's previous_on_stream_position is the intervening kernel, not A, so the
  // 5 ms span between A's finish and B's start must not be counted as a gap.
  const int arange_node = advisor_fixture::append_node(
      run, {"A", "Arange", {128}, "[128]", "int32", 512, 0, {}, 1.0, 3.0, 4.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 0.0, 0,
            true, 3.0, 4.0, -1});
  const int intervening_matmul = advisor_fixture::append_node(
      run, {"MM", "Matmul", {1, 512, 512}, "[1, 512, 512]", "bfloat16",
            524'288, 0, {}, 5'000.0, 1.0, 5'001.0, 0, 0, false, 0.0,
            128, true, "", true, false, 0, 0, 0, 0.0, 0, true, 5.0, 5'005.0, arange_node});
  const int add_node = advisor_fixture::append_node(
      run, {"B", "Add", {128}, "[128]", "int32", 512, 0, {arange_node}, 1.0, 3.0, 5'009.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 4'990.0, 0,
            true, 5'008.0, 5'009.0, intervening_matmul});
  advisor_fixture::append_node(
      run, {"C", "FloorDivide", {128}, "[128]", "int32", 512, 0, {add_node}, 1.0, 3.0, 5'013.0,
            0, 0, false, 0.0, 1, true, "", true, false, 0, 0, 0, 4'985.0, 0,
            true, 5'012.0, 5'013.0, add_node});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

void should_not_flag_sub_microsecond_or_tiny_strided_custom_kernel() {
  VariantMeasurement run;
  const int strided_slice = advisor_fixture::append_node(
      run, {"BC", "Slice", {1, 2048, 4}, "[1, 2048, 4]", "bfloat16",
            16'384, 0, {}, 0.0, 0.0, 43.5, 0, 0, false, 0.0, 0, false, "", false, false});
  // 0.0 µs measured GPU compute and 32 KiB total moved bytes: must NOT fire
  // even when isolated serial duration is 180.5 µs.
  advisor_fixture::append_node(
      run, {"BD", "CustomKernel", {1, 2048, 4}, "[1, 2048, 4]", "bfloat16",
            16'384, 0, {strided_slice}, 0.0, 1.0, 180.5, 16'384, 16'384, false, 0.0, 8, true,
            "custom_kernel_lane_mixing_gate", true, true});
  advisor_fixture::finalize_run(run);

  EXPECT_TRUE(run_rule(run).empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_flag_hidden_copy_and_custom_kernel_fed_strided_input),
      TEST_CASE(should_flag_launch_overhead_dominated_tiny_op_chain),
      TEST_CASE(should_exclude_heavy_predecessor_queue_wait_from_tiny_chain_savings),
      TEST_CASE(should_capture_non_row_contiguous_flags_on_real_mlx_transpose_and_last_axis_slice),
      TEST_CASE(should_still_detect_launch_dominated_tail_after_compute_heavy_head),
      TEST_CASE(should_not_flag_contiguous_copy_or_compute_dominated_chain),
      TEST_CASE(should_not_flag_tiny_chain_whose_only_wait_is_behind_heavy_predecessor),
      TEST_CASE(should_not_count_intervening_stream_kernel_as_tiny_chain_gap),
      TEST_CASE(should_not_flag_sub_microsecond_or_tiny_strided_custom_kernel),
  });
}
