// Unit tests for blocking_wait_summary (#102): category grouping, submission
// granularity counts, top preceding-kernel attribution, and negative/empty cases.

#include "blocking_wait_summary.h"
#include "test_harness.h"

#include <vector>

namespace {

using namespace mlx_perf;

// --- positive ---

void should_aggregate_waits_by_category_granularity_and_preceding_kernel() {
  const std::vector<BlockingWaitEvent> wait_events = {
      {BlockingWaitCategory::eval_event_wait, 120.0, 1, "all_reduce_sumfloat32", "build_single_expert_views (worker)"},
      {BlockingWaitCategory::eval_event_wait, 180.0, 1, "all_reduce_sumfloat32", "build_single_expert_views (worker)"},
      {BlockingWaitCategory::eval_event_wait, 40.0, 0, "v_Tanhfloat32float32", "read_scalar_item (worker)"},
      {BlockingWaitCategory::stream_synchronize, 250.0, 4, "gemv_t_float32", "decode_step_readout (worker)"},
  };

  const BlockingWaitBreakdown breakdown = summarize_blocking_waits(wait_events);
  EXPECT_TRUE(breakdown.total_wait_count == 4);
  EXPECT_NEAR(breakdown.total_wait_microseconds, 590.0, 1e-6);
  EXPECT_TRUE(breakdown.zero_submission_wait_count == 1);
  EXPECT_TRUE(breakdown.single_submission_wait_count == 2);
  EXPECT_TRUE(breakdown.batched_submission_wait_count == 1);

  EXPECT_TRUE(breakdown.by_category.size() == 2);
  EXPECT_TRUE(breakdown.by_category[0].category == BlockingWaitCategory::eval_event_wait);
  EXPECT_TRUE(breakdown.by_category[0].wait_count == 3);
  EXPECT_NEAR(breakdown.by_category[0].total_wait_microseconds, 340.0, 1e-6);
  EXPECT_NEAR(breakdown.by_category[0].max_wait_microseconds, 180.0, 1e-6);
  EXPECT_TRUE(breakdown.by_category[1].category == BlockingWaitCategory::stream_synchronize);
  EXPECT_TRUE(breakdown.by_category[1].wait_count == 1);

  EXPECT_TRUE(breakdown.top_preceding_kernels.size() == 3);
  EXPECT_TRUE(breakdown.top_preceding_kernels[0].kernel_function_name == "all_reduce_sumfloat32");
  EXPECT_TRUE(breakdown.top_preceding_kernels[0].wait_count == 2);
  EXPECT_NEAR(breakdown.top_preceding_kernels[0].total_wait_microseconds, 300.0, 1e-6);
  // Tied wait_count = 1 breaks by higher total_wait_microseconds.
  EXPECT_TRUE(breakdown.top_preceding_kernels[1].kernel_function_name == "gemv_t_float32");
  EXPECT_TRUE(breakdown.top_preceding_kernels[2].kernel_function_name == "v_Tanhfloat32float32");

  EXPECT_TRUE(breakdown.top_call_sites.size() == 3);
  EXPECT_TRUE(breakdown.top_call_sites[0].caller_symbol == "build_single_expert_views (worker)");
  EXPECT_TRUE(breakdown.top_call_sites[0].top_preceding_kernel_name == "all_reduce_sumfloat32");
  EXPECT_TRUE(breakdown.top_call_sites[0].wait_count == 2);
  EXPECT_NEAR(breakdown.top_call_sites[0].total_wait_microseconds, 300.0, 1e-6);
  EXPECT_TRUE(breakdown.top_call_sites[1].caller_symbol == "decode_step_readout (worker)");
}

// --- edge / boundary ---

void should_return_zeroed_breakdown_for_empty_wait_list() {
  const BlockingWaitBreakdown breakdown = summarize_blocking_waits({});
  EXPECT_TRUE(breakdown.total_wait_count == 0);
  EXPECT_NEAR(breakdown.total_wait_microseconds, 0.0, 1e-9);
  EXPECT_TRUE(breakdown.zero_submission_wait_count == 0);
  EXPECT_TRUE(breakdown.single_submission_wait_count == 0);
  EXPECT_TRUE(breakdown.batched_submission_wait_count == 0);
  EXPECT_TRUE(breakdown.by_category.empty());
  EXPECT_TRUE(breakdown.top_preceding_kernels.empty());
}

void should_cap_top_preceding_kernels_at_requested_limit() {
  const std::vector<BlockingWaitEvent> wait_events = {
      {BlockingWaitCategory::eval_event_wait, 10.0, 1, "k1"},
      {BlockingWaitCategory::eval_event_wait, 30.0, 1, "k2"},
      {BlockingWaitCategory::eval_event_wait, 20.0, 1, "k3"},
  };
  const BlockingWaitBreakdown breakdown = summarize_blocking_waits(wait_events, 2);
  EXPECT_TRUE(breakdown.top_preceding_kernels.size() == 2);
  EXPECT_TRUE(breakdown.top_preceding_kernels[0].kernel_function_name == "k2");
  EXPECT_TRUE(breakdown.top_preceding_kernels[1].kernel_function_name == "k3");
}

// --- negative ---

void should_clamp_negative_wait_duration_and_skip_empty_kernel_names() {
  const std::vector<BlockingWaitEvent> wait_events = {
      {BlockingWaitCategory::eval_event_wait, -15.0, -3, ""},
  };
  const BlockingWaitBreakdown breakdown = summarize_blocking_waits(wait_events);
  EXPECT_TRUE(breakdown.total_wait_count == 1);
  EXPECT_NEAR(breakdown.total_wait_microseconds, 0.0, 1e-9);
  EXPECT_TRUE(breakdown.zero_submission_wait_count == 1);
  EXPECT_TRUE(breakdown.top_preceding_kernels.empty());
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_aggregate_waits_by_category_granularity_and_preceding_kernel),
      TEST_CASE(should_return_zeroed_breakdown_for_empty_wait_list),
      TEST_CASE(should_cap_top_preceding_kernels_at_requested_limit),
      TEST_CASE(should_clamp_negative_wait_duration_and_skip_empty_kernel_names),
  });
}
