#pragma once

// Blocking wait summary: one concern only — aggregate per-wait events observed
// during a procedure run by wait category, submission granularity, and the
// immediately preceding kernel function (#102). Pure: no GPU, no JSON, no HTML.

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

constexpr std::size_t DEFAULT_MAX_WAIT_PRECEDING_KERNELS = 10;

enum class BlockingWaitCategory {
  eval_event_wait,
  stream_synchronize,
};

std::string_view blocking_wait_category_name(BlockingWaitCategory category);

struct BlockingWaitEvent {
  BlockingWaitCategory category = BlockingWaitCategory::eval_event_wait;
  double duration_microseconds = 0.0;
  // Command buffers (or CUDA graph launches) submitted since the prior wait.
  int command_buffers_since_previous_wait = 0;
  // Most recent kernel function dispatched before this wait, empty if unknown.
  std::string preceding_kernel_function_name;
  // Symbolized host caller frame initiating the blocking wait (#125), empty if unrecorded.
  std::string caller_symbol;
};

struct BlockingWaitCategorySummary {
  BlockingWaitCategory category = BlockingWaitCategory::eval_event_wait;
  int wait_count = 0;
  double total_wait_microseconds = 0.0;
  double max_wait_microseconds = 0.0;
};

struct BlockingWaitKernelAttribution {
  std::string kernel_function_name;
  int wait_count = 0;
  double total_wait_microseconds = 0.0;
};

struct BlockingWaitCallSiteAttribution {
  std::string caller_symbol;
  std::string top_preceding_kernel_name;
  int wait_count = 0;
  double total_wait_microseconds = 0.0;
};

struct BlockingWaitBreakdown {
  int total_wait_count = 0;
  double total_wait_microseconds = 0.0;
  int zero_submission_wait_count = 0;
  int single_submission_wait_count = 0;
  int batched_submission_wait_count = 0;
  std::vector<BlockingWaitCategorySummary> by_category;
  std::vector<BlockingWaitKernelAttribution> top_preceding_kernels;
  std::vector<BlockingWaitCallSiteAttribution> top_call_sites;
};

BlockingWaitBreakdown summarize_blocking_waits(
    const std::vector<BlockingWaitEvent>& wait_events,
    std::size_t max_top_kernels = DEFAULT_MAX_WAIT_PRECEDING_KERNELS);

} // namespace mlx_perf
