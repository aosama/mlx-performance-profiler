#include "blocking_wait_summary.h"

#include <algorithm>
#include <map>

namespace mlx_perf {
namespace {

bool kernel_attribution_ranks_ahead(const BlockingWaitKernelAttribution& left,
                                    const BlockingWaitKernelAttribution& right) {
  if (left.wait_count != right.wait_count) {
    return left.wait_count > right.wait_count;
  }
  if (left.total_wait_microseconds != right.total_wait_microseconds) {
    return left.total_wait_microseconds > right.total_wait_microseconds;
  }
  return left.kernel_function_name < right.kernel_function_name;
}

bool category_summary_ranks_ahead(const BlockingWaitCategorySummary& left,
                                  const BlockingWaitCategorySummary& right) {
  if (left.wait_count != right.wait_count) {
    return left.wait_count > right.wait_count;
  }
  if (left.total_wait_microseconds != right.total_wait_microseconds) {
    return left.total_wait_microseconds > right.total_wait_microseconds;
  }
  return blocking_wait_category_name(left.category) <
         blocking_wait_category_name(right.category);
}

bool call_site_attribution_ranks_ahead(const BlockingWaitCallSiteAttribution& left,
                                       const BlockingWaitCallSiteAttribution& right) {
  if (left.wait_count != right.wait_count) {
    return left.wait_count > right.wait_count;
  }
  if (left.total_wait_microseconds != right.total_wait_microseconds) {
    return left.total_wait_microseconds > right.total_wait_microseconds;
  }
  return left.caller_symbol < right.caller_symbol;
}

struct CallSiteAccumulator {
  BlockingWaitCallSiteAttribution summary;
  std::map<std::string, int> preceding_kernel_to_count;
};

std::string pick_dominant_preceding_kernel(
    const std::map<std::string, int>& preceding_kernel_to_count) {
  std::string best_kernel;
  int best_count = 0;
  for (const auto& [kernel_name, count] : preceding_kernel_to_count) {
    if (count > best_count) {
      best_count = count;
      best_kernel = kernel_name;
    }
  }
  return best_kernel;
}

void classify_submission_granularity(int command_buffers_since_previous_wait,
                                     BlockingWaitBreakdown& breakdown) {
  if (command_buffers_since_previous_wait <= 0) {
    ++breakdown.zero_submission_wait_count;
  } else if (command_buffers_since_previous_wait == 1) {
    ++breakdown.single_submission_wait_count;
  } else {
    ++breakdown.batched_submission_wait_count;
  }
}

} // namespace

std::string_view blocking_wait_category_name(BlockingWaitCategory category) {
  switch (category) {
    case BlockingWaitCategory::eval_event_wait: return "eval_event_wait";
    case BlockingWaitCategory::stream_synchronize: return "stream_synchronize";
  }
  return "unknown";
}

BlockingWaitBreakdown summarize_blocking_waits(const std::vector<BlockingWaitEvent>& wait_events,
                                               std::size_t max_top_kernels) {
  BlockingWaitBreakdown breakdown;
  std::map<BlockingWaitCategory, BlockingWaitCategorySummary> category_to_summary;
  std::map<std::string, BlockingWaitKernelAttribution> kernel_to_attribution;
  std::map<std::string, CallSiteAccumulator> call_site_to_accumulator;

  for (const BlockingWaitEvent& wait_event : wait_events) {
    const double clamped_duration_us = std::max(0.0, wait_event.duration_microseconds);
    ++breakdown.total_wait_count;
    breakdown.total_wait_microseconds += clamped_duration_us;
    classify_submission_granularity(wait_event.command_buffers_since_previous_wait, breakdown);

    BlockingWaitCategorySummary& category_summary = category_to_summary[wait_event.category];
    category_summary.category = wait_event.category;
    ++category_summary.wait_count;
    category_summary.total_wait_microseconds += clamped_duration_us;
    category_summary.max_wait_microseconds =
        std::max(category_summary.max_wait_microseconds, clamped_duration_us);

    if (!wait_event.preceding_kernel_function_name.empty()) {
      BlockingWaitKernelAttribution& kernel_entry =
          kernel_to_attribution[wait_event.preceding_kernel_function_name];
      kernel_entry.kernel_function_name = wait_event.preceding_kernel_function_name;
      ++kernel_entry.wait_count;
      kernel_entry.total_wait_microseconds += clamped_duration_us;
    }

    if (!wait_event.caller_symbol.empty()) {
      CallSiteAccumulator& accumulator = call_site_to_accumulator[wait_event.caller_symbol];
      accumulator.summary.caller_symbol = wait_event.caller_symbol;
      ++accumulator.summary.wait_count;
      accumulator.summary.total_wait_microseconds += clamped_duration_us;
      if (!wait_event.preceding_kernel_function_name.empty()) {
        ++accumulator.preceding_kernel_to_count[wait_event.preceding_kernel_function_name];
      }
    }
  }

  for (auto& [category, summary] : category_to_summary) {
    breakdown.by_category.push_back(summary);
  }
  std::sort(breakdown.by_category.begin(), breakdown.by_category.end(),
            category_summary_ranks_ahead);

  for (auto& [kernel_name, attribution] : kernel_to_attribution) {
    breakdown.top_preceding_kernels.push_back(std::move(attribution));
  }
  std::sort(breakdown.top_preceding_kernels.begin(), breakdown.top_preceding_kernels.end(),
            kernel_attribution_ranks_ahead);
  if (max_top_kernels > 0 && breakdown.top_preceding_kernels.size() > max_top_kernels) {
    breakdown.top_preceding_kernels.resize(max_top_kernels);
  }

  for (auto& [caller_symbol, accumulator] : call_site_to_accumulator) {
    accumulator.summary.top_preceding_kernel_name =
        pick_dominant_preceding_kernel(accumulator.preceding_kernel_to_count);
    breakdown.top_call_sites.push_back(std::move(accumulator.summary));
  }
  std::sort(breakdown.top_call_sites.begin(), breakdown.top_call_sites.end(),
            call_site_attribution_ranks_ahead);
  if (max_top_kernels > 0 && breakdown.top_call_sites.size() > max_top_kernels) {
    breakdown.top_call_sites.resize(max_top_kernels);
  }
  return breakdown;
}

} // namespace mlx_perf
