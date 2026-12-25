#pragma once

// MLX BufferCache diagnostics: one concern only — analyze evaluation-boundary
// MLX active and cache memory samples from an observed procedure run to detect
// healthy buffer reuse vs. collection-ceiling pool thrashing or unbucketed
// shape-churn cache accumulation (#126). Pure arithmetic over samples.

#include "run_memory_meter.h"
#include "wired_memory_sample.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mlx_perf {

inline constexpr std::uint64_t BUFFER_CACHE_FLUSH_MIN_BYTES = 16ULL << 20;
inline constexpr std::uint64_t BUFFER_CACHE_GROWTH_STEP_MIN_BYTES = 4ULL << 20;

enum class BufferCacheRegime {
  single_step_or_unobserved,
  healthy_reuse,
  shape_churn_growth,
  collection_ceiling_thrash,
};

std::string_view buffer_cache_regime_name(BufferCacheRegime regime);

struct BufferCacheAnalysis {
  BufferCacheRegime regime = BufferCacheRegime::single_step_or_unobserved;
  int evaluation_boundary_count = 0;
  std::uint64_t peak_cache_bytes = 0;
  std::uint64_t median_boundary_cache_bytes = 0;
  std::uint64_t minimum_post_warmup_cache_bytes = 0;
  int cache_flush_count = 0;
  std::uint64_t total_cache_flushed_bytes = 0;
  int post_warmup_growth_step_count = 0;
  std::uint64_t post_warmup_cache_growth_bytes = 0;
  std::string summary;
  std::string recommendation;
};

BufferCacheAnalysis analyze_buffer_cache_behavior(
    const std::vector<WiredMemorySample>& wired_memory_samples,
    const RunMemoryFigures& observed_memory_figures);

} // namespace mlx_perf
