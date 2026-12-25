#include "buffer_cache_analysis.h"

#include "sample_statistics.h"
#include "text_format.h"

#include <algorithm>
#include <limits>

namespace mlx_perf {
namespace {

std::vector<WiredMemorySample> collect_boundary_samples(
    const std::vector<WiredMemorySample>& wired_memory_samples) {
  std::vector<WiredMemorySample> boundaries;
  for (const WiredMemorySample& sample : wired_memory_samples) {
    if (sample.sample_point == WiredSamplePoint::evaluation_boundary ||
        sample.sample_point == WiredSamplePoint::run_end) {
      boundaries.push_back(sample);
    }
  }
  return boundaries;
}

bool is_significant_cache_flush(std::uint64_t previous_cache_bytes,
                                std::uint64_t current_cache_bytes) {
  if (previous_cache_bytes <= current_cache_bytes) {
    return false;
  }
  const std::uint64_t dropped_bytes = previous_cache_bytes - current_cache_bytes;
  return dropped_bytes >= BUFFER_CACHE_FLUSH_MIN_BYTES &&
         dropped_bytes * 2ULL >= previous_cache_bytes;
}

void describe_buffer_cache_regime(BufferCacheAnalysis& analysis,
                                  std::uint64_t working_set_bytes) {
  switch (analysis.regime) {
    case BufferCacheRegime::collection_ceiling_thrash:
      analysis.summary =
          "MLX BufferCache flushed " + std::to_string(analysis.cache_flush_count) +
          " time(s) (" + format_bytes(analysis.total_cache_flushed_bytes) +
          " evicted; post-warmup floor " +
          format_bytes(analysis.minimum_post_warmup_cache_bytes) + "), forcing per-step allocations.";
      analysis.recommendation =
          "Lower retained weight/cache occupancy so active memory plus one step's working set (" +
          format_bytes(working_set_bytes) +
          ") stays below MLX's BufferCache collection ceiling.";
      return;
    case BufferCacheRegime::shape_churn_growth:
      analysis.summary =
          "MLX BufferCache grew across " +
          std::to_string(analysis.post_warmup_growth_step_count) +
          " post-warmup evaluation boundaries (+" +
          format_bytes(analysis.post_warmup_cache_growth_bytes) +
          ", peak " + format_bytes(analysis.peak_cache_bytes) + ") while active memory stayed bounded.";
      analysis.recommendation =
          "Bucket variable intermediate shapes (e.g. discrete verify widths or preallocated ring "
          "capacities) so consecutive steps reuse existing BufferCache entries.";
      return;
    case BufferCacheRegime::healthy_reuse:
      analysis.summary = "MLX BufferCache reused pooled buffers cleanly across " +
                         std::to_string(analysis.evaluation_boundary_count) +
                         " evaluation boundaries (median pool " +
                         format_bytes(analysis.median_boundary_cache_bytes) + ").";
      analysis.recommendation = "";
      return;
    case BufferCacheRegime::single_step_or_unobserved:
      analysis.summary = "Too few evaluation boundaries to judge multi-step BufferCache reuse.";
      analysis.recommendation = "";
      return;
  }
}

} // namespace

std::string_view buffer_cache_regime_name(BufferCacheRegime regime) {
  switch (regime) {
    case BufferCacheRegime::single_step_or_unobserved: return "single_step_or_unobserved";
    case BufferCacheRegime::healthy_reuse: return "healthy_reuse";
    case BufferCacheRegime::shape_churn_growth: return "shape_churn_growth";
    case BufferCacheRegime::collection_ceiling_thrash: return "collection_ceiling_thrash";
  }
  return "single_step_or_unobserved";
}

BufferCacheAnalysis analyze_buffer_cache_behavior(
    const std::vector<WiredMemorySample>& wired_memory_samples,
    const RunMemoryFigures& observed_memory_figures) {
  BufferCacheAnalysis analysis;
  for (const WiredMemorySample& sample : wired_memory_samples) {
    if (sample.sample_point != WiredSamplePoint::after_run) {
      analysis.peak_cache_bytes = std::max(analysis.peak_cache_bytes, sample.mlx_cache_bytes);
    }
  }
  const std::vector<WiredMemorySample> boundaries = collect_boundary_samples(wired_memory_samples);
  analysis.evaluation_boundary_count = static_cast<int>(boundaries.size());
  if (boundaries.empty()) {
    describe_buffer_cache_regime(analysis, observed_memory_figures.peak_mlx_active_added_bytes);
    return analysis;
  }
  std::vector<double> boundary_cache_doubles;
  boundary_cache_doubles.reserve(boundaries.size());
  std::uint64_t min_post_warmup = std::numeric_limits<std::uint64_t>::max();
  for (std::size_t index = 0; index < boundaries.size(); ++index) {
    const std::uint64_t cache_now = boundaries[index].mlx_cache_bytes;
    boundary_cache_doubles.push_back(static_cast<double>(cache_now));
    if (index >= 1) {
      min_post_warmup = std::min(min_post_warmup, cache_now);
      const std::uint64_t cache_prev = boundaries[index - 1].mlx_cache_bytes;
      if (is_significant_cache_flush(cache_prev, cache_now)) {
        ++analysis.cache_flush_count;
        analysis.total_cache_flushed_bytes += (cache_prev - cache_now);
      } else if (cache_now > cache_prev &&
                 (cache_now - cache_prev) >= BUFFER_CACHE_GROWTH_STEP_MIN_BYTES) {
        const std::uint64_t active_prev = boundaries[index - 1].mlx_active_bytes;
        const std::uint64_t active_now = boundaries[index].mlx_active_bytes;
        const std::uint64_t active_rise = active_now > active_prev ? active_now - active_prev : 0;
        if (active_rise < (cache_now - cache_prev)) {
          ++analysis.post_warmup_growth_step_count;
          analysis.post_warmup_cache_growth_bytes += (cache_now - cache_prev);
        }
      }
    }
  }
  analysis.median_boundary_cache_bytes =
      static_cast<std::uint64_t>(summarize_samples(boundary_cache_doubles).median);
  analysis.minimum_post_warmup_cache_bytes =
      min_post_warmup == std::numeric_limits<std::uint64_t>::max() ? boundaries[0].mlx_cache_bytes
                                                                   : min_post_warmup;
  if (boundaries.size() < 3) {
    analysis.regime = BufferCacheRegime::single_step_or_unobserved;
  } else {
    const bool collapsed_under_working_set =
        observed_memory_figures.peak_mlx_active_added_bytes >= BUFFER_CACHE_FLUSH_MIN_BYTES &&
        analysis.peak_cache_bytes * 4ULL < observed_memory_figures.peak_mlx_active_added_bytes &&
        has_crossed_wire_limit(observed_memory_figures);
    if (analysis.cache_flush_count >= 2 || collapsed_under_working_set) {
      analysis.regime = BufferCacheRegime::collection_ceiling_thrash;
    } else if (analysis.post_warmup_growth_step_count >= 3 &&
               analysis.post_warmup_cache_growth_bytes >= BUFFER_CACHE_FLUSH_MIN_BYTES) {
      analysis.regime = BufferCacheRegime::shape_churn_growth;
    } else {
      analysis.regime = BufferCacheRegime::healthy_reuse;
    }
  }
  describe_buffer_cache_regime(analysis, observed_memory_figures.peak_mlx_active_added_bytes);
  return analysis;
}

} // namespace mlx_perf
