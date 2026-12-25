// Unit tests for buffer_cache_analysis (#126): collection-ceiling thrashing,
// post-warmup shape-churn cache growth, healthy steady-state reuse, and short/empty runs.

#include "buffer_cache_analysis.h"
#include "test_harness.h"

#include <vector>

namespace {

using namespace mlx_perf;

constexpr std::uint64_t MIB = 1ULL << 20;

WiredMemorySample make_boundary(double seconds, std::uint64_t active_mib, std::uint64_t cache_mib,
                                WiredSamplePoint point = WiredSamplePoint::evaluation_boundary) {
  WiredMemorySample sample;
  sample.host_seconds = seconds;
  sample.sample_point = point;
  sample.mlx_active_bytes = active_mib * MIB;
  sample.mlx_cache_bytes = cache_mib * MIB;
  sample.system_wired_bytes = (active_mib + cache_mib) * MIB;
  sample.wire_limit_bytes = 16'384ULL * MIB;
  return sample;
}

// --- positive ---

void should_detect_collection_ceiling_thrashing_on_repeated_cache_flushes() {
  const std::vector<WiredMemorySample> samples = {
      make_boundary(0.00, 12'000, 64, WiredSamplePoint::run_start),
      make_boundary(0.01, 12'000, 256),
      make_boundary(0.02, 12'000, 8),
      make_boundary(0.03, 12'000, 240),
      make_boundary(0.04, 12'000, 4, WiredSamplePoint::run_end),
  };
  RunMemoryFigures figures;
  figures.peak_mlx_active_added_bytes = 256 * MIB;
  const BufferCacheAnalysis analysis = analyze_buffer_cache_behavior(samples, figures);
  EXPECT_TRUE(analysis.regime == BufferCacheRegime::collection_ceiling_thrash);
  EXPECT_TRUE(analysis.cache_flush_count == 2);
  EXPECT_TRUE(analysis.total_cache_flushed_bytes == (248 + 236) * MIB);
  EXPECT_TRUE(!analysis.recommendation.empty());
}

void should_detect_shape_churn_growth_across_post_warmup_steps() {
  const std::vector<WiredMemorySample> samples = {
      make_boundary(0.00, 1024, 0, WiredSamplePoint::run_start),
      make_boundary(0.01, 1024, 32),
      make_boundary(0.02, 1024, 56),
      make_boundary(0.03, 1024, 88),
      make_boundary(0.04, 1024, 128),
      make_boundary(0.05, 1024, 160, WiredSamplePoint::run_end),
  };
  RunMemoryFigures figures;
  figures.peak_mlx_active_added_bytes = 40 * MIB;
  const BufferCacheAnalysis analysis = analyze_buffer_cache_behavior(samples, figures);
  EXPECT_TRUE(analysis.regime == BufferCacheRegime::shape_churn_growth);
  EXPECT_TRUE(analysis.post_warmup_growth_step_count == 4);
  EXPECT_TRUE(analysis.post_warmup_cache_growth_bytes == 128 * MIB);
}

// --- edge / boundary ---

void should_classify_stable_multi_step_pool_as_healthy_reuse() {
  const std::vector<WiredMemorySample> samples = {
      make_boundary(0.00, 2048, 0, WiredSamplePoint::run_start),
      make_boundary(0.01, 2048, 128),
      make_boundary(0.02, 2048, 128),
      make_boundary(0.03, 2048, 128),
      make_boundary(0.04, 2048, 128, WiredSamplePoint::run_end),
  };
  RunMemoryFigures figures;
  figures.peak_mlx_active_added_bytes = 128 * MIB;
  const BufferCacheAnalysis analysis = analyze_buffer_cache_behavior(samples, figures);
  EXPECT_TRUE(analysis.regime == BufferCacheRegime::healthy_reuse);
  EXPECT_TRUE(analysis.cache_flush_count == 0);
  EXPECT_TRUE(analysis.recommendation.empty());
}

// --- negative ---

void should_return_unobserved_regime_for_empty_or_single_boundary_samples() {
  RunMemoryFigures figures;
  EXPECT_TRUE(analyze_buffer_cache_behavior({}, figures).regime ==
              BufferCacheRegime::single_step_or_unobserved);
  const std::vector<WiredMemorySample> two_boundaries = {
      make_boundary(0.01, 512, 64),
      make_boundary(0.02, 512, 64, WiredSamplePoint::run_end),
  };
  EXPECT_TRUE(analyze_buffer_cache_behavior(two_boundaries, figures).regime ==
              BufferCacheRegime::single_step_or_unobserved);
}

} // namespace

int main() {
  return test_harness::run_all({
      TEST_CASE(should_detect_collection_ceiling_thrashing_on_repeated_cache_flushes),
      TEST_CASE(should_detect_shape_churn_growth_across_post_warmup_steps),
      TEST_CASE(should_classify_stable_multi_step_pool_as_healthy_reuse),
      TEST_CASE(should_return_unobserved_regime_for_empty_or_single_boundary_samples),
  });
}
