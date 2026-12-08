#pragma once

// Interleaved Metal template-parameter kernel variant sweeper & barrier-vs-SRAM
// tradeoff diagnostic (#87): ranks baseline + N parameterized variants by
// gpu_span_median_us, enforces output agreement, and flags variants that shrink
// threadgroup SRAM yet regress latency (barrier_or_serialization_tradeoff).

#include "json_value.h"
#include "sweep_measurement.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlx_perf {

struct KernelVariantPointInput {
  std::string variant_name;
  double gpu_span_median_microseconds = 0.0;
  double job_wall_median_microseconds = 0.0;
  double max_abs_output_difference = 0.0;
  bool output_agreed = true;
  std::uint64_t total_bytes_moved = 0;
  std::uint64_t threadgroup_memory_bytes = 0;
  std::uint64_t max_threads_per_threadgroup = 0;
  double gpu_core_coverage = -1.0;
  // Optional static barrier count per iteration (from MSL metadata or declaration).
  int static_barrier_count = -1;
};

struct RankedKernelVariant {
  int rank = 0;
  std::string variant_name;
  bool is_baseline = false;
  bool output_agreed = true;
  double gpu_span_median_microseconds = 0.0;
  double job_wall_median_microseconds = 0.0;
  double speedup_vs_baseline = 1.0;
  double max_abs_output_difference = 0.0;
  double achieved_bandwidth_gb_per_second = 0.0;
  std::uint64_t threadgroup_memory_bytes = 0;
  std::uint64_t max_threads_per_threadgroup = 0;
  double gpu_core_coverage = -1.0;
  int static_barrier_count = -1;
  bool has_barrier_or_serialization_tradeoff = false;
  std::string tradeoff_note;
};

struct KernelVariantSweepResult {
  std::string baseline_name;
  std::string winning_variant_name;
  double best_speedup_vs_baseline = 1.0;
  std::vector<RankedKernelVariant> ranked_variants;
};

struct KernelVariantSweepOptions {
  int round_count = DEFAULT_SWEEP_ROUND_COUNT;
  double max_allowed_output_difference = 1e-2;
  bool require_output_agreement = true;
  // Optional per-variant static barrier count metadata aligned with variants.
  std::vector<int> static_barrier_counts;
};

// Pure ranking & barrier-vs-SRAM tradeoff analyzer (zero GPU dependency).
// Throws std::invalid_argument if inputs are empty or if output agreement fails
// when options.require_output_agreement is true.
KernelVariantSweepResult rank_kernel_variants(
    const KernelVariantPointInput& baseline_input,
    const std::vector<KernelVariantPointInput>& candidate_inputs,
    const KernelVariantSweepOptions& options = {});

// Live interleaved sweeper wrapping measure_sweep + compare_output_agreement.
KernelVariantSweepResult sweep_kernel_variants(
    const SweepPointJob& baseline_job,
    const std::vector<SweepPointJob>& candidate_jobs,
    const std::unordered_map<int, mlx::core::Stream>& stream_index_to_stream,
    const KernelVariantSweepOptions& options = {});

JsonValue build_kernel_variant_sweep_record(const KernelVariantSweepResult& sweep_result);

std::string build_kernel_variant_sweep_report_document(
    const KernelVariantSweepResult& sweep_result,
    const std::string& report_title);

} // namespace mlx_perf
