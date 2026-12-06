#pragma once

// Machine ceilings: one concern only — measure, on the machine running the
// profile, how fast its GPU can read unified memory and how fast it can do
// matrix arithmetic, with MLX's own kernels. work_limits compares every
// operation with these two numbers.
//
// Why measured, not taken from a specification: the advertised memory
// bandwidth is a peak no kernel reaches, and the arithmetic a GPU delivers
// depends on the kernel MLX picks for it. A ceiling measured with MLX's own
// kernels is the one a job's kernels can actually be held to. It is a
// practical ceiling, not a physical one: a kernel may beat it (a quantized
// multiply can outrun the dense calibration multiply), and its share then
// reads above 100%.

#include <string>

namespace mlx_perf {

// A ceiling above this spread between the two bracketing calibrations marks the
// machine busy: one calibration was disturbed, so the shares it judges may read
// high. One margin for both metrics, because a disturbed calibration moves the
// reading and the arithmetic together and so a single threshold catches it.
inline constexpr double CALIBRATION_SPREAD_BUSY_RATIO = 1.10;

// The spread of the two calibrations a measurement session runs around its
// passes. is_recorded is true only when both brackets measured both metrics, so
// the ratios are always finite and at least 1.0; null in JSON otherwise.
struct CalibrationSpread {
  bool is_recorded = false;
  // Either spread ratio exceeds CALIBRATION_SPREAD_BUSY_RATIO.
  bool was_busy = false;
  double memory_spread_ratio = 1.0;
  double arithmetic_spread_ratio = 1.0;
  double memory_before_bytes_per_second = 0.0;
  double memory_after_bytes_per_second = 0.0;
  double arithmetic_before_operations_per_second = 0.0;
  double arithmetic_after_operations_per_second = 0.0;
};

struct MachineCeilings {
  bool is_measured = false;
  double memory_read_bytes_per_second = 0.0;
  double arithmetic_operations_per_second = 0.0;
  // The type of the faster calibration multiply, e.g. "bfloat16".
  std::string arithmetic_dtype;
  // The spread of the two calibrations the session bracketed the passes with.
  CalibrationSpread calibration_spread;
};

// Installs the dispatch recorder first so Metal pipelines calibration compiles
// stay named, runs one full calibration (best of CALIBRATION_ROUND_COUNT rounds
// per metric), and releases its memory (mlx::core::clear_cache()) before
// returning. bracket_label names the console line, e.g. "before passes". Not
// measured when the GPU gives no execution window.
MachineCeilings measure_machine_ceilings(const char* bracket_label = nullptr);

// Pure merge of two bracketing calibrations: keep the faster valid reading per
// metric independently, record the spread when both brackets measured both
// metrics, and mark the machine busy when either spread ratio exceeds
// CALIBRATION_SPREAD_BUSY_RATIO. One unmeasured bracket falls back to the
// other; both unmeasured yields is_measured == false.
MachineCeilings merge_faster_of_two(const MachineCeilings& before,
                                    const MachineCeilings& after);

} // namespace mlx_perf
