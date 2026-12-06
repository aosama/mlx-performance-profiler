#include "machine_ceilings.h"

#include "console_output.h"
#include "dispatch_recorder.h"
#include "graph_factory.h"
#include "graph_model.h"
#include "stage_timeline.h"

#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace mlx_perf {
namespace {

using mlx::core::array;

// Far larger than any system level cache Apple ships, so the reduction reads
// unified memory itself and not a cache: what a model's weights cost.
constexpr int READING_CALIBRATION_ELEMENT_COUNT = 128 * 1024 * 1024;  // float32: 512 MiB
// Large enough that MLX picks its fastest multiply and launch costs vanish
// against about 137 billion operations.
constexpr int ARITHMETIC_CALIBRATION_SIDE = 4096;
// The best of several: a ceiling is what the GPU can do, so the fastest
// round is the truest one; slower rounds measured interference.
constexpr int CALIBRATION_ROUND_COUNT = 5;

// Reading: one reduction over the whole buffer. Its arithmetic (one add per
// element) is far below what the GPU can do, so the read decides its time.
class FullReductionFactory : public GraphFactory {
 public:
  explicit FullReductionFactory(array source_values) : source_values_(std::move(source_values)) {}
  std::vector<array> build_fresh_graph() const override {
    return {mlx::core::sum(source_values_)};
  }

 private:
  array source_values_;
};

class SquareMultiplyFactory : public GraphFactory {
 public:
  SquareMultiplyFactory(array left_matrix, array right_matrix)
      : left_matrix_(std::move(left_matrix)), right_matrix_(std::move(right_matrix)) {}
  std::vector<array> build_fresh_graph() const override {
    return {mlx::core::matmul(left_matrix_, right_matrix_)};
  }

 private:
  array left_matrix_;
  array right_matrix_;
};

// The shortest GPU span over the rounds, in seconds; 0 when the GPU gave no
// window. One warm-up first absorbs kernel compilation.
double measure_shortest_gpu_seconds(const GraphFactory& graph_factory) {
  mlx::core::eval(graph_factory.build_fresh_graph());
  double shortest_microseconds = std::numeric_limits<double>::max();
  for (int round_index = 0; round_index < CALIBRATION_ROUND_COUNT; ++round_index) {
    const CapturedGraph calibration_graph = capture_graph(graph_factory.build_fresh_graph());
    const GpuTimeline calibration_timeline = capture_stage_timeline(
        calibration_graph, collect_streams(calibration_graph), {}, "calibration");
    const double span_microseconds = calibration_timeline.measured_gpu_compute_microseconds;
    if (span_microseconds > 0.0 && span_microseconds < shortest_microseconds) {
      shortest_microseconds = span_microseconds;
    }
  }
  return shortest_microseconds == std::numeric_limits<double>::max()
      ? 0.0 : shortest_microseconds * 1e-6;
}

double measure_reading_bytes_per_second() {
  array source_values = mlx::core::ones({READING_CALIBRATION_ELEMENT_COUNT}, mlx::core::float32);
  source_values.eval();
  const double shortest_seconds =
      measure_shortest_gpu_seconds(FullReductionFactory(source_values));
  return shortest_seconds > 0.0 ? static_cast<double>(source_values.nbytes()) / shortest_seconds : 0.0;
}

double measure_multiply_operations_per_second(mlx::core::Dtype matrix_dtype) {
  array left_matrix = mlx::core::ones({ARITHMETIC_CALIBRATION_SIDE, ARITHMETIC_CALIBRATION_SIDE}, matrix_dtype);
  array right_matrix = mlx::core::ones({ARITHMETIC_CALIBRATION_SIDE, ARITHMETIC_CALIBRATION_SIDE}, matrix_dtype);
  mlx::core::eval({left_matrix, right_matrix});
  const double shortest_seconds =
      measure_shortest_gpu_seconds(SquareMultiplyFactory(left_matrix, right_matrix));
  const double side = ARITHMETIC_CALIBRATION_SIDE;
  return shortest_seconds > 0.0 ? 2.0 * side * side * side / shortest_seconds : 0.0;
}

// Models run in either half-precision type and MLX's kernels differ in speed
// between them, so the faster of the two is the ceiling.
void measure_arithmetic_ceiling(MachineCeilings& machine_ceilings) {
  const double float16_rate = measure_multiply_operations_per_second(mlx::core::float16);
  const double bfloat16_rate = measure_multiply_operations_per_second(mlx::core::bfloat16);
  const bool is_bfloat16_faster = bfloat16_rate > float16_rate;
  machine_ceilings.arithmetic_operations_per_second = is_bfloat16_faster ? bfloat16_rate : float16_rate;
  machine_ceilings.arithmetic_dtype = is_bfloat16_faster ? "bfloat16" : "float16";
}

// A reading counts only when it is finite and positive; a zero, negative, or
// non-finite reading means the GPU gave no window for that metric.
bool is_valid_ceiling_value(double ceiling_rate) {
  return std::isfinite(ceiling_rate) && ceiling_rate > 0.0;
}

bool has_complete_valid_readings(const MachineCeilings& bracket) {
  return bracket.is_measured &&
         is_valid_ceiling_value(bracket.memory_read_bytes_per_second) &&
         is_valid_ceiling_value(bracket.arithmetic_operations_per_second);
}

// The higher of two valid readings, or 0 when neither is valid. A ceiling is
// what the GPU can do, so the higher reading is the truer one; a disturbed
// bracket reads low and must not win. Ties break deterministically to `before`.
double higher_valid_ceiling(double before_rate, double after_rate) {
  const bool is_before_valid = is_valid_ceiling_value(before_rate);
  const bool is_after_valid = is_valid_ceiling_value(after_rate);
  if (!is_before_valid && !is_after_valid) {
    return 0.0;
  }
  if (!is_before_valid) {
    return after_rate;
  }
  if (!is_after_valid) {
    return before_rate;
  }
  return before_rate >= after_rate ? before_rate : after_rate;
}

void merge_arithmetic_ceiling(const MachineCeilings& before, const MachineCeilings& after,
                              MachineCeilings& merged) {
  const bool is_before_valid = is_valid_ceiling_value(before.arithmetic_operations_per_second);
  const bool is_after_valid = is_valid_ceiling_value(after.arithmetic_operations_per_second);
  if (!is_before_valid && !is_after_valid) {
    return;
  }
  const bool is_before_kept =
      is_before_valid && (!is_after_valid ||
                          before.arithmetic_operations_per_second >= after.arithmetic_operations_per_second);
  merged.arithmetic_operations_per_second =
      is_before_kept ? before.arithmetic_operations_per_second : after.arithmetic_operations_per_second;
  merged.arithmetic_dtype = is_before_kept ? before.arithmetic_dtype : after.arithmetic_dtype;
}

void record_calibration_spread(const MachineCeilings& before, const MachineCeilings& after,
                               MachineCeilings& merged) {
  if (!has_complete_valid_readings(before) || !has_complete_valid_readings(after)) {
    return;
  }
  CalibrationSpread& spread = merged.calibration_spread;
  spread.is_recorded = true;
  spread.memory_before_bytes_per_second = before.memory_read_bytes_per_second;
  spread.memory_after_bytes_per_second = after.memory_read_bytes_per_second;
  spread.arithmetic_before_operations_per_second = before.arithmetic_operations_per_second;
  spread.arithmetic_after_operations_per_second = after.arithmetic_operations_per_second;
  const double lower_memory =
      std::min(before.memory_read_bytes_per_second, after.memory_read_bytes_per_second);
  const double lower_arithmetic =
      std::min(before.arithmetic_operations_per_second, after.arithmetic_operations_per_second);
  // Higher over lower, so a disturbed reading in either bracket shows up as > 1.0.
  spread.memory_spread_ratio = merged.memory_read_bytes_per_second / lower_memory;
  spread.arithmetic_spread_ratio = merged.arithmetic_operations_per_second / lower_arithmetic;
  spread.was_busy = spread.memory_spread_ratio > CALIBRATION_SPREAD_BUSY_RATIO ||
                    spread.arithmetic_spread_ratio > CALIBRATION_SPREAD_BUSY_RATIO;
}

// One full calibration: best of CALIBRATION_ROUND_COUNT rounds per metric,
// then release its memory (mlx::core::clear_cache()) so it stays out of every
// reading taken after this point.
MachineCeilings measure_single_calibration(const char* bracket_label) {
  const std::string label = bracket_label ? bracket_label : "calibration";
  print_progress_line("[ceilings] measuring this machine's reading and arithmetic ceilings"
                      " (%s)...\n", label.c_str());
  MachineCeilings machine_ceilings;
  machine_ceilings.memory_read_bytes_per_second = measure_reading_bytes_per_second();
  measure_arithmetic_ceiling(machine_ceilings);
  machine_ceilings.is_measured = is_valid_ceiling_value(machine_ceilings.memory_read_bytes_per_second) &&
                                 is_valid_ceiling_value(machine_ceilings.arithmetic_operations_per_second);
  mlx::core::clear_cache();
  return machine_ceilings;
}

} // namespace

MachineCeilings measure_machine_ceilings(const char* bracket_label) {
  // Install the recorder before calibration compiles its sum and matmul
  // pipelines, so Metal names them like the warm-up's do instead of leaving
  // them unnamed for the rest of the process. Idempotent, and no recording
  // scope is open, so it only installs hooks and never records.
  install_dispatch_recorder();
  return measure_single_calibration(bracket_label);
}

// Falls back to the other bracket when one gave no window, so a single
// disturbed metric never discards a good calibration.
MachineCeilings merge_faster_of_two(const MachineCeilings& before,
                                    const MachineCeilings& after) {
  MachineCeilings merged;
  merged.memory_read_bytes_per_second =
      higher_valid_ceiling(before.memory_read_bytes_per_second, after.memory_read_bytes_per_second);
  merge_arithmetic_ceiling(before, after, merged);
  merged.is_measured = is_valid_ceiling_value(merged.memory_read_bytes_per_second) &&
                       is_valid_ceiling_value(merged.arithmetic_operations_per_second);
  if (!merged.is_measured) {
    return MachineCeilings{};
  }
  record_calibration_spread(before, after, merged);
  return merged;
}

} // namespace mlx_perf
