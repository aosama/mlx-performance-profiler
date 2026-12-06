#pragma once

// Cold-memory sweep: one concern only — flush GPU L2 and system-level caches
// between timed rounds by running an untimed reduction over a buffer larger
// than any Apple silicon SLC (512 MiB, matching machine_ceilings), so small
// jobs start each timed round cold in unified memory (#66).

#include "mlx/array.h"

#include <optional>

namespace mlx_perf {

// Matches machine_ceilings' reading buffer (128M float32 = 512 MiB), far
// larger than any system-level cache so one reduction evicts prior weights.
inline constexpr int COLD_MEMORY_SWEEP_ELEMENT_COUNT = 128 * 1024 * 1024;

class ColdMemorySweeper {
 public:
  explicit ColdMemorySweeper(bool is_enabled);
  ~ColdMemorySweeper();

  ColdMemorySweeper(const ColdMemorySweeper&) = delete;
  ColdMemorySweeper& operator=(const ColdMemorySweeper&) = delete;

  bool is_enabled() const { return is_enabled_; }

  // Runs one untimed full-buffer reduction outside any timed window. No-op
  // when disabled.
  void sweep();

  // Drops the sweep buffer and clears MLX's cache so no sweep memory leaks
  // into subsequent passes or readings.
  void release();

 private:
  bool is_enabled_ = false;
  std::optional<mlx::core::array> sweep_buffer_;
};

} // namespace mlx_perf
