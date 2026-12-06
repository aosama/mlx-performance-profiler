#include "cold_memory_sweep.h"

#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

namespace mlx_perf {

ColdMemorySweeper::ColdMemorySweeper(bool is_enabled) : is_enabled_(is_enabled) {}

ColdMemorySweeper::~ColdMemorySweeper() { release(); }

void ColdMemorySweeper::sweep() {
  if (!is_enabled_) {
    return;
  }
  if (!sweep_buffer_.has_value()) {
    sweep_buffer_ = mlx::core::ones({COLD_MEMORY_SWEEP_ELEMENT_COUNT}, mlx::core::float32);
    sweep_buffer_->eval();
  }
  mlx::core::array reduction_result = mlx::core::sum(*sweep_buffer_);
  reduction_result.eval();
}

void ColdMemorySweeper::release() {
  if (!sweep_buffer_.has_value()) {
    return;
  }
  sweep_buffer_.reset();
  mlx::core::clear_cache();
}

} // namespace mlx_perf
