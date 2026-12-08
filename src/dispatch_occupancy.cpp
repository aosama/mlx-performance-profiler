#include "dispatch_occupancy.h"

#include <algorithm>

namespace mlx_perf {
namespace {

std::uint64_t divide_rounding_up(std::uint64_t thread_count, std::uint64_t threads_per_group) {
  return threads_per_group == 0 ? 0 : (thread_count + threads_per_group - 1) / threads_per_group;
}

} // namespace

std::uint64_t grid_volume(const GridSize& grid) {
  return grid.width * grid.height * grid.depth;
}

GridSize threadgroup_grid(const KernelDispatch& kernel_dispatch) {
  if (kernel_dispatch.grid_unit == DispatchGridUnit::threadgroups) {
    return kernel_dispatch.grid;
  }
  const GridSize& threads = kernel_dispatch.grid;
  const GridSize& group = kernel_dispatch.threads_per_threadgroup;
  return GridSize{divide_rounding_up(threads.width, group.width),
                  divide_rounding_up(threads.height, group.height),
                  divide_rounding_up(threads.depth, group.depth)};
}

std::uint64_t count_threadgroups(const KernelDispatch& kernel_dispatch) {
  if (grid_volume(kernel_dispatch.threads_per_threadgroup) == 0) {
    return 0;
  }
  return grid_volume(threadgroup_grid(kernel_dispatch));
}

double gpu_core_coverage(std::uint64_t threadgroup_count, int gpu_core_count) {
  if (gpu_core_count <= 0) {
    return -1.0;
  }
  return std::min(1.0, static_cast<double>(threadgroup_count) / gpu_core_count);
}

bool can_fill_gpu(std::uint64_t threadgroup_count, int gpu_core_count) {
  return gpu_core_count > 0 && threadgroup_count >= static_cast<std::uint64_t>(gpu_core_count);
}

const char* dispatch_grid_unit_name(DispatchGridUnit grid_unit) {
  return grid_unit == DispatchGridUnit::threads ? "threads" : "threadgroups";
}

OccupancyBounds estimate_occupancy_bounds(const KernelDispatch& kernel_dispatch,
                                          const GpuDeviceFacts& gpu_device_facts) {
  constexpr std::uint64_t DEFAULT_THREADGROUP_SRAM_CAP_BYTES = 32768;
  constexpr std::uint64_t LOW_MAX_THREADS_REGISTER_CLIFF = 256;

  OccupancyBounds bounds;
  const std::uint64_t device_sram_bytes = gpu_device_facts.max_threadgroup_memory_bytes > 0
      ? gpu_device_facts.max_threadgroup_memory_bytes
      : DEFAULT_THREADGROUP_SRAM_CAP_BYTES;
  if (kernel_dispatch.threadgroup_memory_bytes > 0) {
    bounds.max_threadgroups_per_core_by_sram = static_cast<int>(
        device_sram_bytes / kernel_dispatch.threadgroup_memory_bytes);
    // 2+ resident threadgroups per core already allows latency hiding across
    // threadgroups; only > half of per-core SRAM (<= 1 TG/core) is a cliff.
    bounds.is_sram_occupancy_limited = bounds.max_threadgroups_per_core_by_sram <= 1;
  }
  bounds.is_register_pressure_suspected =
      kernel_dispatch.max_threads_per_threadgroup > 0 &&
      kernel_dispatch.max_threads_per_threadgroup <= LOW_MAX_THREADS_REGISTER_CLIFF;

  const std::uint64_t threadgroups = count_threadgroups(kernel_dispatch);
  const bool underfills_cores = gpu_device_facts.gpu_core_count > 0 &&
                                !can_fill_gpu(threadgroups, gpu_device_facts.gpu_core_count);
  if (bounds.is_sram_occupancy_limited) {
    bounds.limiting_factor = "threadgroup_memory";
  } else if (bounds.is_register_pressure_suspected) {
    bounds.limiting_factor = "register_pressure";
  } else if (underfills_cores) {
    bounds.limiting_factor = "grid_size";
  }
  return bounds;
}

} // namespace mlx_perf
