#pragma once

// Shared C-API adapters between C function pointers/declarations and the C++
// GraphFactory and CustomKernelWorkTable interfaces. Used by single-job,
// paired-comparison, and scaling-sweep C entry points.

#include "custom_kernel_work.h"
#include "graph_factory.h"
#include "mlx_perf/mlx_perf_c_api.h"

#include <cstddef>
#include <vector>

namespace mlx_perf {

// At least one graph builder (the plain callback or the per-round callback)
// must be present for any job or variant.
void require_graph_builder(mlx_perf_build_graph_fn build_graph,
                           mlx_perf_build_graph_for_round_fn build_graph_for_round,
                           const char* entry_point_name);

// Adapts a C graph-building callback (and optional per-round variant) to the
// GraphFactory seam: allocates a fresh MLX-C vector per call, invokes the
// callback, extracts the MLX arrays, and frees the vector on every path.
class CallbackGraphFactory final : public GraphFactory {
 public:
  CallbackGraphFactory(mlx_perf_build_graph_fn build_graph,
                       void* builder_payload,
                       mlx_perf_build_graph_for_round_fn build_graph_for_round = nullptr);

  std::vector<mlx::core::array> build_fresh_graph() const override;
  std::vector<mlx::core::array> build_fresh_graph_for_round(int round_index) const override;

 private:
  std::vector<mlx::core::array> build_with_round_index(int round_index) const;

  mlx_perf_build_graph_fn build_graph_;
  mlx_perf_build_graph_for_round_fn build_graph_for_round_;
  void* builder_payload_;
};

// Keeps the C custom-kernel work callback alive alongside a CustomKernelWorkTable.
struct CKernelWorkCallbackBridge {
  mlx_perf_kernel_work_fn callback = nullptr;
  void* payload = nullptr;
};

CustomKernelWorkTable build_custom_kernel_work_table(
    const mlx_perf_kernel_work_declaration* declarations,
    std::size_t declaration_count,
    mlx_perf_kernel_work_fn callback,
    void* callback_payload,
    CKernelWorkCallbackBridge& callback_bridge,
    const char* entry_point_name);

} // namespace mlx_perf
